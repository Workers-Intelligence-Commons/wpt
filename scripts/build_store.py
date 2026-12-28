"""Give a trained model folder a store of counted N-grams (wpt_model.store), as a new model folder.

usage: uv run scripts/build_store.py MODEL OUT [--orders 4] [--min-count 2] [--held 2000000] [--record FILE]

The store counts the training tokens the model read: the first tokens of its corpus's plain text, as many as
its first step read (its settings' prefix_tokens), the corpus named by the model's provenance. Its mixing
weights, one per order of the longest context found and bucket of that context's count, are fitted on the
first --held tokens of the corpus's held-out part, which no step trained on, never on an evaluation's texts:
for each, the weight of a grid that gives those tokens the lowest loss. The model reads the held-out tokens in
windows of 2,048 tokens, on the GPU when there is one. OUT is MODEL's folder copied, with the store's file
(wpt_model.store.FILE) and its config's store numbers; store-build.json beside it says how it was built and
what the fit gained on the held-out tokens.
"""

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

WINDOW = 2048
GRID = np.r_[0.0, np.geomspace(1e-3, 0.999, 60)]


def env():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def first_tokens(files, shards, count):
    """The first count tokens of shards, read in order, as uint16."""
    from wpt_corpus.shards import read_shard, shard_file
    found, at = np.zeros(count, dtype=np.uint16), 0
    for shard in shards:
        if at >= count:
            break
        ref = shard_file(shard)
        for row in read_shard(files.path(ref, keep=True)):
            take = min(len(row[0]), count - at)
            found[at:at + take] = row[0][:take]
            at += take
            if at >= count:
                break
        files.release(ref)
    return found[:at]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--orders", type=int, default=4)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--held", type=int, default=2_000_000)
    parser.add_argument("--record", type=Path, help="the corpus's record (wpt.train.find_corpus's) saved as JSON: "
                        "read instead of searching the dock, which takes minutes, when its id is the model's corpus")
    args = parser.parse_args()
    env()
    from wpt_services import dock as dock_api
    from wpt.train import find_corpus, load_data
    from wpt_corpus.files import DockFiles, FileCache, cache_folder
    from wpt_model import ModelConfig, WPT, load_model, load_tokenizer, save_model
    from wpt_model.sequence import WHOLE
    from wpt_model.store import build

    started = time.time()
    provenance = json.loads((args.model / "provenance.json").read_text(encoding="utf-8"))
    total = provenance["steps"][0]["settings"]["prefix_tokens"]  # the start of the corpus the step read
    dock = dock_api.url(Path.cwd() / ".env")
    record = json.loads(args.record.read_text(encoding="utf-8")) if args.record else None
    if record is None or record["id"] != provenance["corpus"]["id"]:
        record = find_corpus(dock, provenance["corpus"]["id"], load_data(provenance["order_name"]))
    folder = args.out.parent / f".{args.out.name}-shards"
    folder.mkdir(parents=True, exist_ok=True)
    files = DockFiles(dock, folder, FileCache(cache_folder(), 10 ** 13))
    train = first_tokens(files, record["shards"]["plain"], total)
    held = first_tokens(files, record["held_out"]["shards"], args.held)
    shutil.rmtree(folder, ignore_errors=True)
    print(f"tokens: {len(train):,} trained on, {len(held):,} held out", flush=True)

    found = build(train, args.orders, args.min_count)
    del train
    print(f"store: {len(found['keys']):,} contexts, {len(found['next_tokens']):,} continuations, "
          f"{round(time.time() - started)} s", flush=True)

    model = load_model(args.model).eval()
    config = ModelConfig(**{**json.loads((args.model / "config.json").read_text(encoding="utf-8")),
                            "store_orders": args.orders, "store_contexts": len(found["keys"]),
                            "store_entries": len(found["next_tokens"])})
    stored = WPT(config).eval()
    stored.load_state_dict({**model.state_dict(), **{f"store.{name}": torch.from_numpy(value)
                                                     for name, value in found.items()},
                            "store.lambdas": stored.store.lambdas, "store.edges": stored.store.edges})
    # the held-out tokens: the model's probability of each, and where the store's longest context falls; on the
    # GPU when there is one
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, store = model.to(device), stored.store.to(device)
    p_model, p_store, cell = [], [], []
    buckets = len(store.edges) + 1
    with torch.no_grad():
        for start in range(0, len(held) - 1, WINDOW):
            ids = torch.from_numpy(held[start:start + WINDOW + 1].astype(np.int64))[None].to(device)
            x, y = ids[:, :-1], ids[0, 1:]
            if y.numel() == 0:
                break
            p_model.append(torch.softmax(model(x).float()[0], -1).gather(1, y[:, None])[:, 0].cpu())
            order_found, number = store.found(x, WHOLE)
            share = store.distribution(order_found, number, config.vocab_size)[0].gather(1, y[:, None])[:, 0]
            bucket = torch.bucketize(store.totals[number[0]].long(), store.edges, right=True)
            p_store.append(share.cpu())
            cell.append((order_found[0] * buckets + bucket).cpu())
    p_model, p_store = torch.cat(p_model).double().numpy(), torch.cat(p_store).double().numpy()
    cell = torch.cat(cell).numpy()
    lambdas = np.zeros((args.orders + 1, buckets))
    for one in np.unique(cell):
        if one < buckets:  # order 0: no context found, the model alone
            continue
        mask = cell == one
        losses = [-np.log((1 - g) * p_model[mask] + g * p_store[mask]).sum() for g in GRID]
        lambdas[one // buckets, one % buckets] = GRID[int(np.argmin(losses))]
    store.lambdas.copy_(torch.from_numpy(lambdas).float())
    weight = lambdas.reshape(-1)[cell]
    alone = -np.log(p_model).mean() / math.log(2)
    mixed = -np.log((1 - weight) * p_model + weight * p_store).mean() / math.log(2)
    print(f"held out: {alone:.4f} bits per token alone, {mixed:.4f} mixed", flush=True)

    shutil.copytree(args.model, args.out)
    with safe_open(args.model / "model.safetensors", framework="pt") as weights:
        header = dict(weights.metadata() or {})
    name = header.pop("tokenizer")
    header.pop("tokenizer_sha256", None)
    save_model(stored, args.out, load_tokenizer(args.model), name, metadata=header)
    (args.out / "store-build.json").write_text(json.dumps({
        "from": str(args.model), "orders": args.orders, "min_count": args.min_count,
        "trained_tokens": total, "held_out_tokens": int(len(held)), "contexts": len(found["keys"]),
        "continuations": len(found["next_tokens"]), "lambdas": lambdas.tolist(),
        "held_out_bits_per_token": {"model": alone, "mixed": mixed}, "seconds": round(time.time() - started)},
        indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
