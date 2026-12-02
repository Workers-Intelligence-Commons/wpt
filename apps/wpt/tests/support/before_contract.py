"""Corpus delivery notes in the shapes the freight wrote before its current
contract, made from a note of today's corpus job, for the tests of
wpt.old_deliveries."""

import hashlib


def as_texts(note: dict, key: str) -> dict:
    """A corpus delivery's note as the freight wrote one of texts before its current contract: no read log, its
    parts in `parts`, its text files named by part and path, its items tables in `tables`."""
    names = [one["name"] for one in note["result"]["parts"]]
    by_path = {one["path"]: one for one in note["files"]}
    settings = {one["name"]: one for one in note["request"]["settings"]["parts"]}

    def bare(name, path):
        return path.removeprefix(f"{name}/")

    parts = [{"name": made["name"], "items": made["items"], "bytes": made["bytes"], "weight": made["weight"],
              "selection": {"settings": settings[made["name"]], "result": made["selection"]},
              "result": {"files": {kind: [{**one, "path": bare(made["name"], one["path"])} for one in found]
                                   for kind, found in made["files"].items()},
                         "tasks": made["tasks"] and {**made["tasks"],
                                                     "path": bare(made["name"], made["tasks"]["path"])},
                         "fingerprints": made["fingerprints"], "plain_bytes": made["plain_bytes"],
                         "items_bytes": made["items_bytes"]}}
             for made in note["result"]["parts"]]
    texts = {path for made in note["result"]["parts"] for found in made["files"].values() for path in
             (one["path"] for one in found)}
    tables = note["result"]["tables"]
    return {"key": key, "id": hashlib.sha256(key.encode()).hexdigest(), "depot": note["depot"],
            "snapshot": note["snapshot"], "made_at": note["made_at"], "request": {"depot": note["depot"]},
            "erasures": [], "parts": parts,
            "files": [{**by_path[path], "part": path.split("/")[0], "path": path.split("/", 1)[1]} for path in texts
                      if path.split("/")[0] in names],
            "tables": {"items": [by_path[path] for made in note["result"]["parts"] for path in made["items_files"]],
                       "licenses": by_path[tables["licenses"]], "notices": by_path[tables["notices"]]}}


def as_tokens(note: dict, key: str, tokens: dict, vocabulary: str) -> dict:
    """A corpus delivery's note as the freight wrote one delivered as tokens (wpt-tokens) before its current
    contract: its held-out part's token files (tokens, as wpt_corpus.tokens gives them) made with the vocabulary of
    the delivery of that key."""
    (made,) = [one for one in note["result"]["parts"] if one["name"] == "held_out"]
    plain = tokens["shards"]["plain"]
    return {"key": key, "id": hashlib.sha256(key.encode()).hexdigest(), "depot": note["depot"],
            "snapshot": note["snapshot"], "made_at": note["made_at"], "erasures": [],
            "preparation": {"name": "wpt-tokens", "inputs": {"vocabulary": vocabulary}},
            "portions": [{"name": "held_out", "items": made["items"], "bytes": made["bytes"]}],
            "files": [{"path": f"held_out/{one['path']}", "key": one["key"], "sha256": one["sha256"]} for one in plain],
            "result": {"portions": {"held_out": {
                "shards": {"plain": [{"path": f"held_out/{one['path']}", "token_sha256": one["token_sha256"],
                                      "tokens": one["tokens"]} for one in plain]},
                "total_tokens": tokens["total_tokens"]}}}}
