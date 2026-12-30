# WPT: Workers' Pre-trained Transformer

WPT is a transformer model trained from scratch, only on data whose
license is clear, and published under copyleft (AGPL-3.0-or-later).
Anyone can train it, fine-tune it, run it and change it. It is one of the
projects of Workers' Intelligence Commons, for which intelligence is a
means of production that should stay a common good. Anyone may serve
WPT, for money too; whoever serves a modified version must share it. The
principles are in the association's
[constitution](https://workers-intelligence-commons.org/en/constitution)
and [charter](https://workers-intelligence-commons.org/en/charter).

No model has been published yet.

## How it works

Four parts make a model. The first three know nothing of WPT, talk to
each other only through an API, and will each become a repository of
their own.

- **The depot** holds the data: texts and items such as conversations and
  tasks, each with its license, credits and notice, the human decisions
  that admit or refuse it, and snapshots that fix what may be read. It is
  an SQLite file, and a depot can follow another and pull its updates.
  This repository holds no data.
- **The freight** runs the code a request sends on a snapshot of a depot,
  in a sandbox, and delivers what that code writes.
- **The dock** keeps what machines made, deliveries, corpora, models and
  run records, in a folder or an S3 bucket. Anything on it can be made
  again from what produced it.
- **WPT** turns data into a model and puts it to use. A model order, a
  configuration in `data/orders/`, names a snapshot and the sizes, values
  and training steps of its models. `wpt build-resources` asks the freight
  for the vocabulary and the corpus, `wpt train` trains on them, and
  `wpt eval` and `wpt chat` use the model.

What holds for every model:

- **Clear licenses only.** Data enters only when its license lets the
  weights be distributed under the AGPL; when in doubt, it stays out
  ([docs/licenses.md](docs/licenses.md)). Owners' "no AI training" wishes
  are honored.
- **People decide.** Every decision on data carries the decider's
  declared name and email, which are public; data trains only when
  someone admitted it and nobody refused it.
- **No distillation.** Trained from scratch, with no existing base model
  and no output of another company's model in the data.
- **Provenance travels with the model.** Every model folder names
  everything it learned from, with its credits and licenses, and records
  exactly what produced it.
- **Erasure on request.** An erasure is asked on the depot that holds the
  data: on the public depot, at
  https://depot.workers-intelligence-commons.org/#/erasures. Every later
  corpus is made without it.

## Quick start

Requirements: Linux, [uv](https://docs.astral.sh/uv/), git, a Rust
toolchain (the tokenizer is built from source), and
[bubblewrap](https://github.com/containers/bubblewrap), which the freight
runs code in.

First the settings, and one token for the two services that ask for one:

```sh
uv run scripts/setup.py                    # the PyTorch build for this machine's GPU; export what it asks to
mkdir -p "$HOME/wpt/dock" "$HOME/wpt/freight"
token=$(openssl rand -hex 32)
(umask 077
 echo "me $(printf %s "$token" | sha256sum | cut -d ' ' -f 1)" | tee "$HOME/wpt/dock-tokens" > "$HOME/wpt/freight-tokens"
 sed -e "s|/home/user|$HOME/wpt|" -e "s|^DOCK_TOKEN=.*|DOCK_TOKEN=$token|" \
     -e "s|^FREIGHT_TOKEN=.*|FREIGHT_TOKEN=$token|" .env.example > .env)
```

A depot of your own, with a few texts to train on. Here they are this
repository's documents; the name and email of whoever adds and admits a
text are public:

```sh
me=(--name "Your name" --email you@example.org --accept)
uv run depot new "$HOME/wpt/depot.sqlite" --name first --maintainer "Your name" --takedown-contact you@example.org
uv run depot license add AGPL-3.0-or-later "GNU Affero General Public License v3.0 or later" LICENSE
for text in README.md docs/*.md docs/knowledge/*.md; do
  uv run depot add "$text" --license AGPL-3.0-or-later "${me[@]}"
done
uv run depot decide admit "1=1" "${me[@]}"
uv run depot snapshot new                  # its last line gives the snapshot's name, change and digest
```

The three services, each in a terminal of its own:

```sh
uv run depot serve                                # the texts
uv run dock serve                                 # keeps deliveries, models and runs
DEPOT=http://127.0.0.1:8000 uv run freight serve  # prepares vocabularies and corpora
```

Copy `data/orders/test.json`, a small family of one size, to
`data/orders/first.json`, and replace its `data` by this, with the
snapshot's own name, change and digest:

```json
"data": {
  "depot": "first",
  "snapshot": "2026-12-30T09-00-00Z",
  "change": 40,
  "digest": "the 64 characters of the snapshot's digest",
  "roles": ["pretrain"],
  "total_tokens": 100000,
  "vocabulary": {"size": 2048, "sample_bytes": 400000}
},
```

Then:

```sh
uv run wpt doctor                          # what this machine still lacks, and how to fix it
uv run wpt build-resources first:128       # its vocabulary and corpus, from the freight, on the dock
scripts/detach.sh uv run wpt train first:128 --stream --out runs/first
uv run wpt eval runs/first --battery pretraining  # the tests, into runs/first/evals
uv run wpt chat runs/first                 # continue text with the model
```

It shows every step work, on too little text to learn much. The families of
the repository name snapshots of the public depot,
https://depot.workers-intelligence-commons.org. `wpt doctor` says that the
checkout has an uncommitted file until `first.json` is committed.

Each part has its own command, `wpt`, `depot`, `freight` and `dock`, and
`--help` lists their subcommands and options. Every option also comes
from the environment (`--micro-batch` is `WPT_MICRO_BATCH`).

Long runs start detached (`scripts/detach.sh`, or `scripts\detach.ps1`
on Windows), so closing the terminal does not stop them. Ctrl+C writes a
checkpoint, and the same command with `--resume` goes on.

## Bigger setups

| To | Use |
| --- | --- |
| share data and runs between machines | one `dock serve` all of them reach by its address, `DOCK`; its files may be in a bucket (`DOCK_STORE=s3://bucket/prefix`) |
| move a run to another machine | `--run NAME`, then `--run NAME --resume` there |
| use several GPUs | `--strategy ddp --processes N` |
| train on another machine's GPUs | a gpu worker there (`deploy/gpu-worker/`), named in `WPT_GPU_WORKERS` |
| rent GPUs | `wpt manager`, with `WPT_GPU_WORKERS=N` and `WPT_RENTAL_GPUS` |
| train in one command | `docker compose up` with `deploy/manager/compose.yaml`, once the order's corpus is on the dock |
| teach the model to chat | an order whose `steps` add `answer-as-assistant` |
| teach the model to finish tasks as an agent | an order whose `steps` add `finish-tasks` (needs Docker) |
| work on a depot in a browser | [wic-depot](https://github.com/Workers-Intelligence-Commons/wic-depot), whose clone builds the pages |

## Contributing

Every commit is signed off (`git commit -s`), and `uv run ci/all.py` runs
the checks your change touches before you push; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

- [Licenses](docs/licenses.md): the project's, its dependencies', and what data may enter
- [Questions for legal review](https://github.com/Workers-Intelligence-Commons/wic-www/blob/main/LEGAL-QUESTIONS.html), in English and French
- [Tokenizer](docs/tokenizer.md)
- [Chat format](docs/chat-format.md): conversations as JSON, and how they become tokens
- [Evaluation](docs/evaluation.md)
- [Knowledge](docs/knowledge/): what sizes a model, the evidence and what is open
- [Output notice and attribution](docs/output-notice.md)
- [Publishing models](docs/publishing.md)
- The services WPT works with: [wic-depot](https://github.com/Workers-Intelligence-Commons/wic-depot), [wic-freight](https://github.com/Workers-Intelligence-Commons/wic-freight) and [wic-dock](https://github.com/Workers-Intelligence-Commons/wic-dock)

## License

Code, documents and the weights of WPT models: the
[GNU Affero General Public License, version 3 or later](LICENSE). Text a
WPT model generates: the authors of WPT waive their rights in it under
CC0-1.0 ([OUTPUT-NOTICE](OUTPUT-NOTICE), pending legal review), but
anything it repeats from its training data or its context keeps its own
license. Data built by WPT's tools, corpora and vocabularies, is under the
AGPL as well, while each piece of data inside keeps its own license.
[NOTICE](NOTICE) says where to find a given model's notice.
