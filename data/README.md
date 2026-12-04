# Data descriptions

This folder describes data and models. The data a model learns from
lives in a depot (`depot`), never here.

- `orders/<name>.json`: model families. Each is the configuration of the
  sizes of one model: what they take from the depot, the values of their
  architecture's settings and how they are trained, written once, then a
  table of what varies between sizes. `FAMILY:SIZE` names one size.
- `images/<name>/`: the container images of agentic tasks: a
  `Dockerfile`, and the `lock.json` and `licenses.json` that
  `wpt agent lock-image <name>` writes; `wpt agent build-image <name>`
  builds the image from them on each machine.
- `eval-texts/<set>/`: fixed texts the evaluation reads, which no corpus
  holds (`docs/evaluation.md`, "The fixed texts").
