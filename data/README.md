# Data descriptions

This folder describes data and models; it never holds data itself. The
data lives in a depot (`depot`).

- `orders/<name>.json`: model families. Each is the configuration of the
  sizes of one model: what they take from the depot, the values of their
  architecture's settings and how they are trained, written once, then a
  table of what varies between sizes. `FAMILY:SIZE` names one size. See
  [docs/model.md](../docs/model.md), "Model families".
- `images/<name>/`: the container images of agentic tasks: a
  `Dockerfile`, and the `lock.json` and `licenses.json` that
  `wpt agent lock-image <name>` writes; `wpt agent build-image <name>`
  builds the image from them on each machine. See
  [docs/training.md](../docs/training.md).
