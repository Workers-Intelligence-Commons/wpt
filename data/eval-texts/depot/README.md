# Texts no model trains on

The texts the pre-training evaluation reads to measure bits per byte, the
same for every model. Each one is refused in the public depot
(https://depot.workers-intelligence-commons.org) with the reason "used in
the test battery for pre-training", so no snapshot made after its refusal,
and so no corpus built from one, holds it. Two decisions refused them:

| Decision | Change | Texts |
| --- | --- | --- |
| `wic-31832` | 32475 | the first 791 lines of `texts.jsonl` |
| `wic-31833` | 32476 | the last 19 lines |

They were taken from that depot and read at change 32476. Only texts
under `LicenseRef-public-domain` or `CC0-1.0` were taken, so the copy
needs no change.

## Files

- `texts.jsonl`: one text per line, a JSON object with `id` and
  `revision` (the depot's), `domain` (its depot tag: `encyclopedia`,
  `books`, `government`, `research-paper` or `code`), `language` (its
  depot language tag), `title`, `authors`, `address`, `tags`, `license`
  (an id of `licenses.jsonl`), `notice` (the text that proves its license),
  `bytes` and `sha256` (of the UTF-8 content) and `text` (the content, as
  the depot holds it).
- `licenses.jsonl`: the full text of each license used, `{id, name, text}`.

## What it holds

810 texts, 16,591,922 bytes of UTF-8 text:

| Domain | Texts | Bytes | Languages |
| --- | --- | --- | --- |
| encyclopedia | 3 | 2,537,346 | en |
| books | 37 | 4,506,733 | en, fr, it, de, es, pt, nl, sv, he, hu, la, cy, da, fi, pl, eo |
| government | 155 | 3,255,962 | en |
| research-paper | 108 | 3,288,464 | en |
| code | 507 | 3,003,417 | en (Python, JavaScript, Java, Rust, C++, Go, PHP, Ruby, HTML, Markdown; Python PEPs) |

The depot holds no public-domain or CC0 text in Chinese, Korean, Japanese
or Arabic in these domains, and its public-domain or CC0 encyclopedia
texts are all books in English.
