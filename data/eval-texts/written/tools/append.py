"""Append texts from a batch file to written/<lang>.jsonl.

Batch format: each text starts with a line
@@@ <lang> | <kind> | <title>
followed by its body. Ids are numbered after those already in the file.
Refuses texts containing an em or en dash, except on a line of dialogue, one that opens with
a long dash (the usual typography of dialogue in some languages, for example Spanish).
"""
import json, sys, os, re
OUT = "/home/iy/Projets/wpt-llm/data/eval-texts/written"
NAMES = {"fr":"French","en":"English","es":"Spanish","de":"German","zh":"Chinese","ko":"Korean","ja":"Japanese","pt":"Portuguese","ar":"Arabic"}
src = open(sys.argv[1], encoding="utf-8").read()
parts = re.split(r"^@@@ (.+)$", src, flags=re.M)[1:]
texts = []
for head, body in zip(parts[::2], parts[1::2]):
    lang, kind, title = [p.strip() for p in head.split("|", 2)]
    text = body.strip("\n")
    narration = "\n".join(l for l in text.split("\n") if not l.lstrip().startswith("—"))  # a dialogue line keeps its dashes
    if "—" in narration or "–" in text:
        sys.exit(f"dash in {title}: nothing appended")
    texts.append((lang, kind, title, text))
for lang, kind, title, text in texts:  # every text checked before any is written, so a batch is appended whole or not at all
    path = f"{OUT}/{lang}.jsonl"
    # numbered after the highest id, not the line count: a removed text leaves a gap that is never reused
    n = max((int(json.loads(l)["id"].split("-")[1]) for l in open(path, encoding="utf-8")), default=0) if os.path.exists(path) else 0
    rec = {"id": f"{lang}-{n+1:04d}", "language": NAMES[lang], "kind": kind, "title": title, "text": text}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec["id"], kind, len(text.encode()), title)
