"""The code the tests' requests send: two programs that talk to the freight as
docs/api/freight.md says ("The exchange with the code"), with Python's own
library alone."""

# The program walk, as its settings say: first sends each message of `raw` as it is and reads its answer; then
# lists the snapshot `page` entries at a time; reads the content of the first `read` texts (every one by default)
# and writes them, one a line, into texts.txt in pieces (open, append, close); asks the credits of the first
# `credit`; keeps a JSON value and bytes in the store and reads them back; reads every file of each input unless
# `read_inputs` is false; writes summary.json; then says failed with the reason `fail`, or done.
WALK = r'''
import json, sys

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def send(message, content=None):
    if content is not None:
        message = {**message, "bytes": len(content)}
    stdout.write(json.dumps(message).encode() + b"\n")
    if content is not None:
        stdout.write(content)
    stdout.flush()


def read():
    message = json.loads(stdin.readline())
    return message, stdin.read(message["bytes"]) if "bytes" in message else None


def ask(message, content=None):
    send(message, content)
    return read()


def depot(call, **args):
    return ask({"type": "depot", "call": call, "args": args})


def main():
    start, _ = read()
    settings = start["settings"]
    for one in settings.get("raw", []):
        ask(one)
    entries, after = [], None
    while True:
        answer, _ = depot("listing", after=after, limit=settings.get("page", 5))
        entries += answer["answer"]["entries"]
        after = answer["answer"]["after"]
        if after is None:
            break
    texts = [one for one in entries if one["piece"] is None][:settings.get("read", len(entries))]
    answer, data = depot("contents", asked=[[one["id"], one["revision"], None] for one in texts])
    ask({"type": "open", "path": "texts.txt"})
    at = 0
    for size in answer["answer"]:
        ask({"type": "append", "path": "texts.txt"}, data[at:at + size] + b"\n")
        at += size
    ask({"type": "close", "path": "texts.txt"})
    credited = texts[:settings.get("credit", 1)]
    credits, _ = depot("credits", texts=[[one["id"], one["revision"]] for one in credited])
    ask({"type": "put", "name": "count", "value": len(texts)})
    ask({"type": "put", "name": "blob"}, b"\x00\x01")
    count, _ = ask({"type": "get", "name": "count"})
    _, blob = ask({"type": "get", "name": "blob"})
    missing, _ = ask({"type": "get", "name": "missing"})
    inputs = {}
    for name, one in sorted(start["inputs"].items()):
        if settings.get("read_inputs", True):
            for file in one["files"]:
                _, data = ask({"type": "input", "name": name, "path": file["path"]})
                _, part = ask({"type": "input", "name": name, "path": file["path"], "span": [1, 3]})
                inputs[f"{name}/{file['path']}"] = [len(data), part.decode()]
    ask({"type": "write", "path": "summary.json"}, json.dumps({"texts": len(texts)}).encode())
    if settings.get("fail"):
        send({"type": "failed", "reason": settings["fail"]})
        return
    send({"type": "log", "level": "INFO", "text": "walked"})
    send({"type": "done", "result": {
        "texts": len(texts), "count": count["value"], "blob": blob.hex(), "missing": missing["value"],
        "licenses": [one["licenses"] for one in credits["answer"]], "inputs": inputs, "threads": start["threads"],
        "summary": sorted(start["snapshot"]["summary"])}})
'''

# The program ahead: lists the snapshot, then asks the content of each text, a span of each and the contents of all
# without reading an answer, then reads every answer in order and writes them into read.txt, one a line; with `bad`,
# its third question asks that revision of the first text instead.
AHEAD = r'''
import json, sys

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer


def send(message, content=None):
    if content is not None:
        message = {**message, "bytes": len(content)}
    stdout.write(json.dumps(message).encode() + b"\n")
    if content is not None:
        stdout.write(content)
    stdout.flush()


def read():
    message = json.loads(stdin.readline())
    return message, stdin.read(message["bytes"]) if "bytes" in message else None


def ask(message, content=None):
    send(message, content)
    return read()


def depot(call, **args):
    return ask({"type": "depot", "call": call, "args": args})


def main():
    start, _ = read()
    settings = start["settings"]
    answer, _ = depot("listing", limit=100)
    texts = [[one["id"], one["revision"]] for one in answer["answer"]["entries"]]
    asked = [{"call": "content", "args": {"text": text, "revision": revision}} for text, revision in texts]
    if "bad" in settings:
        asked[2] = {"call": "content", "args": {"text": texts[0][0], "revision": settings["bad"]}}
    asked += [{"call": "content", "args": {"text": text, "revision": revision, "span": [2, 9]}}
              for text, revision in texts]
    asked.append({"call": "contents", "args": {"asked": [[text, revision, None] for text, revision in texts]}})
    for one in asked:
        send({"type": "depot", **one})
    found = [read()[1] for _ in asked]
    ask({"type": "write", "path": "read.txt"}, b"\n".join(found))
    send({"type": "done", "result": {"asked": len(asked)}})
'''


def code(**files) -> dict:
    """Code of the files given (module name: text), entered at walk:main."""
    return {"files": {f"{name}.py": text for name, text in files.items()}, "entry": "walk:main"}
