"""Every route of openapi.yaml, asked over HTTP, and each answer checked against what the description says of it."""

import hashlib
import json
import re
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

SPEC = yaml.safe_load((Path(__file__).parents[1] / "openapi.yaml").read_text(encoding="utf-8"))
METHODS = ("get", "head", "put", "post", "delete")
CONTENT = b"what a file holds\n" * 100
SHA = hashlib.sha256(CONTENT).hexdigest()
FILE, NONE, RUN = {"key": "models/m/file"}, {"key": "models/none"}, "/v1/runs/run-1"
LINES = {"writer": "w1", "sequence": 1}
STATUS = {"invalid": 400, "unauthorized": 401, "not_found": 404, "mixed_record": 409, "out_of_sequence": 409,
          "range_not_satisfiable": 416, "digest_mismatch": 422, "corrupt": 500, "internal": 500, "unavailable": 503}

# (operation, path, what the request holds, the status its answer must have), in the order they are asked
ASKED = [
    ("getHealth", "/v1/health", {}, 204),
    ("putFile", "/v1/file", {"params": FILE | {"sha256": SHA}, "content": CONTENT}, 200),
    ("putFile", "/v1/file", {"params": FILE | {"sha256": "0" * 64}, "content": CONTENT}, 422),
    ("putFile", "/v1/file", {"params": {"key": "/not/a/key"}, "content": CONTENT}, 400),
    ("headFile", "/v1/file", {"params": FILE}, 200),
    ("headFile", "/v1/file", {"params": NONE}, 404),
    ("getFile", "/v1/file", {"params": FILE}, 200),
    ("getFile", "/v1/file", {"params": FILE, "headers": {"Range": "bytes=5-20"}}, 206),
    ("getFile", "/v1/file", {"params": FILE, "headers": {"Range": "bytes=99999-"}}, 416),
    ("getFile", "/v1/file", {"params": NONE}, 404),
    ("listFiles", "/v1/files", {"params": {"prefix": "models/"}}, 200),
    ("listFiles", "/v1/files", {"params": {"prefix": "", "limit": 0}}, 400),
    ("listFolders", "/v1/folders", {"params": {"prefix": "models/"}}, 200),
    ("listFolders", "/v1/folders", {"params": {"prefix": "models"}}, 400),
    ("deleteFile", "/v1/file", {"params": FILE}, 204),
    ("putContent", f"/v1/contents/{SHA}", {"content": CONTENT}, 200),
    ("putContent", f"/v1/contents/{SHA}", {"content": b"another"}, 422),
    ("headContent", f"/v1/contents/{SHA}", {}, 200),
    ("headContent", f"/v1/contents/{'0' * 64}", {}, 404),
    ("getContent", f"/v1/contents/{SHA}", {}, 200),
    ("getContent", f"/v1/contents/{SHA}", {"headers": {"Range": "bytes=-7"}}, 206),
    ("getContent", f"/v1/contents/{'0' * 64}", {}, 404),
    ("putRecord", "/v1/record", {"params": {"key": "models/m/record.json"}, "json": {"id": "m"}}, 200),
    ("putRecord", "/v1/record", {"params": {"key": "models/m/record.json"}, "json": ["not an object"]}, 400),
    ("getRecord", "/v1/record", {"params": {"key": "models/m/record.json"}}, 200),
    ("getRecord", "/v1/record", {"params": NONE}, 404),
    ("putResult", "/v1/results/builds/abc", {"params": {"made_by": "a-commit"}, "content": CONTENT}, 200),
    ("putResult", "/v1/results/builds/abc", {"params": {"made_by": "two words"}, "content": CONTENT}, 400),
    ("getResult", "/v1/results/builds/abc", {}, 200),
    ("getResult", "/v1/results/builds/none", {}, 404),
    ("appendRunLines", f"{RUN}/files/events.jsonl/lines", {"params": LINES, "content": b"one\n"}, 204),
    ("appendRunLines", f"{RUN}/files/events.jsonl/lines", {"params": LINES | {"sequence": 3}, "content": b"x\n"}, 409),
    ("writeRunFile", f"{RUN}/files/start.json", {"content": b"{}"}, 204),
    ("writeRunFile", f"{RUN}/files/events.jsonl", {"content": b"{}"}, 409),
    ("appendRunLines", f"{RUN}/files/start.json/lines", {"params": LINES, "content": b"one\n"}, 409),
    ("readRunFile", f"{RUN}/files/events.jsonl", {}, 200),
    ("readRunFile", f"{RUN}/files/none", {}, 404),
    ("readRunFile", f"{RUN}/files/events.jsonl", {"params": {"cursor": "not one"}}, 400),
    ("listRunFiles", f"{RUN}/files", {}, 200),
    ("listRunFiles", "/v1/runs/none/files", {}, 200),
    ("listRuns", "/v1/runs", {}, 200),
    ("endRun", f"{RUN}/end", {}, 204),
    ("endRun", f"{RUN}/end", {}, 204),
]


def found(node):
    """What a reference of the description points at, or the node itself."""
    while "$ref" in node:
        target = SPEC
        for part in node["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        node = target
    return node


def check(value, schema):
    Draft202012Validator({**schema, "components": SPEC["components"]}).validate(value)


def check_answer(operation, answer):
    described = operation["responses"].get(str(answer.status_code)) or operation["responses"]["default"]
    described = found(described)
    for name, header in described.get("headers", {}).items():
        header = found(header)
        assert name in answer.headers or not header.get("required", name == "Content-Range"), name
        if name in answer.headers:
            value = answer.headers[name]
            check(int(value) if header["schema"]["type"] == "integer" else value, header["schema"])
    if "content" not in described:
        assert not answer.content
        return
    [(media, body)] = described["content"].items()
    assert answer.headers["content-type"] == media
    if media != "application/octet-stream":
        check(answer.json(), body["schema"])
    if media == "application/problem+json":
        assert answer.json()["status"] == answer.status_code == STATUS[answer.json()["code"]]


def test_every_route_answers_as_the_description_says(dock):
    operations = {operation["operationId"]: (method, path, operation) for path, item in SPEC["paths"].items()
                  for method, operation in item.items() if method in METHODS}
    assert {name for name, *_ in ASKED} == set(operations)
    for name, path, holds, status in ASKED:
        method, template, operation = operations[name]
        assert re.fullmatch(re.sub(r"\{\w+\}", "[^/]+", template), path)
        opened = operation.get("security") == []  # anyone may ask it
        if not opened:
            refused = dock.anyone.request(method, path, **holds)
            assert refused.status_code == 401, (name, refused.text)
            check_answer(operation, refused)
        answer = (dock.anyone if opened else dock.client).request(method, path, **holds)
        assert answer.status_code == status, (name, holds, answer.text)
        check_answer(operation, answer)


def test_what_is_not_a_route_is_a_problem_too(dock):
    for method, path, status in (("GET", "/v1/nothing", 404), ("DELETE", "/v1/files", 400), ("POST", "/v1/file", 400)):
        answer = dock.client.request(method, path)
        assert answer.status_code == status and answer.headers["content-type"] == "application/problem+json"
        check(json.loads(answer.content), SPEC["components"]["schemas"]["Problem"])
    assert dock.client.head("/v1/files", params={"prefix": ""}).status_code == 400
