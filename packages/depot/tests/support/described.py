"""A service's OpenAPI description, read to check what is sent to the
service and what it answers."""

import json
import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qsl, unquote

import jsonschema
import yaml
from referencing import Registry
from referencing.jsonschema import DRAFT202012

METHODS = ("get", "put", "post", "delete", "head")


class Apart(AssertionError):
    """What was sent or answered is not what the description says."""


class Operation(NamedTuple):
    id: str
    method: str
    path: str
    described: dict
    parameters: list[dict]


class Description:
    def __init__(self, path):
        text = Path(path).read_text(encoding="utf-8")
        # each reference made absolute, so that any piece of the description can be read alone
        self.whole = yaml.safe_load(text.replace('"#/components/', '"urn:described#/components/'))
        self._registry = Registry().with_resource("urn:described", DRAFT202012.create_resource(self.whole))
        self.operations = [
            Operation(one["operationId"], method.upper(), route, one,
                      [self.read(each) for each in (*routes.get("parameters", []), *one.get("parameters", []))])
            for route, routes in self.whole["paths"].items() for method, one in routes.items() if method in METHODS]
        described = self.whole["components"]["responses"]["Problem"]["description"]
        self.statuses = {}  # the status of each problem's code, as the description's prose gives it
        for codes, status in re.findall(r"((?:`\w+`(?:, | and )?)+) (\d{3})", " ".join(described.split())):
            self.statuses |= dict.fromkeys(re.findall(r"`(\w+)`", codes), int(status))

    def read(self, value: dict) -> dict:
        """A value, or what it refers to."""
        while "$ref" in value:
            found = self.whole
            for name in value["$ref"].removeprefix("urn:described#/").split("/"):
                found = found[name]
            value = found
        return value

    def valid(self, schema: dict, value) -> bool:
        return self._validator(schema).is_valid(value)

    def _validator(self, schema):
        return jsonschema.Draft202012Validator(schema, registry=self._registry)

    def _check(self, what: str, schema: dict, value):
        for error in self._validator(schema).iter_errors(value):
            raise Apart(f"{what}: {error.message[:300]} at {list(error.absolute_path)}")

    def operation(self, method: str, target: str) -> tuple[Operation, dict]:
        """The operation a request asks, and the values of its path."""
        path = target.partition("?")[0]
        for one in self.operations:
            found = re.fullmatch(re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", one.path), path)
            if found and one.method == method:
                return one, {name: unquote(value) for name, value in found.groupdict().items()}
        raise Apart(f"no operation {method} {path}")

    def check_request(self, method: str, target: str, headers, body: bytes) -> tuple[Operation, dict]:
        """The operation asked and the values it was given. Apart when the request is not as described."""
        operation, given = self.operation(method, target)
        query = dict(parse_qsl(target.partition("?")[2], keep_blank_values=True))
        for one in operation.parameters:
            name = one["name"]
            value = {"path": given, "query": query, "header": headers}[one["in"]].get(name)
            if value is None:
                if one.get("required"):
                    raise Apart(f"{operation.id}: {name} is missing")
                continue
            if self.read(one["schema"]).get("type") == "integer" and re.fullmatch(r"-?\d+", value):
                value = int(value)
            self._check(f"{operation.id}: {name}", one["schema"], value)
            given[name] = value
        if strange := set(query) - {one["name"] for one in operation.parameters}:
            raise Apart(f"{operation.id}: {strange} is not described")
        asked = operation.described.get("requestBody")
        if asked is None:
            if body:
                raise Apart(f"{operation.id}: a body is sent")
        else:
            [(kind, content)] = self.read(asked)["content"].items()
            if headers.get("Content-Type") != kind:
                raise Apart(f"{operation.id}: the body is sent as {headers.get('Content-Type')}, not {kind}")
            if kind == "application/json":
                self._check(f"{operation.id}: the body", content["schema"], json.loads(body))
        return operation, given

    def check_answer(self, operation: Operation, status: int, headers, body: bytes):
        """Apart when the answer, its body decompressed, is not as described."""
        answers = operation.described["responses"]
        told = answers.get(str(status)) or answers.get("default")
        if told is None:
            raise Apart(f"{operation.id}: the status {status} is not described")
        content = self.read(told).get("content")
        if content is None:
            if body:
                raise Apart(f"{operation.id}: {status} has a body")
            return
        [(kind, described)] = content.items()
        if headers.get("Content-Type") != kind:
            raise Apart(f"{operation.id}: {status} comes as {headers.get('Content-Type')}, not {kind}")
        if kind != "application/octet-stream":
            value = json.loads(body)
            self._check(f"{operation.id}: {status}", described["schema"], value)
            if kind == "application/problem+json" and not status == value["status"] == self.statuses[value["code"]]:
                raise Apart(f"{operation.id}: {value['code']} comes with the status {status}")
