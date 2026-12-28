"""An OpenAPI description as the tests check with it: the freight's own,
which every answer of the service is checked against, and the copies of the
depot's and the dock's, which the stand-ins check each request of the
freight and each of their own answers against.

    Description(path)
        operations                            {operationId: Operation}
        found(method, path)                   the operation of a request, and its path's parameters; None without one
        check_request(operation, ...)         Undescribed for a request the description does not take
        check_answer(operation, ...)          Undescribed for an answer it does not give
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry
from referencing.jsonschema import DRAFT202012

METHODS = ("get", "head", "put", "post", "delete", "patch")
NAME = "urn:described"


class Undescribed(AssertionError):
    """A request or an answer the description does not allow."""


@dataclass(frozen=True)
class Operation:
    id: str
    method: str
    path: str
    pattern: re.Pattern
    token: bool  # whether it needs one
    parameters: tuple[tuple[dict, str], ...]  # (the parameter, the pointer to it)
    body: str | None  # the pointer to its body
    answers: str  # the pointer to its responses


class Description:
    def __init__(self, path: Path):
        self.document = yaml.safe_load(path.read_text(encoding="utf-8"))
        self._registry = Registry().with_resource(NAME, DRAFT202012.create_resource(self.document))
        self.operations = {}
        for route, item in self.document["paths"].items():
            here = f"/paths/{route.replace('~', '~0').replace('/', '~1')}"
            shared = [f"{here}/parameters/{at}" for at in range(len(item.get("parameters", [])))]
            for method in METHODS:
                if method not in item:
                    continue
                one = item[method]
                own = [f"{here}/{method}/parameters/{at}" for at in range(len(one.get("parameters", [])))]
                self.operations[one["operationId"]] = Operation(
                    one["operationId"], method.upper(), route,
                    re.compile(re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", route)),
                    bool(one.get("security", self.document.get("security", []))),
                    tuple(self._at(pointer) for pointer in shared + own),
                    self._at(f"{here}/{method}/requestBody")[1] if "requestBody" in one else None,
                    f"{here}/{method}/responses")

    def _at(self, pointer: str) -> tuple[dict, str]:
        """What lies at the pointer and where, a $ref followed."""
        found = self.document
        for part in pointer.split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            found = found[int(part)] if isinstance(found, list) else found[part]
        if set(found) == {"$ref"}:
            return self._at(found["$ref"].removeprefix("#"))
        return found, pointer

    def _check(self, value, pointer: str, what: str):
        schema = Draft202012Validator({"$ref": f"{NAME}#{pointer}"}, registry=self._registry)
        wrong = next(schema.iter_errors(value), None)
        if wrong is not None:
            raise Undescribed(f"{what}: {wrong.json_path}: {wrong.message[:400]}")

    def found(self, method: str, path: str) -> tuple[Operation, dict[str, str]] | None:
        for one in self.operations.values():
            match = one.pattern.fullmatch(path)
            if match and one.method == method:
                return one, {name: unquote(value) for name, value in match.groupdict().items()}
        return None

    def check_request(self, operation: Operation, named: dict[str, str], query: dict[str, str], headers, body: bytes):
        """named: the path's parameters; query: one value a name."""
        known = {"path": named, "query": query, "header": headers}
        for parameter, pointer in operation.parameters:
            given = known[parameter["in"]].get(parameter["name"])
            if given is None:
                if parameter.get("required"):
                    raise Undescribed(f"{operation.id} needs {parameter['name']}")
                continue
            if self._at(f"{pointer}/schema")[0].get("type") == "integer":
                given = int(given) if re.fullmatch(r"-?[0-9]+", given) else given
            self._check(given, f"{pointer}/schema", f"{operation.id}, {parameter['name']}")
        extra = set(query) - {parameter["name"] for parameter, _ in operation.parameters if parameter["in"] == "query"}
        if extra:
            raise Undescribed(f"{operation.id} takes no {', '.join(sorted(extra))}")
        if operation.body is None:
            if body:
                raise Undescribed(f"{operation.id} takes no body")
            return
        self._check_content(operation.body, headers.get("Content-Type"), body, f"the body of {operation.id}")

    def check_answer(self, operation: Operation, status: int, headers, body: bytes):
        """body: the bytes, decompressed."""
        answers = self._at(operation.answers)[0]
        said = str(status) if str(status) in answers else "default"
        if said not in answers or (said == "default" and status < 400):
            raise Undescribed(f"{operation.id} never answers {status}")
        answer, pointer = self._at(f"{operation.answers}/{said}")
        if "content" not in answer:
            if body:
                raise Undescribed(f"{operation.id} answers {status} without a body")
            return
        self._check_content(pointer, headers.get("Content-Type"), body, f"the answer {status} of {operation.id}")
        if said == "default" and json.loads(body)["status"] != status:
            raise Undescribed(f"{operation.id} answers {status} and says another status: {body[:200]!r}")

    def _check_content(self, pointer: str, kind: str | None, body: bytes, what: str):
        content = self._at(pointer)[0]["content"]
        if kind not in content:
            raise Undescribed(f"{what} is {', '.join(content)}, not {kind}")
        if kind.endswith("json"):
            self._check(json.loads(body), f"{pointer}/content/{kind.replace('/', '~1')}/schema", what)
