"""The service layer of the orders, the task images and the evaluation's texts.

Every file of these kinds is opened here and nowhere else:

    data/orders/<name>.json              a model family: what its sizes share, then the table of its sizes
    data/images/<name>/Dockerfile         a container image of agentic tasks (and any file it copies)
                      + lock.json, licenses.json (written by `wpt agent lock-image`)
                      + tools.json, the shared pool of tools its programs answer (optional)
    data/eval-texts/<set>/*.jsonl         a fixed set of texts the evaluation reads, one JSON object a line

A Orders hands out documents and bytes, never a path under data/; docker
gets an image's files as a tar archive made from image_files. People write
the orders and tools.json themselves; the generated files (image locks and
image license lists) are written only through
write_generated, by the command that makes them. The audit hook of
guard.py refuses any other code that reaches these files.

Every read is checked: a family against its schema and the rules of its
table (family.py), each size's model order against the model order's
schema (InvalidOrder), and check() and problems() add the rules on each
size's data part. An order's data part
names a snapshot of a depot, its change and digest, the roles of its
corpus's parts, the shares by tag, the sizes and the vocabulary, named
by its sha256 or learned for the data part from a sample of a number of
bytes; a data part that names a dataset instead is refused, saying that an
order names a snapshot. An order whose depot, snapshot, digest or
vocabulary is still empty passes its schema, so it reads, and the check
names it for a person to fill in; the check also refuses shares that name
a tag twice or sum above 1, a size of the finetune part in a data
part whose roles leave it out, a held-out part in a data part whose
total_tokens is too small for it (HELD_OUT_MIN_TOKENS), and an order that
starts from a trained model (`start`) with a vocabulary it learns: its
vocabulary is the start's, named by its sha256.
"""

import json
import os
import re
import shutil
import subprocess
from functools import cache
from importlib import resources
from pathlib import Path

import jsonschema

from . import family as families
from .errors import InvalidOrder, NotFound, OrderError
from .guard import guard

DATA_FOLDER = "data"  # the repository's data, a top-level folder of its root
NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
FAMILY = "family"  # the one kind of order file, data/orders/<name>.json
IMAGE_FILES = {"dockerfile": "Dockerfile", "image-lock": "lock.json", "image-licenses": "licenses.json",
               "image-tools": "tools.json"}
# every kind of file, by its name: its JSON schema (None for a text kind), and the command that writes a
# generated kind (None: people write it)
KINDS = {
    FAMILY: ("family", None),
    "dockerfile": (None, None),
    "image-lock": ("image-lock", "wpt agent lock-image"),
    "image-licenses": ("image-licenses", "wpt agent lock-image"),
    "image-tools": ("image-tools", None),
}
MODEL = "model"  # the schema of a model order, what a size of a family resolves to
SIZE_OF = ":"  # FAMILY:SIZE[:RUN] names one size of a family (or another run of it) wherever an order's name goes
#                (Orders.model_order)
BUILT_IN_TOOLS = ("read", "write", "edit", "bash")  # the tools every task can offer (wpt_agent.tools)
ASK = "ask"  # the tool a task with replies offers
# the least total_tokens of a data part whose roles hold held_out, wpt_corpus.roles.HELD_OUT_MIN_TOKENS (64 MiB),
# which this package cannot import
HELD_OUT_MIN_TOKENS = 64 * 1024 * 1024
# characters str.splitlines() splits on that JSON may hold raw inside a string
LINE_BREAKS = {" ": "\\u2028", " ": "\\u2029", "\x85": "\\u0085"}


@cache
def schema(name: str) -> dict:
    """The JSON schema of that name (a kind's, KINDS)."""
    return json.loads(resources.files(__package__).joinpath(f"schemas/{name}.schema.json").read_text())


@cache
def _validator(name: str):
    """One validator per schema: jsonschema.validate checks the schema itself
    on every call, which costs more than checking a small document."""
    document = schema(name)
    jsonschema.validators.validator_for(document).check_schema(document)
    return jsonschema.validators.validator_for(document)(document)


def validate(document, kind: str, where: str):
    """InvalidOrder unless the document is a valid file of that kind, or
    for MODEL a valid model order; where names it in the message."""
    if kind == MODEL and isinstance(document, dict) and "dataset" in (document.get("data") or {}):
        raise InvalidOrder(f"{where}: at data: names a dataset; an order names a snapshot of a depot, with its "
                           "change and digest")
    error = jsonschema.exceptions.best_match(_validator(MODEL if kind == MODEL else KINDS[kind][0])
                                             .iter_errors(document))
    while error is not None and error.validator == "oneOf" and error.context:
        error = _nearest_shape(error)
    if error is not None:
        place = "/".join(map(str, error.absolute_path)) or "(top level)"
        raise InvalidOrder(f"{where}: at {place}: {error.message}")


def _nearest_shape(error):
    """The error to report for a value that matches none of the shapes a
    oneOf offers (a vocabulary named neither by its sha256 nor by the bytes
    of its sample): the best of the shape that failed with the fewest
    errors (the first shape on a tie), so the message names a field
    instead of the whole value."""
    by_shape = {}
    for found in error.context:
        by_shape.setdefault(found.schema_path[0], []).append(found)
    nearest = min(sorted(by_shape), key=lambda shape: len(by_shape[shape]))
    return jsonschema.exceptions.best_match(by_shape[nearest])


def dump_json(document) -> str:
    """How every file of these kinds is written: 2-space indent, UTF-8
    characters kept, U+2028, U+2029 and U+0085 as escapes so that no line
    splitter cuts a line of JSON, final newline."""
    text = json.dumps(document, indent=2, ensure_ascii=False)
    for character, escape in LINE_BREAKS.items():
        text = text.replace(character, escape)
    return text + "\n"


def check_declared(where: str, names: list[str]):
    """InvalidOrder when a declared tool takes the name of a tool every task
    has, or is declared twice (a task's tools, an image's pool)."""
    for name in names:
        if name in BUILT_IN_TOOLS or name == ASK or names.count(name) > 1:
            raise InvalidOrder(f"{where}: the tool {name!r} is declared twice, or takes the name of a tool every "
                                f"task has ({', '.join(BUILT_IN_TOOLS)}, {ASK})")


def _empty_data(where: str, data: dict, place: str):
    """InvalidOrder naming the fields of a data part that a person has not
    filled in yet: the depot's public address, the snapshot's name and
    digest and the sha256 of a vocabulary named by it."""
    empty = [key for key in ("depot", "snapshot", "digest") if not data[key]]
    empty += ["vocabulary.sha256"] if "sha256" in data["vocabulary"] and not data["vocabulary"]["sha256"] else []
    if empty:
        raise InvalidOrder(f"{where}: {', '.join(f'{place}{key}' for key in empty)} empty: a person names the "
                            f"depot's public address and its snapshot, with the snapshot's digest and, for a "
                            f"vocabulary named by its sha256, that sha256")


def _shares(where: str, data: dict, place: str):
    """InvalidOrder for shares a corpus cannot be built with: a tag named
    twice, shares summing above 1, or shares all 0 (give none instead)."""
    shares = data.get("shares") or []
    tags = [one["tag"] for one in shares]
    repeated = sorted({tag for tag in tags if tags.count(tag) > 1})
    if repeated:
        raise InvalidOrder(f"{where}: {place}shares name a tag more than once: {', '.join(repeated)}")
    total = sum(one["share"] for one in shares)
    if total > 1 + 1e-9:
        raise InvalidOrder(f"{where}: {place}shares sum to {total:g}, above 1: each is a part of the plain text")
    if shares and not total:
        raise InvalidOrder(f"{where}: {place}shares are all 0: give one a share above 0, or give no shares")


def _finetune(where: str, data: dict, place: str):
    """InvalidOrder for a size of the finetune part (finetune_tokens) in a
    data part whose roles leave that part out (the schema checks the
    roles themselves)."""
    if "finetune_tokens" in data and "finetune" not in (data.get("roles") or []):
        raise InvalidOrder(f"{where}: {place}finetune_tokens sizes the finetune part, which {place}roles leave "
                            "out: add finetune to the roles, or give no finetune_tokens")


def _held_out(where: str, data: dict, place: str):
    """InvalidOrder for a data part whose roles hold
    held_out (left out: they do) with a total_tokens under
    HELD_OUT_MIN_TOKENS, too small a corpus for the held-out part
    (wpt_corpus.roles); data is a size's resolved one, which asks for the
    corpus it shares."""
    total = data.get("total_tokens")
    if ("held_out" in (data.get("roles") or ["held_out"]) and total is not None
            and total < HELD_OUT_MIN_TOKENS):
        raise InvalidOrder(f"{where}: {place}total_tokens {total:,} is too small for the held-out part, which "
                           f"needs at least {HELD_OUT_MIN_TOKENS:,}: name {place}roles without held_out, such as "
                           "[\"pretrain\"], or ask for more tokens")


def _start(where: str, order: dict):
    """InvalidOrder for an order that starts from a trained model (`start`)
    and learns its vocabulary: the start's vocabulary is a file the dock
    holds, which the data part names by its sha256 (wpt train checks that it
    is the start's)."""
    if "start" in order and "sha256" not in order["data"]["vocabulary"]:
        raise InvalidOrder(f"{where}: the order starts from the model {order['start']['model']}, whose vocabulary "
                           "is its own: name it by its sha256 and size in data.vocabulary instead of learning one")


class Orders:
    """The orders and task images of the repository at root."""

    def __init__(self, root):
        self.root = Path(root)
        self._data = self.root / DATA_FOLDER
        guard(self._data, __file__)

    @classmethod
    def find(cls, start=None) -> "Orders":
        """The nearest folder at or above start (default: the current folder)
        holding data/orders; NotFound when there is none."""
        here = Path(start or Path.cwd()).resolve()
        for folder in (here, *here.parents):
            if (folder / DATA_FOLDER / "orders").is_dir():
                return cls(folder)
        raise NotFound(f"no data/orders folder at or above {here}")

    def data_folder(self) -> str:
        """The data folder's path from the repository's root, with /: what a
        copy of the repository's code leaves out (wpt_worker.manager)."""
        return self._data.relative_to(self.root).as_posix()

    # -- where each kind lives ---------------------------------------------------
    def _path(self, kind: str, name: str) -> Path:
        """The file of that kind and name; NotFound for an unknown kind or a
        name that is not one (so no name reaches outside its folder)."""
        if kind not in KINDS:
            raise NotFound(f"no kind of file named {kind!r}; the kinds are {', '.join(KINDS)}")
        if not NAME.fullmatch(name):
            raise NotFound(f"no {kind} {name!r}: a name is lowercase a-z, 0-9, '.', '_' and '-'")
        if kind == FAMILY:
            return self._data / "orders" / f"{name}.json"
        return self._data / "images" / name / IMAGE_FILES[kind]

    def relative(self, kind: str, name: str) -> str:
        """The file's place in the repository, for messages and records:
        data/... with forward slashes."""
        return self._path(kind, name).relative_to(self.root).as_posix()

    def exists(self, kind: str, name: str) -> bool:
        return self._path(kind, name).is_file()

    def names(self, kind: str) -> list[str]:
        """The names of the existing files of a kind, sorted."""
        if kind == FAMILY:
            folder = self._data / "orders"
            return sorted(p.stem for p in folder.glob("*.json")) if folder.is_dir() else []
        if kind not in KINDS:
            raise NotFound(f"no kind of file named {kind!r}; the kinds are {', '.join(KINDS)}")
        return [name for name in self.image_names() if (self._data / "images" / name / IMAGE_FILES[kind]).is_file()]

    def _load(self, kind: str, name: str) -> dict:
        """The JSON file of that kind, validated; NotFound when it does not exist."""
        path = self._path(kind, name)
        if not path.is_file():
            raise NotFound(f"no {kind} {name!r} ({self.relative(kind, name)} does not exist)")
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise InvalidOrder(f"{self.relative(kind, name)}: {error}") from error
        validate(document, kind, self.relative(kind, name))
        return document

    # -- orders -----------------------------------------------------------------
    def family(self, name: str) -> dict:
        """The family file of that name, validated against its schema and
        the rules of its table (family.check); NotFound when it does not
        exist, InvalidOrder for one the check refuses."""
        document = self._load(FAMILY, name)
        try:
            families.check(document)
        except ValueError as error:
            raise InvalidOrder(f"{self.relative(FAMILY, name)}: {error}") from None
        return document

    def _named(self, given: str) -> tuple[str, dict, str, str]:
        """(the family's name, its document, the size, the run: '' for the
        size's own) that FAMILY:SIZE[:RUN] names; NotFound for another
        shape, or a family or size that does not exist."""
        name, separated, rest = given.partition(SIZE_OF)
        size, _, run = rest.partition(SIZE_OF)
        if not separated or not size:
            listed = f": its sizes are {', '.join(families.sizes(self.family(name)))}" \
                if separated and self.exists(FAMILY, name) else ""
            raise NotFound(f"{given!r} names no size: an order is FAMILY:SIZE, a size of a family file of "
                           f"data/orders/, or FAMILY:SIZE:RUN, another run of it{listed}")
        document = self.family(name)
        if size not in families.sizes(document):
            raise NotFound(f"no size {size!r} in the family {name}; its sizes are "
                           f"{', '.join(families.sizes(document))}")
        return name, document, size, run

    def data_part(self, given: str) -> dict:
        """The data part of the model order FAMILY:SIZE[:RUN] names
        (model_order): the corpus the size reads, which a run of it reads
        too. NotFound and InvalidOrder as model_order."""
        name, document, size, _ = self._named(given)
        return self._resolved(name, document, size)["data"]

    def _resolved(self, name: str, document: dict, size: str, run: str = "", updates=None) -> dict:
        try:
            order = families.run_order(document, size, run, updates)
        except ValueError as error:
            if run and run not in families.runs(document, size):
                raise NotFound(f"family {name}: {error}") from None
            raise InvalidOrder(f"{self.relative(FAMILY, name)}, size {size}: {error}") from None
        validate(order, MODEL, f"{self.relative(FAMILY, name)}, size {size}")
        return order

    def model_order(self, given: str, updates=None) -> dict:
        """The model order FAMILY:SIZE names, that size of the family file
        data/orders/FAMILY.json with its values in place (family.resolve),
        checked against the model order's schema; FAMILY:SIZE:RUN,
        another run of that size (a decay branch, a learning rate of the
        check: family.runs), whose branches need updates(entry), the
        updates a step entry makes (its environment's). NotFound when there
        is no such family, size or run; InvalidOrder when the family or the
        size's order is refused."""
        name, document, size, run = self._named(given)
        return self._resolved(name, document, size, run, updates)

    def generated(self, kind: str, name: str) -> dict | None:
        """A generated file (image-lock, image-licenses), validated; None
        when it does not exist."""
        if not KINDS.get(kind, (None, None))[1]:
            raise NotFound(f"{kind!r} is not a kind of generated file")
        return self._load(kind, name) if self.exists(kind, name) else None

    def write_generated(self, kind: str, name: str, document: dict) -> str:
        """Write a generated file (image-lock, image-licenses) after its
        schema and the image's folder it belongs to existing; only the
        command that makes it calls this. Nothing is
        written when a check refuses it. Returns its place in the
        repository."""
        if not KINDS.get(kind, (None, None))[1]:
            raise NotFound(f"{kind!r} is not a kind of generated file: people write it")
        self._image_folder(name)
        validate(document, kind, self.relative(kind, name))
        self._write_file(self._path(kind, name), dump_json(document).encode("utf-8"))
        return self.relative(kind, name)

    def _write_file(self, path: Path, data: bytes):
        """Write data as path's bytes, through a temporary file renamed into
        place; InvalidOrder when path, through a symbolic link, leads
        outside the repository: then nothing is written."""
        target = Path(os.path.realpath(path))
        if not target.is_relative_to(Path(os.path.realpath(self.root))):
            raise InvalidOrder(f"{path.relative_to(self.root).as_posix()} leads to {target}, outside the repository "
                                f"(through a symbolic link)")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.writing")
        temporary.unlink(missing_ok=True)  # a link left there would be written through
        temporary.write_bytes(data)
        os.replace(temporary, target)

    # -- evaluation texts ----------------------------------------------------------
    def eval_texts(self, name: str) -> dict[str, bytes]:
        """{file name: bytes} of each .jsonl file of data/eval-texts/<name>/, a fixed set of texts the
        evaluation reads; NotFound for a name that is not one or a set that holds no such file."""
        if not NAME.fullmatch(name):
            raise NotFound(f"no set of evaluation texts {name!r}: a name is lowercase a-z, 0-9, '.', '_' and '-'")
        folder = self._data / "eval-texts" / name
        found = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
        if not found:
            raise NotFound(f"no set of evaluation texts {name!r}: data/eval-texts/{name}/ holds no .jsonl file")
        return {path.name: path.read_bytes() for path in found}

    # -- images ------------------------------------------------------------------
    def image_names(self) -> list[str]:
        folder = self._data / "images"
        return sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []

    def _image_folder(self, name: str) -> Path:
        """data/images/<name>/; NotFound unless the name is valid and the
        folder holds a Dockerfile."""
        if not NAME.fullmatch(name):
            raise NotFound(f"no image {name!r}: an image name is lowercase a-z, 0-9, '.', '_' and '-'")
        folder = self._data / "images" / name
        if not (folder / IMAGE_FILES["dockerfile"]).is_file():
            raise NotFound(f"no image {name!r}: data/images/{name}/Dockerfile does not exist")
        return folder

    def check_image(self, name: str):
        """NotFound unless data/images/<name>/ holds a Dockerfile."""
        self._image_folder(name)

    def image_tools(self, name: str) -> list[dict]:
        """The declarations of data/images/<name>/tools.json, the image's
        shared pool of tools ([] without the file), validated; NotFound as
        check_image, InvalidOrder for a pool the check refuses."""
        self._image_folder(name)
        if not self.exists("image-tools", name):
            return []
        tools = self._load("image-tools", name)["tools"]
        check_declared(self.relative("image-tools", name), [tool["name"] for tool in tools])
        return tools

    def image_files(self, name: str) -> dict[str, tuple[bool, bytes]]:
        """{path in the image's folder: (executable, content)} of every file
        there, the Dockerfile, its lock and licenses included, but none git
        ignores (a __pycache__ a Python run left): the image, and its tag,
        come from the files the repository can hold; NotFound as
        check_image."""
        folder = self._image_folder(name)
        found = [p for p in sorted(folder.rglob("*")) if p.is_file()]
        ignored = self._ignored([p.relative_to(self.root).as_posix() for p in found])
        return {p.relative_to(folder).as_posix(): (bool(p.stat().st_mode & 0o100), p.read_bytes())
                for p in found if p.relative_to(self.root).as_posix() not in ignored}

    def images_differ(self, revision: str) -> bool:
        """Whether the files under data/images/ as they are differ from the
        git revision, the new files git does not track yet included."""
        changed = self._git("diff", "--name-only", revision, "--", "data/images").stdout
        new = self._git("ls-files", "--others", "--exclude-standard", "--", "data/images").stdout
        return bool(changed.strip() or new.strip())

    def _git(self, *args) -> subprocess.CompletedProcess:
        git = shutil.which("git")
        if git is None:
            raise OrderError("git is not installed")
        return subprocess.run([git, "-C", str(self.root), *args], capture_output=True, check=True)

    def _ignored(self, paths) -> set[str]:
        """Those of the paths (relative to the root) that git ignores and does
        not track; none when the repository is not a git working tree, or git
        is not installed, so nothing tells what it ignores."""
        git = shutil.which("git")
        if not paths or git is None:
            return set()
        result = subprocess.run([git, "-C", str(self.root), "check-ignore", "-z", "--stdin"],
                                input="\0".join(paths).encode() + b"\0", capture_output=True, check=False)
        if result.returncode not in (0, 1):  # 1: none ignored; otherwise not a git working tree
            return set()
        return {path.decode() for path in result.stdout.split(b"\0") if path}

    # -- the rules -----------------------------------------------------------------
    def problems(self, kind: str, name: str) -> list[str]:
        """What the check finds in that one file: [] or its problem."""
        try:
            if kind == FAMILY:
                self._check_family(name)
            elif kind == "dockerfile":
                self._image_folder(name)
            elif kind == "image-tools":
                self.image_tools(name)
            else:
                self._load(kind, name)
        except OrderError as error:
            return [str(error)]
        return []

    def check(self) -> list[str]:
        """Every rule on every order and every image; one line per problem."""
        found = []
        for name in self.names(FAMILY):
            found += self.problems(FAMILY, name)
        for name in self.image_names():
            found += self.problems("dockerfile", name)
            for kind in ("image-lock", "image-licenses", "image-tools"):
                if self.exists(kind, name):
                    found += self.problems(kind, name)
        return found

    def _check_family(self, name: str):
        """InvalidOrder for the first rule a size of the family breaks."""
        document = self.family(name)
        for size in families.sizes(document):
            order = self._resolved(name, document, size)
            data = order["data"]
            where = f"{self.relative(FAMILY, name)}, size {size}"
            _shares(where, data, "data.")
            _empty_data(where, data, "data.")
            _finetune(where, data, "data.")
            _held_out(where, data, "data.")
            _start(where, order)
