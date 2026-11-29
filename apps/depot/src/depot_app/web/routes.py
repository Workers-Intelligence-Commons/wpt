"""The routes of `depot web`: the operations of the `depot`
subcommands, each a controller over depot that reads its request, calls
the depot and turns its result, or its failure, into an answer. The depot
applies every rule, so the pages and the subcommands cannot disagree. A
pull and a change of the depot's maintainer or takedown
contact have no route: they are commands only (docs/architecture.md, "Two
interfaces"). The routes over the jobs are queue.py's, those over
snapshots snapshots.py's, and those behind the Texts page's translation
translations.py's. The follow routes only read:
they answer a clone or a pull of another depot (depot.follow), a page
at a time.

An operation on many texts (a decision, a license change, a score, a
change of tags) takes a selection, never a list of
ids from the browser: the filter the page shows, the change number the page
read it at, and the ids the person unticked by hand. The depot matches the
filter when it writes and leaves out every text changed after that change
number, and the answer says how many it left out (depot.filters). Such
an operation runs as a job (depot_app.jobs), in a process of its own, unless it
writes at most INLINE texts (its filter names at most INLINE ids) and no job of the write lane is
queued or running (a job of the heavy lane, a snapshot, never holds it
back); either way its answer is the job's state,
which GET /api/jobs/{id} reads again while it runs. A change of tags over a
selection starts only once confirmed (confirmed: true) with the estimate
POST /api/texts/retag/estimate gave, while that estimate still holds
(depot_app.shared.unchanged; 409 with the new one otherwise). A recount of
the depot's counts is a command only."""

import itertools
import json
from functools import wraps

from depot import Declaration, Depot, NewText, counts as facets, crediting, errors, follow, rewriting
from depot.filters import STATUSES as TEXT_STATUSES
from depot.depot import (ALREADY, ALREADY_UNDER_REVIEW, BELONGS_TO_UPSTREAM, CHANGED_SINCE, COUNT_STEP, CREDITS, INDEXED,
                             NO_ALLOWED_LICENSE, ORDERS, SORTED, TEXT_WINDOW, WINDOW)
from depot.erasure import CONTEXT
from depot.filters import Filter, Score
from depot.kinds import PLAIN
from depot.schema import ADMITTED, REFUSED, UNDER_REVIEW
from dock.api import DockError

from .. import shared
from ..shared import CONFIRMATION, REQUIREMENTS, jsonable
from . import readers as limits
from ..jobs import Busy, Jobs
from .queue import queue_routes
from .readers import Readers
from .translations import ModelsUnreachable, translation_routes
from .server import Request, Route, Stream

# the HTTP status of each failure; a failure's status is that of the first of its classes listed here
STATUSES = {errors.NotFound: 404, errors.BadQuery: 400, Busy: 409, DockError: 503,
            ModelsUnreachable: 503, errors.DepotError: 422}
# the costs of a change of tags a confirmation covers, with their slack in their unit
RETAG_COSTS = {"changed": 10, "written": 50, "bytes": 1 << 20, "seconds": 5}

TEXT = {"type": "string", "minLength": 1}
NAMES = {"type": "array", "items": TEXT}
OBJECT, ROWS = {"type": "object"}, {"type": "array", "items": {"type": "object"}}
DECLARATION = {"type": "object", "required": ["name", "email", "accepted"],
               "description": f"who decides; accepted is the confirmation: {CONFIRMATION}",
               "properties": {"name": TEXT, "email": TEXT, "accepted": {"type": "boolean"}}}
ID = {"type": "object", "required": ["id"], "properties": {"id": TEXT}}
# ids named exactly: erasure requests decided together
IDS = {"type": "array", "items": TEXT, "minItems": 1, "uniqueItems": True}
INLINE = 100  # a write over at most this many texts runs in the request, not as a job, while no job runs
WAIT = 1.0  # seconds a request that starts a job waits for its end before it answers the job running
NAMED_TITLES = 3  # the texts a job's title names, of a write over named texts
# where a page of texts starts or ends: a row's values of the order, as a page gives them
PLACE = {"type": "array", "items": {"type": ["string", "integer", "number"]}, "minItems": 1}
NULLABLE_PLACE = {"oneOf": [PLACE, {"type": "null"}]}
# how many characters of text a page of passages holds at most, by default and at the most a request may ask
PASSAGE_CHARACTERS, MAX_PASSAGE_CHARACTERS = 200_000, 2_000_000


def refusals(handler):
    """The handler, answering each failure of STATUSES with its status and
    message; a route that takes its Request (Route.request) gets it too."""
    @wraps(handler)
    def answer(values, body, *request):
        try:
            return handler(values, body, *request)
        except tuple(STATUSES) as error:
            status = next(code for kind, code in STATUSES.items() if isinstance(error, kind))
            return status, {"problems": [f"{type(error).__name__}: {error}"]}
    return answer


def filter_of(found: dict, change: int | None = None, unticked=()) -> Filter:
    """The filter a body's filter object stands for, with the change number
    its page was read at and the ids unticked by hand, when given."""
    ids = found.get("ids")
    return Filter(ids=None if ids is None else tuple(ids), tags=tuple(found.get("tags", [])),
                  licenses=tuple(found.get("licenses", [])), statuses=tuple(found.get("statuses", [])),
                  kinds=tuple(found.get("kinds", [])), where=found.get("where"), unticked=tuple(unticked),
                  scores=tuple(Score(one["name"], one.get("low"), one.get("high")) for one in found.get("scores", [])),
                  change=change,
                  decision=found.get("decision"), search=found.get("search"), in_text=found.get("in_text", False),
                  whole_words=found.get("whole_words", False))


def score_words(score: dict) -> str:
    """A score of a body's filter in words: its name, and its bounds when it has any ("quality from 3 to 5")."""
    low, high = score.get("low"), score.get("high")
    if low is not None and high is not None:
        return f"{score['name']} {low:g}" if low == high else f"{score['name']} from {low:g} to {high:g}"
    if low is not None:
        return f"{score['name']} {low:g} or more"
    return f"{score['name']} {high:g} or less" if high is not None else score["name"]


def selected(selection: dict) -> Filter:
    """The filter a body's selection stands for (SELECTION)."""
    return filter_of(selection["filter"], selection.get("change"), selection.get("unticked", ()))


def small(selection: dict) -> bool:
    """Whether the selection's filter names at most INLINE texts, so its write may run in the request."""
    ids = selection["filter"].get("ids")
    return ids is not None and len(ids) <= INLINE


# The operations a job runs, by name of function, so that a job's process imports them: each takes the depot, its
# arguments and progress, and gives the JSON answer of its route. left: {reason: how many texts the operation left
# out for it} (CHANGED_SINCE, and for a decision with leave_blocked, the reasons of Depot.blocked, with leave_same,
# ALREADY's).

def decide_texts(depot: Depot, status: str, selection: Filter, declaration: Declaration, reason: str | None,
                 leave_blocked: bool, leave_same: bool, progress) -> dict:
    decision, texts, left = depot.decide(status, selection, declaration, reason, leave_blocked, progress, leave_same)
    return {"decision": decision, "texts": texts, "left": left}


def relicense_texts(depot: Depot, selection: Filter, licenses: list[str], declaration: Declaration,
                    progress) -> dict:
    left = {}
    found, skipped = depot.relicense(selection, licenses, declaration, progress, left)
    return {"decisions": [{"decision": decision, "texts": texts} for decision, texts in found],
            "skipped": skipped, "left": left}


def score_texts(depot: Depot, selection: Filter, name: str, value: float | None, declaration: Declaration,
                progress) -> dict:
    left = {}
    decision, changed, left_out = depot.score(selection, name, value, declaration, progress, left)
    return {"decision": decision, "changed": changed, "left_out": left_out, "left": left}


def retag_texts(depot: Depot, selection: Filter, add: list[str], remove: list[str], declaration: Declaration,
                progress) -> dict:
    left = {}
    decision, changed, left_out = depot.retag(selection, add, remove, declaration, progress, left)
    return {"decision": decision, "changed": changed, "left_out": left_out, "left": left}


def routes(depot: Depot, jobs: Jobs) -> list[Route]:
    """Every route over depot; a person's SQL runs in reader processes
    (depot_app.web.readers), and a write over many texts in a job of jobs,
    whose runner the caller starts."""
    readers = Readers(depot.address)

    def job(title: str, few: bool, operation, *args) -> tuple[int, dict]:
        """Run operation over the depot with args, titled by what it does (the
        Jobs page shows it), in the request when it
        writes few texts and no write job is open (a write waits for a
        running write job's write lock, which a job shows and a request does
        not; a snapshot holds it for one short transaction), as a job
        otherwise: the job's state once it ended (200) or after WAIT
        seconds (202, running), or its refusal with its status."""
        if few and not jobs.writing():
            state = jobs.record("write", title, depot, operation, *args)
        else:
            state = jobs.wait(jobs.add("write", title, operation, *args)["id"], WAIT)
        if state["state"] in ("refused", "failed", "cancelled"):
            return state["status"] or 409, {"problems": [state["problem"]], "job": state["id"]}
        return 202 if state["state"] in ("queued", "running") else 200, jsonable(state)

    def text_names(ids: list[str]) -> dict[str, str]:
        """Each text's name as the pages give it, by id: its title, else for
        an item its kind with an article ("a conversation"), else "an
        untitled text";
        its id when the depot holds no such text."""
        rows = {row["id"]: row for row in depot.rows(
            f"SELECT id, title, kind FROM texts WHERE id IN ({', '.join('?' * len(ids))})", tuple(ids))} if ids else {}

        def name(one: str) -> str:
            row = rows.get(one)
            if row is None:
                return one
            if row["title"]:
                return row["title"]
            if row["kind"] != PLAIN:
                return f"{'an' if row['kind'][0] in 'aeiou' else 'a'} {row['kind']}"
            return "an untitled text"
        return {one: name(one) for one in ids}

    def subject(selection: dict) -> str:
        """What a write over a selection acts on, for a job's title: the one
        text's name (named) when the selection names exactly one text, else
        the texts its filter takes in words ("texts under review, tagged
        prose"; "3 named texts (fizz.py, note.txt, a
        conversation), refused", the first NAMED_TITLES by their name;
        "every text")."""
        found = selection["filter"]
        ids = found.get("ids")
        if ids is not None and len(ids) == 1 and not selection.get("unticked"):
            return text_names(ids)[ids[0]]
        words = [part for part in (
            " or ".join(found.get("statuses", [])) or None,
            f"of the kind {' or '.join(found['kinds'])}" if found.get("kinds") else None,
            f"tagged {' and '.join(found['tags'])}" if found.get("tags") else None,
            f"under {' or '.join(found['licenses'])}" if found.get("licenses") else None,
            f"on the decision {found['decision']}" if found.get("decision") else None,
            f"scored {' and '.join(score_words(one) for one in found['scores'])}" if found.get("scores") else None,
            f"holding “{found['search'].strip()}”{' as whole words' if found.get('whole_words') else ''}"
            f"{' in their text' if found.get('in_text') else ''}"
            if (found.get("search") or "").strip() else None,
            "matching an SQL condition" if (found.get("where") or "").strip() else None,
            f"less {len(selection['unticked']):,} unticked" if selection.get("unticked") else None) if part]
        if ids is not None:
            first = ids[:NAMED_TITLES]
            called = text_names(first)
            shown = ", ".join(called[one] for one in first) + (", ..." if len(ids) > len(first) else "")
            return ", ".join([f"{len(ids):,} named texts ({shown})" if first else "0 named texts", *words])
        return f"texts {', '.join(words)}" if words else "every text"

    def declared(body) -> Declaration:
        found = body["declaration"]
        return Declaration(found["name"], found["email"], found["accepted"])

    @refusals
    def about(values, body):
        return 200, {"address": shared.public_url() or depot.name(), "change": depot.change(), "about": depot.about(),
                     "confirmation": CONFIRMATION, "requirements": REQUIREMENTS, "sorted": SORTED}

    @refusals
    def sql(values, body):
        return 200, readers.run("sql", body["query"])

    @refusals
    def kinds(values, body):
        return 200, [{**one, "schema": json.loads(one["schema"])} for one in
                     depot.rows("SELECT * FROM kinds ORDER BY id")]

    @refusals
    def licenses(values, body):
        return 200, depot.licenses()

    @refusals
    def license(values, body):
        return 200, depot.license(values["id"])

    @refusals
    def add_license(values, body):
        depot.add_license(body["id"], body["name"], body["text"])
        return 200, {}

    @refusals
    def add(values, body):
        kind = body.get("kind", PLAIN)
        one = NewText(text=body.get("text"), kind=kind,
                      content=None if "content" not in body else json.dumps(body["content"], ensure_ascii=False),
                      licenses=tuple(body["licenses"]), notice=body.get("notice"), title=body.get("title"),
                      authors=None if body.get("authors") is None else tuple(body["authors"]),
                      tags=tuple(body.get("tags", [])), address=body.get("address"))
        [added] = depot.add([one], declared(body))
        return 200, {"id": added}

    @refusals
    def show(values, body):
        return 200, jsonable(depot.show(values["id"], MAX_PASSAGE_CHARACTERS))

    @refusals
    def passage(values, body, request: Request):
        try:
            start = int(request.query.get("from", 0))
            characters = min(int(request.query.get("characters", PASSAGE_CHARACTERS)), MAX_PASSAGE_CHARACTERS)
            version = int(request.query["version"]) if "version" in request.query else None
        except ValueError:
            raise errors.Refused("from, characters and version are whole numbers") from None
        return 200, depot.passage(values["id"], start, characters, version)

    @refusals
    def credits(values, body):
        decision, reason = depot.edit_credits(values["id"], {name: body[name] for name in CREDITS if name in body},
                                              declared(body))
        return 200, {"decision": decision, "reason": reason}

    @refusals
    def credits_many(values, body):
        decision, reason, changed, left_out = depot.edit_credits_many(body["texts"], declared(body))
        return 200, {"decision": decision, "reason": reason, "changed": changed, "left_out": left_out}

    @refusals
    def scores(values, body):
        decision, reason, changed, left_out = depot.edit_scores(body["texts"], declared(body))
        return 200, {"decision": decision, "reason": reason, "changed": changed, "left_out": left_out}

    @refusals
    def score_selected(values, body):
        value = None if body.get("remove") else body["value"]
        verb = (f"remove the score {body['name']} from" if value is None
                else f"set the score {body['name']} to {value:g} on")
        return job(f"{verb} {subject(body['selection'])}", small(body["selection"]), score_texts,
                   selected(body["selection"]), body["name"], value, declared(body))

    def tag_words(body) -> str:
        return "; ".join(part for part in (
            f"add {', '.join(body.get('add') or [])}" if body.get("add") else None,
            f"remove {', '.join(body.get('remove') or [])}" if body.get("remove") else None) if part)

    @refusals
    def retag_estimate(values, body):
        return 200, depot.retag_estimate(selected(body["selection"]), body.get("add") or [], body.get("remove") or [])

    @refusals
    def retag(values, body):
        add, remove = body.get("add") or [], body.get("remove") or []
        if body.get("confirmed") is not True:
            raise errors.Refused("a change of tags starts only once confirmed (confirmed: true), after its estimate: "
                                 "nothing was written")
        now = depot.retag_estimate(selected(body["selection"]), add, remove)
        changed = shared.unchanged(body.get("estimate"), now, RETAG_COSTS)
        if changed:
            return 409, {"problems": [f"the estimate changed since it was shown ({'; '.join(changed)}): confirm "
                                      "the new one"], "estimate": now}
        return job(f"change the tags of {subject(body['selection'])} ({tag_words(body)})",
                   now["changed"] <= INLINE, retag_texts, selected(body["selection"]), add, remove, declared(body))

    @refusals
    def score_names(values, body):
        return 200, depot.score_names()

    def score_values(values, body):
        return 200, depot.score_values(values["name"])

    @refusals
    def content(values, body):
        changed = depot.change_content(values["id"], body.get("text"),
                                       json.dumps(body["content"], ensure_ascii=False) if "content" in body else None,
                                       declared(body), body.get("kind"))
        decision, version = changed if changed is not None else (None, None)
        return 200, {"decision": decision, "version": version}

    @refusals
    def content_many(values, body):
        done = depot.change_content_many(body["texts"], declared(body))
        return 200, {"decisions": [{"decision": decision, "reason": reason, "texts": texts}
                                   for decision, reason, texts in done.decisions],
                     "changed": done.changed, "unchanged": done.unchanged, "stale": done.stale,
                     "stale_ids": done.stale_ids}

    @refusals
    def search(values, body):
        return 200, readers.run("search", filter_of(body["filter"]), body.get("after"),
                                body.get("before"), body.get("limit", 50), body.get("order", "id"),
                                body.get("descending", False), body.get("at"))

    @refusals
    def passages(values, body):
        return 200, readers.run(
            "passages", filter_of(body["filter"]), body.get("after"), body.get("limit", 50),
            body.get("characters", PASSAGE_CHARACTERS), body.get("order", "id"), body.get("descending", False),
            body.get("each"))

    @refusals
    def count(values, body):
        found = filter_of(body["filter"], body.get("change"), body.get("unticked", ()))
        if "start" not in body and body.get("held", True):
            held = depot.held_count(found)
            if held is not None:
                return 200, held
        return 200, readers.run("count", found, body.get("start"),
                                body.get("size", COUNT_STEP), body["filter"].get("ids"))

    @refusals
    def held(values, body):
        found = filter_of(body["filter"], body.get("change"), body.get("unticked", ()))
        return 200, depot.held_count(found) or {"held": False}

    @refusals
    def blocked(values, body):
        return 200, readers.run("blocked", selected(body["selection"]), body.get("status", ADMITTED),
                                body.get("after"), body.get("limit", 50))

    @refusals
    def depot_counts(values, body):
        found = depot.counts()
        kinds = {}
        for one in depot.rows("SELECT name, texts FROM counts WHERE facet = ?", (facets.KIND,)):
            kind = one["name"].rsplit(" ", 1)[-1]  # `<status> <kind>`, a status holding a space
            kinds[kind] = kinds.get(kind, 0) + one["texts"]
        return 200, {"texts": found[facets.TEXTS].get("", 0), "statuses": {
            status: found[facets.STATUS].get(status, 0) for status in TEXT_STATUSES},
            "tags": found[facets.TAG], "licenses": found[facets.LICENSE],
            "kinds": {kind: n for kind, n in sorted(kinds.items()) if n}}

    @refusals
    def status_held(values, body):
        if values["status"] not in TEXT_STATUSES:
            raise errors.NotFound(f"no status {values['status']!r}: one of {', '.join(TEXT_STATUSES)}")
        return 200, facets.of_status(depot.db.reader(), values["status"])

    @refusals
    def tags(values, body):
        return 200, depot.tags()

    @refusals
    def decide(values, body):
        verb = {ADMITTED: "admit", REFUSED: "refuse", UNDER_REVIEW: "put back under review"}[body["status"]]
        return job(f"{verb} {subject(body['selection'])}", small(body["selection"]),
                   decide_texts, body["status"], selected(body["selection"]), declared(body), body.get("reason"),
                   body.get("leave_blocked", False), body.get("leave_same", False))

    @refusals
    def reason(values, body):
        depot.give_reason(values["id"], body["reason"], declared(body))
        return 200, depot.decision(values["id"])["decision"]

    @refusals
    def relicense(values, body):
        return job(f"change the licenses of {subject(body['selection'])}", small(body["selection"]), relicense_texts,
                   selected(body["selection"]), body["licenses"], declared(body))

    @refusals
    def latest(values, body):
        return 200, jsonable(depot.latest_decisions())

    @refusals
    def decision(values, body):
        return 200, jsonable(depot.decision(values["id"]))

    @refusals
    def change_times(values, body):
        found = depot.change_times(body["changes"])
        return 200, [{"change": number, "made_at": found.get(number)} for number in dict.fromkeys(body["changes"])
                     if number in found]

    @refusals
    def erasures(values, body):
        found = depot.erasures()
        theirs = set(depot.upstream_owned([one["id"] for one in found]
                                          + [needle["text"] for one in found for needle in one["needles"]]))
        return 200, jsonable([{**one, "upstream": one["id"] in theirs
                               or any(needle["text"] in theirs for needle in one["needles"])} for one in found])

    @refusals
    def erasure_shown(values, body):
        return 200, depot.erasure_shown(values["id"])

    @refusals
    def erase(values, body):
        needles = [(one["text"], one.get("start"), one.get("end"), one.get("field"), one.get("version"))
                   for one in body["needles"]]
        return 200, {"id": depot.ask_erasure(body["reason"], needles, declared(body))}

    @refusals
    def decide_erasures(values, body):
        return 200, {"carried_out": depot.decide_erasures(body["erasures"], body["status"], declared(body),
                                                          body.get("reason"))}

    def streamed(kind: str, chunks) -> Stream:
        """chunks as an answer sent as it is made, its first chunk made
        already, so a refusal is answered before anything is sent."""
        first = next(chunks)
        return Stream(kind, itertools.chain([first], chunks))

    @refusals
    def follow_head(values, body):
        return 200, follow.head(depot)

    @refusals
    def follow_rows(values, body):
        return 200, streamed("application/x-ndjson", follow.rows(
            depot, body["table"], body.get("ranges"), body.get("after"), body.get("texts")))

    @refusals
    def follow_parts(values, body):
        keys = body["keys"]
        if len(keys) > follow.PARTS_KEYS:
            raise errors.BadQuery(f"a request names at most {follow.PARTS_KEYS} parts, not {len(keys)}")
        return 200, streamed("application/octet-stream", follow.parts(depot, keys))

    status = {"enum": [ADMITTED, REFUSED]}
    text_status = {"enum": [ADMITTED, REFUSED, UNDER_REVIEW]}
    needle = {"type": "object", "required": ["text"],
              "properties": {"text": TEXT, "start": {"type": ["integer", "null"]}, "end": {"type": ["integer", "null"]},
                             "field": {"type": ["string", "null"], "description": "for an item: the JSON Pointer "
                                       "(RFC 6901) of the string of its content that start and end count in"},
                             "version": {"type": ["integer", "null"], "description": "the content version of the "
                                         "text start and end count in; absent or null: its current one"}},
              "description": "characters [start, end) of a text, or of the field of an item, in one content version; "
                             "start and end absent or null: the whole text or item"}
    nullable = {"type": ["string", "null"]}
    # the credits a line of a change of many texts' credits names, each optional, null clearing it
    credits_given = {"title": nullable, "authors": {"type": ["array", "null"], "items": TEXT},
                "tags": {**NAMES, "type": ["array", "null"]}, "address": nullable, "notice": nullable}
    text_filter = {"type": "object", "description": "a text matches when it matches every part given; no part: "
                   "every text",
                   "properties": {"ids": {"type": ["array", "null"], "items": TEXT,
                                          "description": "only these texts; null or absent: any text"},
                                  "tags": {**NAMES, "description": "the text has every one"},
                                  "licenses": {**NAMES, "description": "the text names one of them"},
                                  "statuses": {"type": "array", "items": {"enum": list(TEXT_STATUSES)},
                                               "description": "the text has one of them"},
                                  "kinds": {**NAMES, "description": "the content version its current revision "
                                            "reads is of one of these kinds (plain, conversation, task, ...)"},
                                  "decision": {**nullable, "description": "the id of a decision the text is on"},
                                  "scores": {"type": "array", "description": "the text has every one", "items": {
                                      "type": "object", "required": ["name"], "additionalProperties": False,
                                      "properties": {"name": TEXT,
                                                     "low": {"type": ["number", "null"],
                                                             "description": "its value is this or more"},
                                                     "high": {"type": ["number", "null"],
                                                              "description": "its value is this or less"}}}},
                                  "search": {**nullable, "description": "words, split at spaces, each in the text's "
                                             "title (with in_text, in its text too), in any case, or its exact id; "
                                             "% and _ are characters, not wildcards; without in_text, a word of 3 "
                                             "characters or more reads the texts from the title index"},
                                  "in_text": {"type": "boolean", "description": "the search reads each text itself "
                                              "too, a plain text's text or an item's JSON content"},
                                  "whole_words": {"type": "boolean", "description": "each word of the search "
                                                  "matches only where no letter, digit or underscore stands right "
                                                  "before or after it"},
                                  "where": {**nullable, "description": "an SQL condition over the texts table, in "
                                            "SQLite's SQL, which only reads the depot's file (400) and, with the "
                                            f"rest of the request's reads, stops after {limits.SECONDS} seconds or "
                                            f"past {limits.MEMORY} bytes of memory (422)"}}}
    selection = {"type": "object", "required": ["filter"], "description": "the texts an operation takes: those the "
                 "filter matches when it runs, less the ids unticked and every text changed after the change "
                 "number change (its revision, a decision on it, or a pull), which the answer counts "
                 f"in left under {CHANGED_SINCE!r}",
                 "properties": {"filter": text_filter, "change": {"type": "integer", "minimum": 0,
                                                                  "description": "the change number the page showing "
                                                                  "the filter was read at (a search's change)"},
                                "unticked": {**NAMES, "description": "ids the person left out by hand"}}}
    left = {"type": "object", "additionalProperties": {"type": "integer"},
            "description": "how many texts the operation left out, by reason"}
    job_answer = {"type": "object", "required": ["id", "kind", "state", "stages", "started", "ended", "answer",
                                                "problem", "status"],
                 "description": "a write's job: state queued or running (the answer 202), done (answer: the "
                 "operation's answer), refused, failed or cancelled (problem and status: the HTTP status of the "
                 "refusal; nothing was written); stages, each stage the operation started, with its time in seconds "
                 "since the epoch",
                 "properties": {"state": {"enum": ["queued", "running", "done", "refused", "failed", "cancelled"]},
                                "stages": {"type": "array", "items": {"type": "object", "required": ["stage", "at"]}}}}

    def written(answer: dict) -> dict:
        """The state of a job whose operation answers answer, the schema of a route that starts one."""
        return {**job_answer, "properties": {**job_answer["properties"], "answer": {
            "oneOf": [{"type": "null"}, {**answer, "properties": {**answer.get("properties", {}), "left": left}}]}}}
    return [
        *queue_routes(depot, jobs, refusals),
        *translation_routes(refusals),
        Route("GET", "/api/about", about, "the depot's public address (DEPOT_URL, else its name), "
              "which an order's data section names it by, its change number, its current about row, the "
              "words of the confirmation every decision needs, and sorted, how many texts a search matches at most "
              f"for an order other than {' or '.join(INDEXED)}",
              answer={"type": "object", "required": ["address", "change", "about", "confirmation", "requirements",
                                                     "sorted"]}),
        Route("POST", "/api/sql", sql, "the rows of one read query over the depot's tables (depot sql): texts, "
              "about and erasures are the current state (texts with their text, kind and content), <name>_revisions every revision row of "
              "each (its id, revision and the change number it was made at; a text's revision names the content version "
              "it reads), contents every content version of each text with the change number it was made at, "
              "content_lists each content version as the list of its parts, parts each part of each text, "
              "libraries_revisions, memberships, pins, library_moves and datasets_revisions what a depot of an older "
              "format held of its libraries and datasets, which nothing writes any more, and pulls, for a depot that follows "
              "another, each pull's change number with the upstream's change number it brought; licenses, notices, kinds, decisions and "
              "changes (each change's number, kind and time) as they are; a list is JSON text (a tag test: EXISTS "
              "(SELECT 1 FROM json_each(tags) WHERE value = 'book')), a time ISO 8601 text and a byte string "
              "hexadecimal text; the query is one statement of SQLite's SQL that only reads the depot's file (a "
              "write, an attached file, a pragma or an extension is refused with 400), and "
              f"stops after {limits.SECONDS} seconds or past {limits.MEMORY} bytes of memory (422); an answer "
              f"of more than {limits.ANSWER_ROWS} rows or {limits.ANSWER_BYTES} bytes of JSON is refused (422)",
              body={"type": "object", "required": ["query"], "properties": {"query": TEXT}},
              answer={"type": "object", "required": ["columns", "rows"]}),
        Route("GET", "/api/kinds", kinds, "the kinds of texts (plain and the kinds of items): each one's id, meaning and JSON Schema", answer=ROWS),
        Route("GET", "/api/licenses", licenses, "the licenses the depot holds, by id: each one's id and name, "
              "whether the allowed list accepts it (a combined row only if every part is), and how many texts name "
              "it", answer=ROWS),
        Route("GET", "/api/licenses/{id}", license, "one license: its id, name and official text, whether the "
              "allowed list accepts it, and how many texts name it",
              answer={"type": "object", "required": ["id", "name", "text", "allowed", "texts"]}),
        Route("POST", "/api/licenses", add_license, "a license with its official text, stored once (depot "
              "license add)",
              body={"type": "object", "required": ["id", "name", "text"],
                    "properties": {"id": TEXT, "name": TEXT, "text": TEXT}}, answer=OBJECT),
        Route("POST", "/api/texts", add, "add a text, under review, of its kind for good: a plain text (text, kind "
              "plain or none) or an item (kind and its content) (depot add)",
              body={"type": "object", "required": ["licenses", "declaration"],
                    "properties": {"text": {"type": "string"}, "kind": TEXT, "content": {},
                                   "licenses": {**NAMES, "minItems": 1}, "notice": nullable, "title": nullable,
                                   "authors": {"type": ["array", "null"], "items": TEXT}, "tags": NAMES,
                                   "address": nullable, "declaration": DECLARATION}}, answer=ID),
        Route("GET", "/api/texts/{id}", show, "one text or item as it is now, with its status, its notice's text, its "
              "decisions, how many revisions and content versions it has, and whether it belongs to the upstream this depot follows, which alone changes it (depot "
              f"show); a plain text longer than {MAX_PASSAGE_CHARACTERS:,} characters comes as its first "
              f"{MAX_PASSAGE_CHARACTERS:,} only, cut true, and GET /api/texts/{{id}}/passage reads the rest",
              answer={"type": "object", "required": ["text", "status", "notice", "decisions", "revisions",
                                                     "content_versions", "upstream", "cut"]}),
        Route("GET", "/api/texts/{id}/passage", passage, "a passage of a plain text, reading only the parts it "
              "reaches whatever the text's size: its id, the content version read, its length in characters, from "
              "and the passage's text (depot show --from --characters)",
              answer={"type": "object", "required": ["id", "version", "length", "from", "text"]}, request=True,
              query={"from": "the first character, from 0 (default 0)",
                     "characters": f"how many (default {PASSAGE_CHARACTERS:,}, at most {MAX_PASSAGE_CHARACTERS:,})",
                     "version": "the content version (default: the current one)"}),
        Route("POST", "/api/texts/{id}/credits", credits, "change the credits named in the body (title, authors, "
              "tags, address, notice; null clears one) of one text as a new revision, its id kept, tags alone as "
              "rows of taggings and no revision (depot credits): the depot records it as a decision under review "
              "whose reason names each credit's old and new value, and the decisions before it keep counting; a snapshot keeps the revision it holds and "
              "its tags as of it; refused when nothing changes: the decision's id and its reason",
              body={"type": "object", "required": ["declaration"],
                    "properties": {"title": nullable, "authors": {"type": ["array", "null"], "items": TEXT},
                                   "tags": NAMES, "address": nullable, "notice": nullable,
                                   "declaration": DECLARATION}},
              answer={"type": "object", "required": ["decision", "reason"]}),
        Route("POST", "/api/texts/credits", credits_many, "change the credits of many texts at once, each as a "
              "new revision, its id kept, tags alone as rows of taggings and no revision (depot credits-file): "
              "for each text named once, the credits to change (title, authors, tags, address, notice; null clears one, one left out stays), and under was the "
              "values its writer read of some credits, the text changing only while they still hold; the depot "
              "records it "
              "as one decision under review on every text it changes, whose reason names the credits changed, and "
              "the decisions before it keep counting; a snapshot keeps the revision it holds; a text whose "
              "credits stay as they are, or whose was no longer holds, is left out, and the change is refused when "
              "every text is, or when it names "
              f"more than {crediting.MOST:,} texts: the decision's id, its reason, how many texts changed and how "
              "many were left out",
              body={"type": "object", "required": ["texts", "declaration"],
                    "properties": {"texts": {"type": "array", "minItems": 1, "maxItems": crediting.MOST, "items": {
                        "type": "object", "required": ["id"], "additionalProperties": False,
                        "properties": {"id": TEXT, **credits_given,
                                       "was": {"type": "object", "additionalProperties": False,
                                               "properties": credits_given}}}},
                                   "declaration": DECLARATION}},
              answer={"type": "object", "required": ["decision", "reason", "changed", "left_out"],
                      "properties": {"decision": TEXT, "reason": TEXT, "changed": {"type": "integer"},
                                     "left_out": {"type": "integer"}}}),
        Route("POST", "/api/texts/scores", scores, "change the scores of many texts at once, each as a new "
              "revision, its id kept (depot scores): for each text named once, the scores to set (a name it has "
              "already is replaced; the value a finite number, the content version one of the text's, the one the "
              "score was made from) and the names of the scores to remove; the depot records it as one decision "
              "under review on every text it changes, whose reason names the scores set and removed, and the "
              "decisions before it keep counting; a snapshot keeps the revision it holds; a text whose "
              "scores stay as they are is left out, and the change is refused when every text is: the decision's "
              "id, its reason, how many texts changed and how many were left out",
              body={"type": "object", "required": ["texts", "declaration"],
                    "properties": {"texts": {"type": "array", "minItems": 1, "items": {
                        "type": "object", "required": ["id"], "additionalProperties": False,
                        "properties": {"id": TEXT, "scores": {"type": "array", "items": {
                            "type": "object", "required": ["name", "value", "content_version"],
                            "additionalProperties": False,
                            "properties": {"name": TEXT, "value": {"type": "number"},
                                           "content_version": {"type": "integer", "minimum": 1}}}},
                                       "remove": NAMES}}},
                                   "declaration": DECLARATION}},
              answer={"type": "object", "required": ["decision", "reason", "changed", "left_out"],
                      "properties": {"decision": TEXT, "reason": TEXT, "changed": {"type": "integer"},
                                     "left_out": {"type": "integer"}}}),
        Route("POST", "/api/texts/{id}/content", content, "change the content of one text, its plain text (text) "
              "or an item's content (content, which must match its kind), exactly one of them, the one that matches "
              "the text, as a new content version and a new revision, its id kept (depot content): the depot "
              "records it as a decision under review whose reason names the old and new content versions, the "
              "decisions before it no longer count; a snapshot keeps the content of the revision it holds: the "
              "decision's id and the new content version, both null "
              "when the content is the one it has and nothing is written; a text's kind is fixed when it is made, "
              "so kind, when given, must be the text's own (to change kind, add a new text)",
              body={"type": "object", "required": ["declaration"],
                    "oneOf": [{"required": ["text"]}, {"required": ["content"]}],
                    "properties": {"text": {"type": "string"}, "content": {}, "kind": TEXT,
                                   "declaration": DECLARATION}},
              answer={"type": "object", "required": ["decision", "version"]}),
        Route("POST", "/api/texts/content", content_many, "change the content of many plain texts at once, each "
              "as POST /api/texts/{id}/content changes one (depot content-file): for each text named once, its "
              "new plain text, and under was the content version its writer read, the text changing only while "
              "that is still its current one; the depot records one decision under review for each pair of old and "
              "new content versions, on the texts it moves, whose reason names them, the decisions before it no "
              "longer count; a snapshot keeps the content of the revision it holds; a text whose content is that already, or whose was no longer holds, is left "
              "out, and the change is refused when every text is, when it names an item or more than "
              f"{rewriting.MOST:,} texts, or when a new text holds a passage an erasure removed from it: each "
              "decision with its reason and how many texts it is on, how many texts changed, how many were left "
              "out unchanged, how many because their was no longer holds, and the first of those",
              body={"type": "object", "required": ["texts", "declaration"],
                    "properties": {"texts": {"type": "array", "minItems": 1, "maxItems": rewriting.MOST, "items": {
                        "type": "object", "required": ["id", "text"], "additionalProperties": False,
                        "properties": {"id": TEXT, "text": {"type": "string"},
                                       "was": {"type": "integer", "minimum": 1}}}},
                                   "declaration": DECLARATION}},
              answer={"type": "object", "required": ["decisions", "changed", "unchanged", "stale", "stale_ids"],
                      "properties": {"decisions": {"type": "array", "items": {
                          "type": "object", "required": ["decision", "reason", "texts"],
                          "properties": {"decision": TEXT, "reason": TEXT, "texts": {"type": "integer"}}}},
                          "changed": {"type": "integer"}, "unchanged": {"type": "integer"},
                          "stale": {"type": "integer"}, "stale_ids": {"type": "array", "items": TEXT}}}),
        Route("POST", "/api/texts/search", search, "the texts a filter matches, a page at a time, with no count "
              "(POST /api/texts/counts counts them): the SQL condition over the texts table the filter stands for, "
              "the page of at most limit rows in the order asked (then by id, in the numeric order of ids; "
              "descending turns the whole order around), each a text's credits, scores, status and length in characters, "
              "without its text; next, the place where the next page starts when rows may follow, and previous, the "
              "place of its first row when rows come before it, each null otherwise; a page starts after a place "
              "(after) or ends before one (before), so a far page is read as fast as the first, and a page before a "
              "place with fewer than limit rows before it is the first page; a page at a text's id (at) starts at "
              "that text's place in the order, with the text when the filter matches it (the first page for an id "
              "the depot does not hold); a page reads its candidates from the narrowest listing the filter names "
              "(one tag, license or status, in the order of ids from its index; the texts whose title "
              "the title index gives for the search's words of 3 characters or more, and those named by their id; "
              f"a decision, several licenses, or ids, sorted when at most {SORTED}; else every text), "
              "at most "
              f"{WINDOW} of them ({TEXT_WINDOW} with a search in the texts) in the order of ids, of statuses or of "
              "lengths (each status's texts by length from their index, merged), so "
              "a page whose filter few texts match can hold fewer than limit rows: partial is then true and next "
              "names the last candidate read, where the next page reads on; an order other than "
              f"{' or '.join(INDEXED)} sorts every candidate, so it is refused (422) when the listing holds more "
              f"than {SORTED} texts, and sortable says whether the listing allows every order; change, the "
              "depot's change number the page was read at, which a selection names",
              body={"type": "object", "required": ["filter"],
                    "not": {"anyOf": [{"required": ["after", "before"]}, {"required": ["after", "at"]},
                                      {"required": ["before", "at"]}]},
                    "properties": {"filter": text_filter, "after": PLACE, "before": PLACE, "at": TEXT,
                                   "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                                   "order": {"enum": list(ORDERS)}, "descending": {"type": "boolean"}}},
              answer={"type": "object", "required": ["rows", "next", "previous", "partial", "sortable", "change"],
                      "properties": {"next": NULLABLE_PLACE, "previous": NULLABLE_PLACE, "partial": {"type": "boolean"},
                                     "sortable": {"type": "boolean"}, "change": {"type": "integer"}}}),
        Route("POST", "/api/texts/passages", passages, "the texts a filter matches with their text, a page at a "
              "time in the order of POST /api/texts/search, the page bounded both by a count of texts (limit) and "
              "by characters: after the place after (from the first text without it), at most limit texts holding at "
              "most characters characters together, each its id, kind, title, length in characters and passage, its "
              "text or an item's content from its start, whole, or cut at characters for the page's first text when "
              "it is longer; a later text that does not fit whole starts the next page; next is the place after which "
              "the next page starts, null when the page ends the texts matched; the candidates are read as POST "
              "/api/texts/search reads them, so partial is true for a page cut at its reading bound",
              body={"type": "object", "required": ["filter"],
                    "properties": {"filter": text_filter, "after": PLACE,
                                   "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                                   "characters": {"type": "integer", "minimum": 1, "maximum": MAX_PASSAGE_CHARACTERS},
                                   "order": {"enum": list(ORDERS)}, "descending": {"type": "boolean"},
                                   "each": {"type": "integer", "minimum": 1, "description": "the most characters "
                                            "each text shows, its start"}}},
              answer={"type": "object", "required": ["rows", "next", "partial"], "properties": {
                  "rows": {"type": "array", "items": {"type": "object", "required": [
                      "id", "kind", "title", "length", "passage"]}},
                  "next": NULLABLE_PLACE, "partial": {"type": "boolean"}}}),
        Route("POST", "/api/texts/counts", count, "one step of counting the texts a filter matches, so a page "
              "counts them in the background, a step after another, each bounded whatever the depot's size: the "
              f"slice is the size rows (at most {COUNT_STEP}) after the place start (from the first without it) of "
              "the listing a page reads (POST /api/texts/search), in the order of ids, or, for a filter that names "
              "its texts, exactly those, in one step; texts, how many rows the slice holds; total, how many rows "
              "every step goes over, in the first step only "
              f"(no start), null after it, and null too for a search's texts past {COUNT_STEP} titles; the "
              "matches of the slice by status (the status the depot stores), how "
              "many an admission cannot cover by reason (as POST "
              "/api/texts/blocked), by tag and by license; next, the start of the next step, null after the last "
              "one; with change and unticked, the filter is counted as a selection (POST /api/decisions) takes it; "
              "held, false for such a step; a first step (no start) of a filter of every text, or of one status, "
              "tag or license, unless held is false in the body, is read at once from the depot's counts "
              "when they give how many texts it matches and their split by status, as POST /api/texts/held gives "
              "it: then held is true, texts and total are every text, next is null, and tags, licenses and "
              "blocked are null where the counts do not give them, which steps with held false then count",
              body={"type": "object", "required": ["filter"], "properties": {
                  "filter": text_filter, "start": TEXT, "size": {"type": "integer", "minimum": 1,
                                                                 "maximum": COUNT_STEP},
                  "change": selection["properties"]["change"], "unticked": selection["properties"]["unticked"],
                  "held": {"type": "boolean"}}},
              answer={"type": "object", "required": ["texts", "total", "statuses", "blocked", "tags",
                                                     "licenses", "next", "held"],
                      "properties": {"texts": {"type": "integer"}, "total": {"type": ["integer", "null"]},
                                     "next": {"type": ["string", "null"]}, "held": {"type": "boolean"},
                                     "tags": {"type": ["array", "null"]}, "licenses": {"type": ["array", "null"]},
                                     "blocked": {"type": ["object", "null"]}}}),
        Route("POST", "/api/texts/held", held, "the count of the texts a filter matches as the depot's counts "
              "give it at once, whatever the depot's size, never reading a text, in the shape of the first step of "
              "POST /api/texts/counts with held true; tags and licenses are given for a filter of statuses alone "
              "too, and each of tags, licenses and blocked is null where the counts do not give it; held false, and "
              "nothing else, when the counts cannot answer the filter (POST /api/texts/counts then counts it a step "
              "at a time)",
              body={"type": "object", "required": ["filter"], "properties": {
                  "filter": text_filter, "change": selection["properties"]["change"],
                  "unticked": selection["properties"]["unticked"]}},
              answer={"type": "object", "required": ["held"], "properties": {
                  "held": {"type": "boolean"}, "texts": {"type": "integer"}, "total": {"type": "integer"},
                  "statuses": {"type": "object"}, "tags": {"type": ["array", "null"]},
                  "licenses": {"type": ["array", "null"]}, "blocked": {"type": ["object", "null"]}}}),
        Route("POST", "/api/texts/blocked", blocked, "of the texts a selection takes, those a decision of that "
              "status (default admitted) cannot cover, the check a decision applies, a page at a time in the "
              "numeric order of ids: each its id and its reasons (it belongs to the upstream this depot follows, "
              "for any decision; none of its licenses is allowed, for an admission); next, the place the next page "
              "starts after (after), null after the last page; answered at once from the depot's counts when no "
              "upstream is followed and the decision is no admission or every license a text names is allowed; "
              "else read as POST /api/texts/search reads, from the narrowest of the selection's listing and the "
              "texts that name a license that is not allowed, partial true for a page cut at its reading bound",
              body={"type": "object", "required": ["selection"],
                    "properties": {"selection": selection, "status": text_status, "after": PLACE,
                                   "limit": {"type": "integer", "minimum": 1, "maximum": 500}}},
              answer={"type": "object", "required": ["rows", "next", "partial"], "properties": {"next": NULLABLE_PLACE,
                  "rows": {"type": "array", "items": {
                      "type": "object", "required": ["id", "reasons"],
                      "properties": {"id": TEXT, "reasons": {"type": "array", "items": {
                          "enum": [BELONGS_TO_UPSTREAM, NO_ALLOWED_LICENSE]}}}}}}}),
        Route("GET", "/api/tags", tags, "every tag a text has, with how many texts have it", answer=ROWS),
        Route("GET", "/api/counts", depot_counts, "how many texts the depot holds, and of them how many have each "
              "status, each tag, each license and each kind, read at once",
              answer={"type": "object", "required": ["texts", "statuses", "tags", "licenses", "kinds"]}),
        Route("GET", "/api/counts/{status}", status_held, "what the current texts of one status hold, from the "
              "depot's counts alone, read at once: kinds, tags, plain_tagsets (the plain texts of exactly that set "
              "of tags, joined by NUL) and licenses, each {name: [texts, characters, bytes]}",
              answer={"type": "object", "required": ["kinds", "tags", "plain_tagsets", "licenses"]}),
        Route("POST", "/api/decisions", decide, "one decision on the texts a selection takes, with an optional "
              "public reason, which never starts with 'licenses changed from ', 'content changed from version ' or "
              "'put back under review' (the depot's own records) (depot decide): admitting is refused when a "
              "text has no allowed license, and any decision when a text belongs to the upstream, unless "
              "leave_blocked leaves such texts out; the status under review puts the texts back under review, "
              "undoing their admission or refusal: the depot writes its reason, 'put back under review' (then ': ' "
              "and the reason given), the decisions before it no longer count, "
              f"and a text under review already is left out ({ALREADY_UNDER_REVIEW!r}); leave_same leaves out of an "
              f"admission or a refusal the texts admitted or refused already ({ALREADY[ADMITTED]!r}, "
              f"{ALREADY[REFUSED]!r}), so it records no decision that changes no status; a job whose answer is the "
              "decision's id, how many texts it is on and how many it left out, by reason",
              body={"type": "object", "required": ["status", "selection", "declaration"],
                    "properties": {"status": text_status, "selection": selection, "reason": TEXT,
                                   "leave_blocked": {"type": "boolean"}, "leave_same": {"type": "boolean"},
                                   "declaration": DECLARATION}},
              answer=written({"type": "object", "required": ["decision", "texts", "left"]})),
        Route("POST", "/api/decisions/{id}/reason", reason, "give an admission or a refusal its public reason, or "
              "another one in place of the one it has (depot reason): only the person who made it, the "
              "declaration's name and email its own, gives it; the decision keeps its status, texts, name, email "
              "and time; the decision's row as it is now",
              body={"type": "object", "required": ["reason", "declaration"],
                    "properties": {"reason": TEXT, "declaration": DECLARATION}},
              answer={"type": "object", "required": ["id", "status", "reason"]}),
        Route("POST", "/api/texts/licenses", relicense, "change the licenses of the texts a selection takes, as a new "
              "revision, their ids kept (depot relicense): for each distinct old list, a decision under review "
              "whose reason the depot writes, 'licenses changed from OLD to NEW', after which the decisions before it "
              "no longer count, so each text is under review again (a snapshot keeps the revision it holds); a "
              "text that names these licenses already is left out: a job whose "
              "answer is each decision's id and how many texts it is on, how many were skipped, and how many were "
              "left out, by reason",
              body={"type": "object", "required": ["selection", "licenses", "declaration"],
                    "properties": {"selection": selection, "licenses": {**NAMES, "minItems": 1},
                                   "declaration": DECLARATION}},
              answer=written({"type": "object", "required": ["decisions", "skipped", "left"]})),
        Route("POST", "/api/texts/score", score_selected, "set one score on the texts a selection takes, "
              "each made from its current content version, or remove it from them (remove true, no value), as a "
              "new revision, their ids kept (depot score): the depot records it as one decision under review on "
              "every text it changes, whose reason names the score set or removed, and the decisions before it keep "
              "counting, so the texts keep their status; a snapshot keeps the revision it holds; a text whose "
              "scores stay as they are is left out: a job whose answer is the decision's id "
              "(null when no text changes and nothing is written), how many texts changed, how many were left out "
              "unchanged, and how many were left out, by reason",
              body={"type": "object", "required": ["selection", "name", "declaration"],
                    "oneOf": [{"required": ["value"]}, {"required": ["remove"]}],
                    "properties": {"selection": selection, "name": TEXT, "value": {"type": "number"},
                                   "remove": {"const": True}, "declaration": DECLARATION}},
              answer=written({"type": "object", "required": ["decision", "changed", "left_out", "left"]})),
        Route("POST", "/api/texts/retag/estimate", retag_estimate, "what adding the tags add to, and removing the "
              "tags remove from, the texts a selection takes would write, read now and writing nothing: texts (the "
              "selection's), changed (those that would change), upstream (those the upstream owns, any of which "
              "refuses the change), rows (text_decisions, taggings, text_tags, decisions), tags_added and "
              "tags_removed (rows of text_tags), written (the rows together), bytes (what the depot's file would grow by), change_bytes (what a backup "
              "would send), seconds",
              body={"type": "object", "required": ["selection"], "anyOf": [{"required": ["add"]},
                                                                           {"required": ["remove"]}],
                    "properties": {"selection": selection, "add": NAMES, "remove": NAMES}},
              answer={"type": "object", "required": ["texts", "changed", "rows", "written", "bytes", "seconds"]}),
        Route("POST", "/api/texts/retag", retag, "add the tags add to, and remove the tags remove from, every text "
              "a selection takes, as rows of taggings and no new revision, its id kept: the depot records it as "
              "one decision under review on every text it changes, whose reason names the tags added and removed, "
              "and the decisions before it keep counting, so the texts keep their status; a text that has every tag "
              "added and none removed already is left out; only with confirmed: true and the estimate POST "
              f"/api/texts/retag/estimate gave (409 with the new estimate when it now writes more than "
              f"{shared.TOLERANCE:.0%} beyond it): a job of the write lane, run in the request when it changes at "
              f"most {INLINE} texts, whose answer is the decision's id (null when no text changes), how many texts "
              "changed, how many were left out unchanged, and how many were left out, by reason",
              body={"type": "object", "required": ["selection", "declaration", "confirmed", "estimate"],
                    "anyOf": [{"required": ["add"]}, {"required": ["remove"]}],
                    "properties": {"selection": selection, "add": NAMES, "remove": NAMES,
                                   "declaration": DECLARATION, "confirmed": {"type": "boolean"},
                                   "estimate": {"type": "object"}}},
              answer=written({"type": "object", "required": ["decision", "changed", "left_out", "left"]})),
        Route("GET", "/api/scores", score_names, "every name of a score a text has now, with how many texts have "
              "it, by name (depot score-names), read at once from the depot's counts", answer=ROWS),
        Route("GET", "/api/scores/{name}/values", score_values, "the values the score has across every current "
              "text (depot score-values), read at once from the depot's counts whatever its size, each to three "
              "significant digits: how many texts have it, its smallest and largest value, and its 24 most frequent "
              "values with how many texts have each, by value; what a review offers as its choices",
              answer={"type": "object", "required": ["name", "texts", "low", "high", "common"]}),
        Route("GET", "/api/decisions/latest", latest, "the ten latest decisions, the newest first, each with how "
              "many texts and erasure requests it decides",
              answer=ROWS),
        Route("GET", "/api/decisions/{id}", decision, "one decision: its row (status, declared name and email, "
              "time, reason), how many texts it is on and the erasure requests it decides",
              answer={"type": "object", "required": ["decision", "texts", "erasures"]}),
        Route("POST", "/api/changes/times", change_times, "the UTC time each of the depot's changes named was made "
              "at, null for a change made before format 4, in the order named; a change the depot does not hold is "
              "left out",
              body={"type": "object", "required": ["changes"],
                    "properties": {"changes": {"type": "array", "items": {"type": "integer", "minimum": 0},
                                               "maxItems": 1000}}},
              answer={"type": "array", "items": {"type": "object", "required": ["change", "made_at"]}}),
        Route("GET", "/api/erasures", erasures, "every erasure request, with its status and whether it belongs to "
              "the upstream this depot follows or names a text of it, which the upstream alone decides "
              "(depot erasures)",
              answer=ROWS),
        Route("GET", "/api/erasures/{id}", erasure_shown, "what one erasure request asks to erase, never a whole "
              f"text: for each needle, its place, its text's title and kind, and at most {CONTEXT} characters on "
              "each side of its passage (before, from the position from, and after) with the passage itself (one "
              f"longer than {2 * CONTEXT} characters as its two ends, passage and passage_end, and how many "
              "characters between them are omitted), or once "
              "the request is carried out, its length (erased) at the place it left; for a whole text, its head; its "
              "state: passage, erased, gone (the text is no longer in the depot) or misplaced (another erasure cut "
              "the text since, so the place no longer fits)",
              answer={"type": "object", "required": ["id", "reason", "status", "carried_out", "needles"],
                      "properties": {"needles": {"type": "array", "items": {
                          "type": "object", "required": ["text", "state", "before", "passage", "omitted", "passage_end",
                                                         "after", "from", "length", "erased"],
                          "properties": {"state": {"enum": ["passage", "erased", "gone", "misplaced"]}}}}}}),
        Route("POST", "/api/erasures", erase, "ask to erase passages of texts, or whole texts or items, under review "
              "(depot erase)",
              body={"type": "object", "required": ["reason", "needles", "declaration"],
                    "properties": {"reason": TEXT, "needles": {"type": "array", "minItems": 1, "items": needle},
                                   "declaration": DECLARATION}}, answer=ID),
        Route("POST", "/api/erasures/decisions", decide_erasures, "the same decision, admitted or refused, on each "
              "erasure request named, with an optional public reason, every request checked before any is decided; "
              "each one admitted is carried out at once (depot decide --erasure); nothing is marked on the dock, "
              "where the freight's next check marks stale the corpora holding a text it cut or removed: whether "
              "each was carried out, by id",
              body={"type": "object", "required": ["erasures", "status", "declaration"],
                    "properties": {"erasures": IDS, "status": status, "reason": TEXT, "declaration": DECLARATION}},
              answer={"type": "object", "required": ["carried_out"]}),
        Route("POST", "/api/follow/head", follow_head, "for a clone or a pull of this depot (depot clone, "
              "pull): its name, its format, its change number and what it holds of each depot's numbering then",
              body=OBJECT, answer={"type": "object", "required": ["name", "format", "change", "bounds"]}),
        Route("POST", "/api/follow/rows", follow_rows, "for a clone or a pull: one page of the rows of a table "
              f"that travels ({', '.join(follow.TABLES)}), in the order of its key, from the key after which the "
              f"last page ended, at most {follow.PAGE_ROWS} rows or about {follow.PAGE_BYTES} bytes: JSON lines, "
              "each row an object, then {\"next\": the key the next page starts after, or null}; ranges: {depot "
              "name: [after, up to]}, the change numbers chosen of each depot's rows; texts, for content_lists, "
              "the ids of the texts whose every version is wanted",
              body={"type": "object", "required": ["table"],
                    "properties": {"table": {"enum": list(follow.TABLES)},
                                   "ranges": {"type": ["object", "null"], "additionalProperties": {
                                       "type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
                                   "after": {"type": ["array", "null"]}, "texts": {"type": "array", "items": TEXT}}}),
        Route("POST", "/api/follow/parts", follow_parts, "for a clone or a pull: the parts named ([text id, hash in "
              f"hexadecimal], at most {follow.PARTS_KEYS}), each a JSON line {{id, hash, change, size}} then its "
              "stored value (size bytes, compressed), or {id, hash, missing: true} for one an erasure cut",
              body={"type": "object", "required": ["keys"],
                    "properties": {"keys": {"type": "array", "items": {
                        "type": "array", "items": TEXT, "minItems": 2, "maxItems": 2}}}}),
    ]
