"""Bringing a depot of an older format up to the code's format
(schema.FORMAT), the only way a depot's format changes (`depot
upgrade`).

Only a depot of format OLDEST (13) or newer is brought up: the code that
upgraded older ones stays in the repository's history, and a depot below
OLDEST is refused (OtherFormat, depot.other_format) whether it is opened,
checked or upgraded. A newer format than the code's is refused too, since
no code brings a depot down.

An SQLite file is brought up in place by the step from its format to the
next (FILE_STEPS) until it reaches the code's format. It first refuses
while any other connection has the file open (_alone): the code of an
older format checks the format only when it opens a depot, so a web app or
a job left running would go on writing into a half-upgraded file. A step
changes the layout and adds a revision of the about row at its new format
under a change of its own, kind 'upgrade'. A step that fits one transaction
leaves the file as it was when it is cut short, and runs again whole. A step
that takes long runs in several transactions: its first one makes the table
UNDER_WAY, which marks the depot as half upgraded, with the new layout and
the about revision; the last one drops it. A half-upgraded depot is at no
format the code reads: every way in but the upgrade refuses it
(errors.HalfUpgraded), and the upgrade run again goes on from the step it
stopped in. Before a step that changes the layout, the file is marked to
send a full copy at its next backup, under a new timeline (depot.database),
since the change files record no change of layout; a step that changes none
(RECORDED) is written as a change of the depot, recorded in a change file
like any other, and the next backup goes on from the last full copy.
The step to format 14 builds the index texts_length (LENGTH_14: the
current texts by status, then by the length of the content version each
reads, then by id) in one statement, which reads every current text's row
once, sorts in SQLite's temporary folder and rewrites no table, and makes
the rows of counts of each score's values (SCORE_VALUES_14, the facet
`score value` of depot.counts) in one statement that reads every
revision's row once, between a first transaction that marks the depot half
upgraded and a last one that drops the mark; it says what it does before
it starts and how long it took.
The step to format 15 gives the kind conversation the schema that takes
what an agent harness records (docs/chat-format.md, "Recorded from a
harness"), which the step holds itself (CONVERSATION_15), as a new depot
of format 15 starts with it. It writes that one row of kinds and the
about revision in one transaction, so a stop leaves the depot at format
14 and the step runs again whole; it needs no half-upgraded mark, and no
conversation is read or rewritten, since every conversation of format 14
matches the new schema. It changes no layout: it is a change of the depot,
kind 'upgrade', recorded in a change file, so the next backup sends that
change file and no full copy, and a restore of the depot's timeline to a
moment after it gives the depot at format 15 (depot.backup).
The step to format 16 makes the table text_scores and fills it from the
scores of every current text (FILL_SCORES_16), in one statement that reads
every revision's row once and sorts the scores in SQLite's temporary
folder, then builds the index text_scores_value over that table and the
partial index texts_kind over the current texts' rows, each in one
statement, between a first transaction that marks the depot half upgraded
and a last one that drops the mark; run again after a stop, it fills the
table again. It changes the layout, so the next backup sends a full copy.

The check (check) opens the file read-only and writes nothing: it says
the steps left, the cost of them together (seconds from the rates RATE_14,
RATE_14_SCORES and RATE_16_*, measured on a file bigger
than the memory; the free disk the temporary folder needs, the WAL at its
largest, the disk added, the full copy the next backup sends) and what to
do before (RUNBOOK). `depot upgrade --yes` runs it again and upgrades only
when it passes.

An SQLite file is put in WAL mode before its first step (_in_place), as
Database.create makes every depot file: a step's long statement would
keep waiting in a file in another journal mode.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import apsw

from .database import JOURNAL_LIMIT, Database, now
from .errors import OtherFormat, Refused
from .lines import say
from .schema import FORMAT, OLDEST

UNDER_WAY = "upgrade_under_way"  # the table that marks a depot whose upgrade has not ended, and how far it went
ALONE_WAIT_MS = 1000  # how long the upgrade waits for every other connection to the depot file to close before it refuses
# the index of the current texts in the numeric order of their ids (ids.order_sql)
ORDER = ("((CASE WHEN (rtrim(id, '0123456789') <> id "
               "AND rtrim(id, '0123456789') GLOB '*-') THEN substr(id, 1, length(rtrim(id, '0123456789')) - 1) ELSE "
               "id END) || char(1) || CASE WHEN (CASE WHEN (rtrim(id, '0123456789') <> id AND rtrim(id, '0123456789') "
               "GLOB '*-') THEN CAST(substr(id, length(rtrim(id, '0123456789')) + 1) AS INTEGER) END) IS NULL THEN "
               "'1' ELSE '0' || printf('%020d', (CASE WHEN (rtrim(id, '0123456789') <> id AND rtrim(id, "
               "'0123456789') GLOB '*-') THEN CAST(substr(id, length(rtrim(id, '0123456789')) + 1) AS INTEGER) "
               "END)) END || char(1) || id)")


def upgrade(address: str, log=say) -> tuple["Depot", int]:
    """(the depot at address brought up to this code's format, the format it
    had). A depot of the code's format is left as it is. log: where a step
    says what it does. OtherFormat for a format newer than the code's, which
    no code brings down, or older than OLDEST, which no code brings up."""
    from .depot import Depot, format_of, location, other_format
    path = location(address)
    start = format_of(address)
    if start > FORMAT or start < OLDEST:
        raise OtherFormat(other_format(str(path), start))
    db = Database(path)
    try:
        start = _format(db)  # a depot whose upgrade has not ended: the format it started from
    finally:
        db.close()
    if start < OLDEST:
        raise OtherFormat(other_format(str(path), start))
    if start < FORMAT:
        _alone(path)
    _in_place(path, log)
    return Depot.open(str(path)), start


def _alone(path: Path):
    """Refused while any other connection, of this process or another, has
    the depot file at path open: one connection asks for an exclusive lock
    in SQLite's exclusive locking mode, which every open connection of a
    file in WAL mode keeps from being granted once it has read the file,
    then lets it go. A depot file is in WAL mode (Database.create); in a
    file in another journal mode an idle connection holds no lock, so the
    check does not see it, and the runbook's word to stop every process is
    the only guard. A process that opens the file later finds a format it
    refuses, since the first transaction of a step writes the new format."""
    con = apsw.Connection(str(path))
    try:
        con.set_busy_timeout(ALONE_WAIT_MS)
        con.execute("PRAGMA locking_mode = EXCLUSIVE").fetchall()
        try:
            con.execute("BEGIN EXCLUSIVE")
        except (apsw.BusyError, apsw.LockedError):
            raise Refused(f"{path}: another process has the depot open (`depot serve`, a job, a backup or another "
                          "`depot` command): stop it, then upgrade; nothing was written") from None
        con.execute("ROLLBACK")
    finally:
        con.close()


def _in_place(path: Path, log):
    """The SQLite file at path brought up to the code's format, a step at a time, as the module says. The file is
    put in WAL mode first, as Database.create makes every depot file (a copy made by another tool may not be)."""
    wal = apsw.Connection(str(path))
    try:
        wal.execute("PRAGMA journal_mode = WAL").fetchall()
    finally:
        wal.close()
    db = Database(path)
    try:
        while (reached := _format(db)) < FORMAT:
            db.settle()
            if reached not in RECORDED:
                db.mark_full_copy()
            FILE_STEPS[reached](db, log)
    finally:
        db.close()


def _format(db: Database) -> int:
    """The depot's format, or for a depot under an upgrade that has not
    ended, the format that upgrade starts from."""
    from .depot import half_upgraded
    con = db.reader()
    found = con.execute("SELECT format FROM about_revisions ORDER BY revision DESC LIMIT 1").fetchall()[0][0]
    return found - 1 if half_upgraded(con) else found


def _new_format(con, reached: int):
    """The upgrade's own change: a new revision of the about row at the format reached."""
    number = con.execute("SELECT coalesce(max(id), 0) + 1 FROM changes").fetchall()[0][0]
    con.execute("INSERT INTO changes (id, kind, made_at) VALUES (?, 'upgrade', ?)", (number, now()))
    _about_at(con, number, reached)


def _about_at(con, number: int, reached: int):
    """A new revision of the about row at the format reached, under the change number."""
    con.execute("INSERT INTO about_revisions (revision, change, name, maintainer, takedown_contact, upstream, format) "
                "SELECT revision + 1, ?, name, maintainer, takedown_contact, upstream, ? FROM about_revisions "
                "ORDER BY revision DESC LIMIT 1", (number, reached))


# format 14: the index of the current texts by status, then the length of the content version each reads, then id
LENGTH_14 = (f"CREATE INDEX IF NOT EXISTS texts_length ON texts_revisions (status, content_length, {ORDER}) "
             "WHERE latest")


# format 14: the rows of counts of the values each score takes on the current texts, each value to three significant
# digits, named by the JSON array of the score's name and that value
SCORE_VALUES_14 = (
    "INSERT INTO counts (facet, name, texts) SELECT 'score value', json_array(s.value ->> 'name', "
    "printf('%.3g', CAST(s.value ->> 'value' AS REAL))), count(*) FROM texts_revisions t, json_each(t.scores) s "
    "WHERE t.latest GROUP BY 2")


def _to_14(db: Database, log):
    """Format 13 to 14, as the module says: the rows of counts of the
    scores' values, then the index texts_length, built while the depot is
    marked half upgraded."""
    from .depot import half_upgraded
    if not half_upgraded(db.reader()):
        with db.bulk() as con:
            con.execute(f"CREATE TABLE {UNDER_WAY} (stage TEXT NOT NULL PRIMARY KEY, after INTEGER NOT NULL)")
            _new_format(con, 14)
    texts = db.reader().execute("SELECT coalesce(sum(texts), 0) FROM counts WHERE facet = 'status'").fetchall()[0][0]
    revisions = db.reader().execute("SELECT coalesce(max(rowid), 0) FROM texts_revisions").fetchall()[0][0]
    log(f"{db.path}: counting the values of the scores of its {texts:,} current texts, in one statement that reads "
        f"each of its {revisions:,} revisions once and writes a few rows of counts; run again after a stop, it counts "
        "them again")
    began = time.monotonic()
    with db.bulk() as con:
        con.execute("DELETE FROM counts WHERE facet = 'score value'")
        con.execute(SCORE_VALUES_14)
    log(f"{db.path}: the values of the scores are counted, in {time.monotonic() - began:.0f} seconds")
    log(f"{db.path}: building the index texts_length of its {texts:,} current texts by status and length, in one "
        "statement that reads each of their rows once, sorts them in SQLite's temporary folder (SQLITE_TMPDIR, else "
        "/var/tmp, /usr/tmp or /tmp) and writes no row of a table; run again after a stop, it builds it again")
    began = time.monotonic()
    with db.bulk() as con:
        con.execute(LENGTH_14)
        con.execute(f"DROP TABLE {UNDER_WAY}")
    log(f"{db.path}: the index texts_length is built, in {time.monotonic() - began:.0f} seconds; the depot is at "
        "format 14")


# format 15: the schema of the kind conversation, which takes what an agent harness records (docs/chat-format.md,
# "Recorded from a harness")
CONVERSATION_15 = (
    "{\n"
    "  \"$schema\": \"https://json-schema.org/draft/2020-12/schema\",\n"
    "  \"$id\": \"https://github.com/Workers-Intelligence-Commons/wpt/schemas/conversation.schema.json\",\n"
    "  \"title\": \"WPT conversation (one line of a file in the chat format; docs/chat-format.md)\",\n"
    "  \"type\": \"object\",\n"
    "  \"additionalProperties\": false,\n"
    "  \"required\": [\"messages\"],\n"
    "  \"properties\": {\n"
    "    \"metadata\": {\"type\": \"object\", \"description\": \"what identifies the conversation where it was"
    " recorded, such as a training attempt's step, task and round; never read as tokens\"},\n"
    "    \"harness\": {\n"
    "      \"type\": \"object\",\n"
    "      \"additionalProperties\": false,\n"
    "      \"required\": [\"name\"],\n"
    "      \"description\": \"the agent harness whose forms the conversation follows; never read as tokens\",\n"
    "      \"properties\": {\n"
    "        \"name\": {\"type\": \"string\", \"minLength\": 1},\n"
    "        \"version\": {\"type\": \"string\", \"minLength\": 1}\n"
    "      }\n"
    "    },\n"
    "    \"tools\": {\"$ref\": \"#/$defs/tools\", \"description\": \"the tools defined from the start of the"
    " conversation\"},\n"
    "    \"messages\": {\n"
    "      \"type\": \"array\",\n"
    "      \"minItems\": 1,\n"
    "      \"items\": {\n"
    "        \"type\": \"object\",\n"
    "        \"additionalProperties\": false,\n"
    "        \"required\": [\"role\", \"content\"],\n"
    "        \"properties\": {\n"
    "          \"role\": {\"enum\": [\"system\", \"user\", \"assistant\", \"tool\"]},\n"
    "          \"content\": {\"type\": \"array\", \"items\": {\"$ref\": \"#/$defs/block\"}},\n"
    "          \"end\": {\"enum\": [\"stop\", \"tool_calls\", \"limit\"], \"description\": \"how an assistant's turn"
    " ended: the model closed it with no call, the model closed it holding calls, or a limit cut it;"
    " never read as tokens\"},\n"
    "          \"metadata\": {\n"
    "            \"type\": \"object\",\n"
    "            \"description\": \"what is known about the message where it was recorded; never read as"
    " tokens\",\n"
    "            \"properties\": {\"draft\": {\"$ref\": \"#/$defs/draft\"}}\n"
    "          }\n"
    "        },\n"
    "        \"allOf\": [\n"
    "          {\"if\": {\"properties\": {\"role\": {\"const\": \"system\"}}},\n"
    "           \"then\": {\"properties\": {\"content\": {\"items\": {\"properties\": {\"type\": {\n"
    "             \"enum\": [\"text\", \"json\", \"file\", \"tools\"], \"description\": \"the blocks a system message"
    " holds\"}}}}}}},\n"
    "          {\"if\": {\"properties\": {\"role\": {\"const\": \"user\"}}},\n"
    "           \"then\": {\"properties\": {\"content\": {\"items\": {\"properties\": {\"type\": {\n"
    "             \"enum\": [\"text\", \"json\", \"file\", \"excerpt\"], \"description\": \"the blocks a user message"
    " holds\"}}}}}}},\n"
    "          {\"if\": {\"properties\": {\"role\": {\"const\": \"assistant\"}}},\n"
    "           \"then\": {\"properties\": {\"content\": {\"items\": {\"properties\": {\n"
    "             \"type\": {\"enum\": [\"text\", \"thinking\", \"tool_call\", \"json\", \"file\"], \"description\":"
    " \"the blocks an assistant message holds\"},\n"
    "             \"by\": {\"not\": {}, \"description\": \"an assistant's text is the model's own: the harness"
    " adds no text to it\"}}}}}}},\n"
    "          {\"if\": {\"properties\": {\"role\": {\"const\": \"tool\"}}},\n"
    "           \"then\": {\"properties\": {\"content\": {\"items\": {\"properties\": {\"type\": {\n"
    "             \"enum\": [\"tool_result\"], \"description\": \"the blocks a tool message holds\"}}}}}}},\n"
    "          {\"if\": {\"properties\": {\"role\": {\"const\": \"assistant\"}}},\n"
    "           \"else\": {\"properties\": {\"content\": {\"minItems\": 1},\n"
    "                                   \"metadata\": {\"not\": {\"required\": [\"draft\"]}},\n"
    "                                   \"end\": {\"not\": {}, \"description\": \"only an assistant's turn has"
    " an end\"}}}}\n"
    "        ]\n"
    "      }\n"
    "    }\n"
    "  },\n"
    "  \"$defs\": {\n"
    "    \"tools\": {\n"
    "      \"type\": \"array\",\n"
    "      \"items\": {\n"
    "        \"type\": \"object\",\n"
    "        \"additionalProperties\": false,\n"
    "        \"required\": [\"name\"],\n"
    "        \"description\": \"a tool: its name, and its description and the JSON Schema of its parameters"
    " when they are known\",\n"
    "        \"properties\": {\n"
    "          \"name\": {\"type\": \"string\", \"minLength\": 1},\n"
    "          \"description\": {\"type\": \"string\"},\n"
    "          \"parameters\": {\"type\": \"object\", \"description\": \"the JSON Schema of the call's"
    " arguments\"}\n"
    "        }\n"
    "      }\n"
    "    },\n"
    "    \"draft\": {\n"
    "      \"type\": \"object\",\n"
    "      \"additionalProperties\": false,\n"
    "      \"required\": [\"model\", \"weights\", \"sha256\", \"edited\"],\n"
    "      \"description\": \"an assistant message that started as a reply drafted by a WPT model, which a"
    " person then confirmed, edited or not (docs/chat-format.md, \\\"Model drafts\\\")\",\n"
    "      \"properties\": {\n"
    "        \"model\": {\"type\": \"string\", \"minLength\": 1, \"description\": \"the name of the model folder"
    " that drafted it\"},\n"
    "        \"weights\": {\"type\": \"object\", \"minProperties\": 1, \"description\": \"the sha256 of each of"
    " that folder's weight files, by file name\",\n"
    "                    \"additionalProperties\": {\"type\": \"string\", \"pattern\": \"^[0-9a-f]{64}$\"}},\n"
    "        \"sha256\": {\"type\": \"string\", \"pattern\": \"^[0-9a-f]{64}$\", \"description\": \"the sha256 of the"
    " drafted content as the model wrote it, of its JSON text written as docs/chat-format.md, Model"
    " drafts, says\"},\n"
    "        \"edited\": {\"type\": \"boolean\", \"description\": \"true when the person changed the draft before"
    " confirming it: the content no longer gives sha256\"}\n"
    "      }\n"
    "    },\n"
    "    \"block\": {\n"
    "      \"type\": \"object\",\n"
    "      \"required\": [\"type\"],\n"
    "      \"properties\": {\"type\": {\"enum\": [\"text\", \"thinking\", \"tool_call\", \"tool_result\", \"json\","
    " \"file\", \"excerpt\", \"tools\"]}},\n"
    "      \"allOf\": [\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"text\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"text\"],\n"
    "                  \"properties\": {\"type\": true, \"text\": {\"type\": \"string\"},\n"
    "                                 \"by\": {\"const\": \"harness\", \"description\": \"who wrote the text when"
    " it is not the message's author: the harness that added it\"}}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"thinking\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"text\"],\n"
    "                  \"properties\": {\"type\": true, \"text\": {\"type\": \"string\"}}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"tool_call\"}}},\n"
    "         \"then\": {\"if\": {\"required\": [\"raw\"]},\n"
    "                  \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"id\", \"raw\"],\n"
    "                           \"description\": \"a call whose arguments could not be parsed: it has no"
    " arguments, and raw holds, with name, the text of its arguments as the model wrote them, without"
    " name, the whole call as the model wrote it\",\n"
    "                           \"properties\": {\"type\": true, \"id\": {\"type\": \"string\", \"minLength\":"
    " 1},\n"
    "                                          \"name\": {\"type\": \"string\", \"minLength\": 1}, \"raw\":"
    " {\"type\": \"string\"}}},\n"
    "                  \"else\": {\"additionalProperties\": false, \"required\": [\"type\", \"id\", \"name\","
    " \"arguments\"],\n"
    "                           \"description\": \"a call with its arguments, or with raw, as the model"
    " wrote them, when they could not be parsed\",\n"
    "                           \"properties\": {\"type\": true, \"id\": {\"type\": \"string\", \"minLength\":"
    " 1},\n"
    "                                          \"name\": {\"type\": \"string\", \"minLength\": 1}, \"arguments\":"
    " {\"type\": \"object\"}}}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"tool_result\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"call\", \"content\"],\n"
    "                  \"properties\": {\"type\": true, \"call\": {\"type\": \"string\", \"minLength\": 1}, \"error\":"
    " {\"type\": \"boolean\"},\n"
    "                                 \"value\": {\"description\": \"what the tool returned, in structured"
    " form, when it is known; never read as tokens\"},\n"
    "                                 \"conversation\": {\"type\": \"string\", \"minLength\": 1, \"description\":"
    " \"the id of the depot conversation of the sub-agent that produced the result\"},\n"
    "                                 \"content\": {\"type\": \"array\", \"items\": {\"$ref\": \"#/$defs/block\",\n"
    "                                             \"properties\": {\"type\": {\"enum\": [\"text\", \"json\","
    " \"file\", \"excerpt\", \"tools\"],\n"
    "                                                                     \"description\": \"the blocks a"
    " tool result holds\"}}}}}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"json\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"value\"],\n"
    "                  \"properties\": {\"type\": true, \"value\": true}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"file\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"sha256\", \"media_type\"],\n"
    "                  \"properties\": {\"type\": true, \"sha256\": {\"type\": \"string\", \"pattern\":"
    " \"^[0-9a-f]{64}$\"},\n"
    "                                 \"media_type\": {\"type\": \"string\", \"pattern\":"
    " \"^[a-z]+/[A-Za-z0-9.+-]+$\"}}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"excerpt\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"source\", \"selector\"],\n"
    "                  \"description\": \"a passage of a plain text of the depot, quoted by its content"
    " (docs/chat-format.md, \\\"Excerpts\\\"): the corpus build writes the passage in its place\",\n"
    "                  \"properties\": {\"type\": true, \"source\": {\"type\": \"string\", \"minLength\": 1,"
    " \"description\": \"the id of the quoted text\"},\n"
    "                                 \"selector\": {\"type\": \"object\", \"additionalProperties\": false,"
    " \"required\": [\"type\", \"exact\"],\n"
    "                                              \"description\": \"a W3C Web Annotation"
    " TextQuoteSelector (https://www.w3.org/TR/annotation-model/#text-quote-selector)\",\n"
    "                                              \"properties\": {\"type\": {\"const\": \"TextQuoteSelector\"},\n"
    "                                                             \"exact\": {\"type\": \"string\","
    " \"description\": \"the passage, character for character\"},\n"
    "                                                             \"prefix\": {\"type\": \"string\","
    " \"description\": \"the characters right before it\"},\n"
    "                                                             \"suffix\": {\"type\": \"string\","
    " \"description\": \"the characters right after it\"}}}}}},\n"
    "        {\"if\": {\"properties\": {\"type\": {\"const\": \"tools\"}}},\n"
    "         \"then\": {\"additionalProperties\": false, \"required\": [\"type\", \"tools\"],\n"
    "                  \"description\": \"the tools defined from this point of the conversation on\",\n"
    "                  \"properties\": {\"type\": true, \"tools\": {\"$ref\": \"#/$defs/tools\", \"minItems\":"
    " 1}}}}\n"
    "      ]\n"
    "    }\n"
    "  }\n"
    "}\n"
)


def _to_15(db: Database, log):
    """Format 14 to 15, as the module says: the conversation kind's
    schema, in one change of the depot recorded in a change file."""
    log(f"{db.path}: writing the schema of the kind conversation that takes what an agent harness records, in one "
        "change that writes one row of kinds, recorded in a change file: the next backup sends no full copy")
    with db.write("upgrade") as (con, number):
        con.execute("UPDATE kinds SET schema = ? WHERE id = 'conversation'", (CONVERSATION_15,))
        _about_at(con, number, 15)
    log(f"{db.path}: the depot is at format 15")


# format 16: the listing of the current texts of each score, each row a score's name, its text's key (ORDER) and its
# value, filled from the current revisions sorted by name and key, so its rows are written in the order of its key;
# the index of its rows by name and value; the partial index of the current texts of every kind but plain
SCORES_TABLE_16 = ("CREATE TABLE IF NOT EXISTS text_scores (name TEXT NOT NULL, key TEXT NOT NULL, value REAL NOT NULL, "
                   "PRIMARY KEY (name, key)) WITHOUT ROWID")
FILL_SCORES_16 = ("INSERT OR IGNORE INTO text_scores (name, key, value) SELECT s.value ->> 'name', t.key, "
                  f"s.value ->> 'value' FROM (SELECT {ORDER} AS key, scores FROM texts_revisions NOT INDEXED "
                  "WHERE latest AND scores IS NOT NULL) t, json_each(t.scores) s ORDER BY 1, 2")
SCORE_VALUE_16 = "CREATE INDEX IF NOT EXISTS text_scores_value ON text_scores (name, value)"
KIND_16 = (f"CREATE INDEX IF NOT EXISTS texts_kind ON texts_revisions (content_kind, {ORDER}) "
           "WHERE latest AND content_kind <> 'plain'")


def _to_16(db: Database, log):
    """Format 15 to 16, as the module says: the table text_scores filled,
    then its index text_scores_value and the index texts_kind, while the
    depot is marked half upgraded."""
    from .depot import half_upgraded
    if not half_upgraded(db.reader()):
        with db.bulk() as con:
            con.execute(f"CREATE TABLE {UNDER_WAY} (stage TEXT NOT NULL PRIMARY KEY, after INTEGER NOT NULL)")
            con.execute(SCORES_TABLE_16)
            _new_format(con, 16)
    reader = db.reader()
    scores = reader.execute("SELECT coalesce(sum(texts), 0) FROM counts WHERE facet = 'score'").fetchall()[0][0]
    revisions = reader.execute("SELECT coalesce(max(rowid), 0) FROM texts_revisions").fetchall()[0][0]
    log(f"{db.path}: listing the {scores:,} scores of its current texts in text_scores, in one statement that reads "
        f"each of its {revisions:,} revisions once, sorts the scores in SQLite's temporary folder (SQLITE_TMPDIR, "
        "else /var/tmp, /usr/tmp or /tmp) and writes them in the order of the table's key; run again after a stop, "
        "it lists them again")
    began = time.monotonic()
    with db.bulk() as con:
        con.execute("DELETE FROM text_scores")
        con.execute(FILL_SCORES_16)
    log(f"{db.path}: the scores are listed, in {time.monotonic() - began:.0f} seconds; building the index "
        "text_scores_value of their values, in one statement that reads text_scores once and sorts in SQLite's "
        "temporary folder")
    began = time.monotonic()
    with db.bulk() as con:
        con.execute(SCORE_VALUE_16)
    log(f"{db.path}: the index text_scores_value is built, in {time.monotonic() - began:.0f} seconds; building the "
        "index texts_kind of the current texts of every kind but plain, in one statement that reads each current "
        "text's row once")
    began = time.monotonic()
    with db.bulk() as con:
        con.execute(KIND_16)
        con.execute(f"DROP TABLE {UNDER_WAY}")
    log(f"{db.path}: the index texts_kind is built, in {time.monotonic() - began:.0f} seconds; the depot is at "
        "format 16")

# each format of an SQLite file below the code's: the step that brings it to the next
FILE_STEPS = {13: _to_14, 14: _to_15, 15: _to_16}
# the formats whose step to the next changes no layout: it is written as a change of the depot, recorded in a change
# file, and the file is not marked for a full copy
RECORDED = {14}


# what `depot upgrade --check` takes for the time of what it does not read itself: current texts a second whose entry
# the step to format 14 adds to the index texts_length (1,500,000 in 6 seconds on a depot of 17.7 GB, the file partly
# in the page cache; taken lower, for a file read from the disk), and the bytes of the file an entry takes
# (101,588,992 bytes for those 1,500,000)
RATE_14, LENGTH_ENTRY_14 = 200_000, 70
# and the revisions a second its count of the scores' values reads (SCORE_VALUES_14: 11,247,035 in 12 seconds on
# a depot of 2.5 million texts, read from the disk, its texts holding 3 million scores; taken lower, for texts of more
# scores)
RATE_14_SCORES = 400_000
# the same for the step to format 16, measured on bench/filters.py's depot of 10,000,000 texts and 9,092,907 scores
# (8.7 GB, read from the disk but held whole by the page cache once read: 30 seconds to list the scores, 15 to build
# the index of their values, 8 to build texts_kind): revisions a second each of its two reads of texts_revisions goes
# over (1,250,000 there; taken lower, for a file far bigger than the memory), scores a second it sorts and writes into
# text_scores and the index of their values (245,000 there), and the bytes of the file a score takes there, table and
# index (1,241,690,112 for those scores), and an entry of texts_kind
RATE_16_READ, RATE_16_SCORES, SCORE_ROW_16, KIND_ENTRY_16 = 250_000, 250_000, 137, 70
RUNBOOK = (
    "Before: run `depot backup` right before the upgrade; restoring that backup needs the wic-depot of the depot's "
    f"format now, since this wic-depot (format {FORMAT}) cannot open a depot of format {FORMAT - 1} or older.",
    f"Order: upgrade the server first, then each clone: a clone of format {FORMAT} refuses an upstream of format "
    f"{FORMAT - 1}.",
    "Stop: stop every process that has the depot open (`depot serve`, its jobs, a backup, any other `depot` "
    "command) before `--yes`; the upgrade refuses while one still has the file open, since the code of the old "
    "format checks the format only when it opens the depot and would go on writing into the half-upgraded file.")


@dataclass
class Check:
    """What `depot upgrade --check` found: whether the upgrade may run
    (passed), what it says (lines), its cost ({seconds, wal, added, backup},
    seconds by step) and whether there is anything to upgrade (needed)."""
    passed: bool
    lines: list[str]
    cost: dict = field(default_factory=dict)
    needed: bool = True


def check(address: str) -> Check:
    """What upgrading the depot at address would do, read through a
    connection that opens its file read-only, so nothing is written: the
    steps left and the cost of them together, then the runbook (RUNBOOK) and
    the command that runs it. OtherFormat for a format newer than the
    code's or older than OLDEST."""
    from .depot import format_of, half_upgraded, location, other_format
    path = location(address)
    command = "depot upgrade --yes"
    found = format_of(address)
    if found > FORMAT or found < OLDEST:
        raise OtherFormat(other_format(str(path), found))
    db = Database(path, readonly=True)
    try:
        con = db.reader()
        start, half = _format(db), half_upgraded(con)
        if start < OLDEST:
            raise OtherFormat(other_format(str(path), start))
        if start >= FORMAT:
            return Check(True, [f"{path}: at format {FORMAT} already, nothing to upgrade"], needed=False)
        lines = [f"{path}: format {start}" + (f", an upgrade to format {start + 1} not ended" if half else "")
                 + f"; the upgrade runs the steps {', '.join(f'{one} to {one + 1}' for one in range(start, FORMAT))}"]
        cost = _cost_from(con, path, start)
        return Check(True, [*lines, *cost.pop("lines"), *RUNBOOK, f"Run: {command}"], cost=cost)
    finally:
        db.close()


def _step_16(con) -> dict:
    """What the step to format 16 costs, from the counts and the highest
    rowid of texts_revisions: {seconds, added: the bytes of the file it adds,
    temporary: the bytes SQLite's sort of the scores takes, scores: how
    many it lists, items: how many current texts of a kind other than plain
    the index of kinds holds, revisions: how many rows it reads}."""
    scores = con.execute("SELECT coalesce(sum(texts), 0) FROM counts WHERE facet = 'score'").fetchall()[0][0]
    revisions = con.execute("SELECT coalesce(max(rowid), 0) FROM texts_revisions").fetchall()[0][0]
    items = con.execute("SELECT coalesce(sum(texts), 0) FROM counts WHERE facet = 'kind' "
                        "AND name NOT LIKE '% plain'").fetchall()[0][0]  # a name is the status, a space, the kind
    seconds = 2 * revisions / RATE_16_READ + scores / RATE_16_SCORES
    return {"seconds": seconds, "added": scores * SCORE_ROW_16 + items * KIND_ENTRY_16,
            "temporary": scores * SCORE_ROW_16, "scores": scores, "items": items, "revisions": revisions}


def _cost_16(con, path: Path) -> dict:
    """The cost of the step to format 16 alone (Check.cost) and its lines."""
    step = _step_16(con)
    added, seconds = step["added"], step["seconds"]
    size = path.stat().st_size
    lines = ["Cost of the step 15 to 16:",
             f"  listing the {step['scores']:,} scores of the current texts in text_scores, with the index of their "
             f"values, and building the index texts_kind of the {step['items']:,} current texts of a kind other "
             f"than plain, each reading the {step['revisions']:,} revisions once: about {seconds:,.0f} seconds "
             f"({seconds / 60:,.1f} minutes)",
             f"  temporary folder: SQLite sorts the scores and the index's entries in it (SQLITE_TMPDIR, else "
             f"/var/tmp, /usr/tmp or /tmp), about {_size(step['temporary'])} of free disk",
             f"  disk added: about {_size(added)}, the table and the two indexes",
             f"  WAL at its largest: about {_size(step['scores'] * SCORE_ROW_16)}, the pages of the table or of "
             f"the index of values, cut back to {_size(JOURNAL_LIMIT)} after each statement",
             f"  backup: the next `depot backup` sends a full copy of the file, about {_size(size + added)}, "
             "onto the dock (the step marks the file for a full copy, since change files record no layout)"]
    return {"seconds": {"15 to 16": seconds}, "again": 0.0, "added": added, "wal": step["scores"] * SCORE_ROW_16,
            "backup": size + added, "temporary": step["temporary"], "lines": lines}


def _cost_from(con, path: Path, start: int) -> dict:
    """The cost of the steps from format 13, 14 or 15 to the code's
    (Check.cost) and its lines: the step to format 16 marks the file for
    a full copy, so the next backup sends one whatever the steps before."""
    last = _cost_16(con, path)
    if start == 15:
        return last
    first = _cost_14(con, path) if start == 13 else _cost_15(path)
    added = first["added"] + last["added"]
    return {"seconds": {**first["seconds"], **last["seconds"]}, "again": 0.0, "added": added,
            "wal": max(first["wal"], last["wal"]), "backup": path.stat().st_size + added,
            "temporary": max(first["temporary"], last["temporary"]),
            "lines": [one for one in first["lines"] if not one.startswith("  backup:")] + last["lines"]}


def _cost_15(path: Path) -> dict:
    """The cost of the step to format 15 alone (Check.cost) and its lines: one row of kinds written, as a change
    recorded in a change file, so the next backup sends no full copy (backup 0)."""
    lines = ["Cost of the step 14 to 15:",
             "  writing the schema of the kind conversation: one row of kinds, in one transaction, under a second",
             "  disk added: none to speak of; WAL: a few pages",
             "  backup: no full copy; the step changes no layout and is a change of the depot like any other, so the "
             "next `depot backup` sends its change file, a few kilobytes, with the change files waiting before it, on "
             "the depot's timeline"]
    return {"seconds": {"14 to 15": 0.0}, "again": 0.0, "added": 0, "wal": 0, "backup": 0, "temporary": 0,
            "lines": lines}


def _cost_14(con, path: Path) -> dict:
    """The cost of the steps to formats 14 and 15 (Check.cost) and its lines, from the counts of the current texts:
    the step to format 15 writes one row, which takes no time to speak of."""
    current = con.execute("SELECT coalesce(sum(texts), 0) FROM counts WHERE facet = 'status'").fetchall()[0][0]
    revisions = con.execute("SELECT coalesce(max(rowid), 0) FROM texts_revisions").fetchall()[0][0]
    counting, building = revisions / RATE_14_SCORES, current / RATE_14
    seconds, added = {"13 to 14": counting + building, "14 to 15": 0.0}, current * LENGTH_ENTRY_14
    size = path.stat().st_size
    lines = ["Cost of the steps 13 to 14 and 14 to 15:",
             f"  counting the values of the scores over {revisions:,} revisions: about {counting:,.0f} seconds "
             f"({counting / 60:,.1f} minutes)",
             f"  building the index texts_length of {current:,} current texts: about {building:,.0f} "
             f"seconds ({building / 60:,.1f} minutes)",
             "  writing the schema of the kind conversation (14 to 15): one row of kinds, under a second",
             f"  temporary folder: SQLite sorts the index's entries in it (SQLITE_TMPDIR, else /var/tmp, /usr/tmp or "
             f"/tmp), about {_size(added)} of free disk",
             f"  disk added: about {_size(added)}, the index",
             f"  WAL at its largest: about {_size(added)}, the index's pages, cut back to {_size(JOURNAL_LIMIT)} "
             "after the step",
             f"  backup: the next `depot backup` sends a full copy of the file, about {_size(size + added)}, "
             "onto the dock (the step 13 to 14 marks the file for a full copy, since change files record no layout; "
             "the step 14 to 15, which changes none, is a change of the depot, which that full copy holds)"]
    return {"seconds": seconds, "again": 0.0, "added": added, "wal": added, "backup": size + added,
            "temporary": added, "lines": lines}


def _size(value: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{value:,.0f} {unit}" if unit == "bytes" else f"{value:,.1f} {unit}"
        value /= 1000
    return f"{value:,.1f} TB"
