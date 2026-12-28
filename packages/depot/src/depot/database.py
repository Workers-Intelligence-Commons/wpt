"""The depot's SQLite file: its connections, its SQL functions and views,
and the write that records each change.

A depot is one SQLite file in WAL mode. Several processes may open it:
each reads at any time, and SQLite's lock lets one write at a time, the
others waiting for it (WAIT), however long it writes. Inside a process, one
connection writes, under a lock its threads share, and each thread reads
through connections of its own.

Every connection sees the tables by their names (depot.schema) and the
views of the current state (schema.VIEWS), made on it as temporary views,
with four functions: part_text, a part's stored value as its text,
content_too_big, which refuses a content version too big for one value of
SQLite, export_key, a text's export key from its id (depot.ids), and
has_word(text, word), 1 when text holds word, the case of its ASCII
letters ignored as LIKE ignores it, with no letter, digit or underscore
right before or after it (a plain search's whole words,
depot.filters), else 0. A person's SQL (the query of `depot sql`, a condition
selecting texts) runs on a connection of its own that opens the file
read-only and whose authorizer lets a statement only read (READS): a
statement that writes, attaches another database, runs a pragma (but
reading data_version, READ_PRAGMAS) or loads an extension is refused, and a query is one statement (one_statement). Its
time is bounded when `deadline` is set (a time.monotonic() value): past it,
the statement is interrupted.

A write (Database.write) is one change: one transaction that begins by
taking the write lock and its change number, the next after every change
of the depot (or after `past`, for a pull), and adds its row to changes.
SQLite's session records every row the transaction changes; before COMMIT
the session's changeset goes to a file of the waiting folder (WAITING,
beside the depot's file), named by the change number, the number of the
change before it and the change's time (waiting_name), with `.pending` at
its end, and the file and the folder are synced. Once the transaction is
committed the file is renamed without `.pending`: it is final. A crash
between the two leaves a pending file; the next write (or backup) of any
process keeps it, renamed, when its change is in the depot, and drops it
otherwise. It does so holding the write lock, which no other process holds
between writing its pending file and committing.

A failure inside a write rolls the whole transaction back: a refused or
failed change writes nothing. A deleted row's bytes are overwritten in the
file (secure_delete), so an erased passage leaves no copy in the file's free
pages, and after an erasure the WAL is folded into the file and emptied
(checkpoint). The changesets keep what each change wrote and deleted, an
erased passage included, until a backup sends them away (depot.backup).

A file a command makes whole (a new depot, a clone, an upgrade step that
changes the layout, a restore) holds the marker FULL_COPY_NEXT in its waiting folder: its next backup
sends a full copy, which every change after it builds on. It also gets a
new timeline (TIMELINE, a random id in the waiting folder), which its
backups record: a depot restored to an earlier moment numbers its changes
on from there again, and its timeline keeps them apart from the changes
of the same numbers the depot it came from made.

The writing connection keeps a page cache of an eighth of the machine's
memory, between 256 MiB and 8 GiB (cache_kib), and after each
write SQLite truncates the WAL back to JOURNAL_LIMIT bytes once its pages
are folded into the file, so the WAL does not keep the size of the largest
write.

A depot that nothing backs up holds the marker NO_BACKUP in its waiting
folder (`depot backup --off`, Database.backup_off): its writes record no
change file, so the folder does not grow, and its next backup turns the
recording back on and sends a full copy.
"""

import contextlib
import ctypes
import functools
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import apsw
import apsw.ext

from . import ids
from .errors import BadQuery, DepotExists, NotADepot, TimeLimitReached
from .parts import unpack
from .schema import SQL_STRING, VIEWS, ddl

WAIT = 24 * 3600 * 1000  # milliseconds a write waits for the write lock another process holds
WAITING = ".waiting"  # what the waiting folder's name adds to the depot file's name
PENDING, FINAL = ".pending", ".changeset"
FULL_COPY_NEXT = "full-copy-next"  # the marker of a file made whole: its next backup sends a full copy
TIMELINE = "timeline"  # the file of the waiting folder that holds the id of the file's timeline
NO_BACKUP = "no-backup"  # the marker of a depot nothing backs up: its writes record no change file
JOURNAL_LIMIT = 64 << 20


def machine_memory() -> int | None:
    """The bytes of memory this machine has, None when it does not say."""
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        *((name, ctypes.c_ulonglong) for name in ("total", "available", "total_page_file",
                          "available_page_file", "total_virtual", "available_virtual", "available_extended"))]
        status = Status(length=ctypes.sizeof(Status))
        return status.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return None


def cache_kib(total: int | None) -> int:
    """The KiB of page cache the writing connection keeps on a machine of
    total bytes of memory (None when it does not say): an eighth of it,
    between 256 MiB and 8 GiB. A write of many texts touches the pages of
    every index it adds to all over a file of terabytes, so a cache as
    large as the machine allows saves each of them a read: 8 GiB in place
    of 256 MiB took a change of 350,000 texts to a depot of 1.4 TB from
    about 520 s to between 360 and 460 s."""
    return min(max((total or 0) // 8 >> 10, 256 << 10), 8 << 20)


# the pragmas of a connection that writes: the WAL file cut back to JOURNAL_LIMIT bytes once a checkpoint has copied
# it into the file, so it does not keep the size of the largest write, and its page cache (cache_kib)
WRITER = ("synchronous = FULL", "secure_delete = ON", "temp_store = FILE", f"journal_size_limit = {JOURNAL_LIMIT}",
          f"cache_size = -{cache_kib(machine_memory())}")
STEPS = 10_000  # SQLite steps between two checks of a person's statement's time limit
# what a person's statement may do: read rows, call functions, recurse in a common table expression
READS = {apsw.SQLITE_SELECT, apsw.SQLITE_READ, apsw.SQLITE_FUNCTION, apsw.SQLITE_RECURSIVE}
REFUSED_FUNCTIONS = {"load_extension"}
# the pragmas a person's statement may read, with no value: data_version, which the title index (an FTS5 table,
# depot.titles) reads to know whether the file changed since it last read it
READ_PRAGMAS = {"data_version"}
_NAME = re.compile(r"(\d+)-(\d+)-(\d{8}T\d{6}\.\d{6}Z)")


def waiting_name(number: int, previous: int, made_at: str) -> str:
    """The name, without its ending, of the file of the change number, made
    right after the change previous, at made_at (ISO 8601 in UTC)."""
    return f"{number:012d}-{previous:012d}-{datetime.fromisoformat(made_at):%Y%m%dT%H%M%S.%fZ}"


def parse_waiting(name: str) -> tuple[int, int, datetime] | None:
    """(change number, the change before it, its time) of a change file's
    name (with or without its ending), None for another name."""
    found = _NAME.match(name)
    if found is None:
        return None
    return (int(found[1]), int(found[2]),
            datetime.strptime(found[3], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=UTC))


def now() -> str:
    return datetime.now(UTC).isoformat()


def sync_folder(folder: Path):
    """Put the folder's entries (a file made, renamed or removed) on the disk; nothing where folders cannot be
    opened (Windows)."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def rows(cursor) -> list[dict]:
    """The rows a cursor gives, as dicts by column name."""
    found, names = [], None
    for one in cursor:
        names = names or [column[0] for column in cursor.get_description()]
        found.append(dict(zip(names, one)))
    return found


class Database:
    """The depot's SQLite file at path; readonly: every connection opens it
    read-only (Depot.view)."""

    def __init__(self, path: Path, readonly: bool = False):
        self.path = Path(path)
        self.waiting = self.path.with_name(self.path.name + WAITING)
        self.readonly = readonly
        self.deadline: float | None = None  # when a person's statement is interrupted, a time.monotonic() value
        self._lock = threading.RLock()
        self._local = threading.local()
        self._writer = None

    # Connections

    def create(self):
        """A new file holding every table, empty, and its waiting folder
        with FULL_COPY_NEXT. DepotExists when the path holds a file."""
        if self.path.exists():
            raise DepotExists(f"{self.path} already exists: a new depot is a new file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = apsw.Connection(str(self.path))
        try:
            con.execute("PRAGMA journal_mode = WAL").fetchall()
            with con:
                for statement in ddl():
                    con.execute(statement)
        finally:
            con.close()
        self.mark_full_copy()

    def mark_full_copy(self):
        """Mark the file as made whole: a new timeline, and a full copy at its next backup."""
        self.waiting.mkdir(exist_ok=True)
        _write_synced(self.waiting / TIMELINE, secrets.token_hex(16))
        (self.waiting / FULL_COPY_NEXT).touch()
        sync_folder(self.waiting)

    def recording(self) -> bool:
        """Whether the depot's writes record their change files (no NO_BACKUP marker)."""
        return not (self.waiting / NO_BACKUP).exists()

    def backup_off(self):
        """Stop recording change files: the marker NO_BACKUP, the waiting
        change files deleted (no backup will send them), and a new timeline
        whose next backup sends a full copy. Under the write lock, so no
        write is between recording and not."""
        with self._held_lock() as con:
            self._settle(con)
            self.mark_full_copy()
            _write_synced(self.waiting / NO_BACKUP, "")
            for path in self.waiting_files():
                path.unlink()
            sync_folder(self.waiting)

    def backup_on(self):
        """Record change files again (NO_BACKUP removed), under the write
        lock: every write after it is recorded, so a full copy taken after
        it and the change files after that copy hold every change."""
        with self._held_lock():
            (self.waiting / NO_BACKUP).unlink(missing_ok=True)
            sync_folder(self.waiting)

    @contextlib.contextmanager
    def _held_lock(self) -> Iterator[apsw.Connection]:
        """The write lock, held without writing: no write of any process runs meanwhile."""
        with self._lock:
            con = self._write_connection()
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            finally:
                with contextlib.suppress(apsw.Error):
                    con.execute("ROLLBACK")

    def timeline(self) -> str:
        """The id of the file's timeline; a new one, with a full copy at the
        next backup, when the waiting folder holds none."""
        path = self.waiting / TIMELINE
        if not path.is_file():
            self.mark_full_copy()
        return path.read_text(encoding="utf-8").strip()

    def connect(self, person: bool = False, pragmas: tuple[str, ...] = ()) -> apsw.Connection:
        """A new connection with the functions and the views; person: for a
        person's SQL, read-only and authorized to read only. The pragmas run
        before the views are made, since changing temp_store drops every
        temporary view."""
        if not self.path.is_file():
            raise NotADepot(f"{self.path} holds no depot: a depot is one SQLite file")
        if person or self.readonly:
            con = apsw.Connection(f"file:{quote(self.path.as_posix())}?mode=ro",
                                  flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)
        else:
            con = apsw.Connection(str(self.path))
        con.set_busy_timeout(WAIT)
        con.create_scalar_function("part_text", _part_text, 1, deterministic=True)
        con.create_scalar_function("content_too_big", _too_big, 3, deterministic=True)
        con.create_scalar_function("export_key", ids.export_key, 1, deterministic=True)
        con.create_scalar_function("has_word", _has_word, 2, deterministic=True)
        try:
            for pragma in pragmas:
                con.execute(f"PRAGMA {pragma}").fetchall()
            for name, query in VIEWS.items():
                con.execute(f"CREATE TEMP VIEW {name} AS {query}")
        except apsw.SQLError as error:
            con.close()
            raise NotADepot(f"{self.path} is not a depot of this layout: {error}") from None
        except apsw.NotADBError:
            con.close()
            raise NotADepot(f"{self.path} is not an SQLite file") from None
        if person:
            con.authorizer = _authorize
            con.set_progress_handler(self._past_deadline, STEPS)
        return con

    def _past_deadline(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline

    def reader(self) -> apsw.Connection:
        """The connection this thread reads through: the writer while this
        thread writes (it sees what the write wrote so far), else the
        thread's own."""
        writing = getattr(self._local, "writing", None)
        if writing is not None:
            return writing
        if getattr(self._local, "reader", None) is None:
            self._local.reader = self.connect()
        return self._local.reader

    def person(self) -> apsw.Connection:
        """The connection this thread runs a person's SQL on."""
        if getattr(self._local, "person", None) is None:
            self._local.person = self.connect(person=True)
        return self._local.person

    def query(self, sql: str, params=None) -> list[dict]:
        """The rows of the depot's own query, on reader()."""
        return rows(self.reader().execute(sql, params))

    def person_query(self, sql: str, params=None) -> Iterator[tuple]:
        """The rows of a query that holds a person's SQL, as tuples, on
        person(): BadQuery when it is not one statement or SQLite refuses
        it."""
        con = self.person()
        one_statement(con, sql)
        try:
            cursor = con.execute(sql, params)
            yield from cursor
        except apsw.InterruptError:
            raise TimeLimitReached("the query ran past its time limit and was stopped") from None
        except (apsw.SQLError, apsw.AuthError, apsw.ConstraintError, apsw.RangeError, apsw.MismatchError,
                apsw.TooBigError, apsw.ReadOnlyError) as error:
            raise BadQuery(f"{type(error).__name__}: {error}") from None

    def person_rows(self, sql: str, params=None) -> list[dict]:
        """person_query's rows as dicts by column name."""
        names = person_columns(self.person(), sql)
        return [dict(zip(names, one)) for one in self.person_query(sql, params)]

    def select_into(self, con: apsw.Connection, table: str, query: str):
        """Add the ids a query that holds a person's SQL gives to the
        temporary table (one column, id) on the writer connection con, inside
        a write: the query must be one statement that only reads (checked on
        person()), and it runs under an authorizer that lets it read and add
        rows to that table only. BadQuery otherwise, or when SQLite refuses
        it."""
        one_statement(self.person(), query)

        def authorize(action, first, second, database, trigger):
            if action == apsw.SQLITE_INSERT and first == table and database == "temp":
                return apsw.SQLITE_OK
            return _authorize(action, first, second, database, trigger)
        previous = con.authorizer
        con.authorizer = authorize
        try:
            con.execute(f"INSERT INTO temp.{table} (id) {query}")
        except (apsw.SQLError, apsw.AuthError, apsw.ConstraintError, apsw.RangeError, apsw.MismatchError,
                apsw.TooBigError, apsw.ReadOnlyError) as error:
            raise BadQuery(f"{type(error).__name__}: {error}") from None
        finally:
            con.authorizer = previous

    # Writing

    @contextlib.contextmanager
    def write(self, kind: str, past: int = 0) -> Iterator[tuple[apsw.Connection, int]]:
        """One change of that kind: (the writer connection, its change
        number), in a transaction that holds the write lock and is
        recorded unless the depot is marked NO_BACKUP (the module's
        docstring); committed when the block ends,
        rolled back whole when it raises."""
        with self._lock:
            con = self._write_connection()
            con.execute("BEGIN IMMEDIATE")
            session = pending = None
            try:
                self._settle(con)
                previous = con.execute("SELECT coalesce(max(id), 0) FROM changes").fetchall()[0][0]
                number, made_at = max(previous, past) + 1, now()
                if self.recording():
                    session = apsw.Session(con, "main")
                    session.attach(None)
                con.execute("INSERT INTO changes (id, kind, made_at) VALUES (?, ?, ?)", (number, kind, made_at))
                self._local.writing = con
                try:
                    yield con, number
                finally:
                    self._local.writing = None
                if session is not None:
                    pending = self.waiting / (waiting_name(number, previous, made_at) + PENDING)
                    self.waiting.mkdir(exist_ok=True)
                    with open(pending, "wb") as file:
                        session.changeset_stream(file.write)
                        file.flush()
                        os.fsync(file.fileno())
                    sync_folder(self.waiting)
                con.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(apsw.Error):
                    con.execute("ROLLBACK")
                if pending is not None:
                    pending.unlink(missing_ok=True)
                raise
            finally:
                if session is not None:
                    session.close()
            _final(pending)

    @contextlib.contextmanager
    def bulk(self) -> Iterator[apsw.Connection]:
        """A transaction of the writer that records no change: the rows a
        command writes into a file it is making whole (a clone, an upgrade
        step that changes the layout), which holds FULL_COPY_NEXT."""
        with self._lock:
            con = self._write_connection()
            con.execute("BEGIN IMMEDIATE")
            self._local.writing = con
            try:
                yield con
                con.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(apsw.Error):
                    con.execute("ROLLBACK")
                raise
            finally:
                self._local.writing = None

    def settle(self):
        """Keep or drop the pending files of the waiting folder (the
        module's docstring), holding the write lock, writing no change."""
        if self.readonly:
            return
        with self._lock:
            con = self._write_connection()
            con.execute("BEGIN IMMEDIATE")
            try:
                self._settle(con)
            finally:
                con.execute("ROLLBACK")

    def _settle(self, con: apsw.Connection):
        if not self.waiting.is_dir():
            return
        for path in sorted(self.waiting.glob("*" + PENDING)):
            found = parse_waiting(path.name)
            held = found is not None and con.execute("SELECT 1 FROM changes WHERE id = ?", (found[0],)).fetchall()
            if held:
                _final(path)
            else:
                path.unlink(missing_ok=True)
                sync_folder(self.waiting)

    def checkpoint(self):
        """Fold the WAL into the file and empty it, so no page an erasure
        overwrote stays in the WAL; it waits for the readers that hold it."""
        with self._lock:
            self._write_connection().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()

    def _write_connection(self) -> apsw.Connection:
        if self.readonly:
            raise NotADepot(f"{self.path} is opened to read only")
        if self._writer is None:
            self._writer = self.connect(pragmas=WRITER)
        return self._writer

    def waiting_files(self) -> list[Path]:
        """The final change files of the waiting folder, in the order of their change numbers."""
        if not self.waiting.is_dir():
            return []
        return sorted((path for path in self.waiting.glob("*" + FINAL) if parse_waiting(path.name)),
                      key=lambda path: parse_waiting(path.name)[0])

    def copy_to(self, target: Path) -> int:
        """A consistent full copy of the file into target, a new file, made
        with SQLite's backup in one step while writers go on: the number of
        the last change it holds."""
        source = self.connect()
        try:
            copy = apsw.Connection(str(target))
            try:
                with copy.backup("main", source, "main") as step:
                    step.step(-1)
                return copy.execute("SELECT coalesce(max(id), 0) FROM changes").fetchall()[0][0]
            finally:
                copy.close()
        finally:
            source.close()

    def close(self):
        for one in (self._writer, getattr(self._local, "reader", None), getattr(self._local, "person", None)):
            if one is not None:
                one.close()
        self._writer = self._local.reader = self._local.person = None


def one_statement(con: apsw.Connection, sql: str):
    """BadQuery unless sql is one statement that reads (a SELECT, WITH or VALUES)."""
    try:
        found = apsw.ext.query_info(con, sql)
    except apsw.Error as error:
        raise BadQuery(f"{type(error).__name__}: {error}") from None
    if found.query_remaining and found.query_remaining.strip().strip(";").strip():
        raise BadQuery("a query is one statement")
    if not found.is_readonly or found.is_explain:
        raise BadQuery("a query is one statement that reads")


def person_columns(con: apsw.Connection, sql: str) -> list[str]:
    """The names of the columns a query gives, without running it."""
    one_statement(con, sql)
    return [one[0] for one in apsw.ext.query_info(con, sql).description or ()]


def _write_synced(path: Path, text: str):
    """Write a small file whole: under another name, synced, then renamed into place."""
    temporary = path.with_name(path.name + ".part")
    with open(temporary, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def _final(pending: Path | None):
    """Rename a pending change file to its final name, once its change is
    committed; nothing when another process renamed it first."""
    if pending is None:
        return
    with contextlib.suppress(FileNotFoundError):
        pending.rename(pending.with_name(pending.name.removesuffix(PENDING) + FINAL))
    sync_folder(pending.parent)


@functools.lru_cache(maxsize=64)
def _word_pattern(word: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(_ascii_lower(word))}(?!\w)")


def _ascii_lower(text: str) -> str:
    """text with its ASCII letters lowered and every other letter as it is, as LIKE compares them."""
    return text.encode("utf-8", "surrogatepass").lower().decode("utf-8", "surrogatepass")


def _has_word(text, word) -> int:
    return int(isinstance(text, str) and isinstance(word, str)
               and _word_pattern(word).search(_ascii_lower(text)) is not None)


def _part_text(value) -> str | None:
    return None if value is None else unpack(value)


def _too_big(text, version, size):
    raise BadQuery(f"the content version {version} of {text} is {size} bytes, more than the {SQL_STRING} a value "
                   "holds in SQLite: read it from its parts, as depot show does")


def _authorize(action, first, second, database, trigger):
    if action == apsw.SQLITE_FUNCTION and (second or "").lower() in REFUSED_FUNCTIONS:
        return apsw.SQLITE_DENY
    if action == apsw.SQLITE_PRAGMA and (first or "").lower() in READ_PRAGMAS and second is None:
        return apsw.SQLITE_OK
    return apsw.SQLITE_OK if action in READS else apsw.SQLITE_DENY
