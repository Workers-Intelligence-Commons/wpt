import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from depot import About, Declaration, Depot, follow, titles
from depot.ids import export_key
from depot_app.dock import Dock

sys.path.insert(0, str(Path(__file__).parent / "support"))  # what several tests share

from stand_in_dock import TOKEN, StandInDock

ME = Declaration("Ada Lovelace", "ada@example.org", True)
# the revisions of texts whose kind, length and bytes (schema.SIZES) are not those of the content version they read,
# as its row of content_lists holds them, or are missing: none when every write kept them exact
SIZES_APART = ("SELECT t.id, t.revision, t.content_kind, t.content_length, t.content_bytes, c.kind, c.length, c.bytes "
               "FROM texts_revisions t LEFT JOIN content_lists c ON c.id = t.id AND c.version = t.content_version "
               "WHERE (t.content_kind, t.content_length, t.content_bytes) IS NOT (c.kind, c.length, c.bytes) "
               "OR t.content_kind IS NULL ORDER BY t.id, t.revision")

# the current revisions whose copy of their text's tags (schema.tags_sql) is not the tags its rows of taggings give,
# and the past revisions that still hold a copy: none when every write kept it exact
TAGS_APART = ("SELECT t.id, t.revision, t.current_tags, (SELECT json_group_array(g.tag ORDER BY g.tag) FROM taggings g "
              "WHERE g.text = t.id AND g.left_change IS NULL) AS now FROM texts_revisions t "
              "WHERE CASE WHEN t.latest THEN t.current_tags IS NOT now ELSE t.current_tags IS NOT NULL END "
              "ORDER BY t.id, t.revision")


def tags_apart(depot: Depot) -> list[tuple]:
    """The rows of TAGS_APART in the depot."""
    return [tuple(row.values()) for row in depot.rows(TAGS_APART)]


def sizes_apart(depot: Depot) -> list[tuple]:
    """The rows of SIZES_APART in the depot."""
    return [tuple(row.values()) for row in depot.rows(SIZES_APART)]


@pytest.fixture
def dock_service(monkeypatch):
    """The stand-in dock (stand_in_dock), which DOCK and DOCK_TOKEN name: what it was asked and what it answered
    were as the dock's description says."""
    service = StandInDock()
    monkeypatch.setenv("DOCK", service.url)
    monkeypatch.setenv("DOCK_TOKEN", TOKEN)
    yield service
    service.close()
    assert service.apart == []


@pytest.fixture
def dock(dock_service):
    return Dock(dock_service.url, TOKEN)


@pytest.fixture
def me():
    return ME


@pytest.fixture
def make_depot(tmp_path):
    """make_depot(name): a new depot in the test's folder, with the license
    CC0-1.0."""
    def make(name="depot"):
        depot = Depot.new(str(tmp_path / f"{name}.sqlite"), About(name, "Ada Lovelace", "ada@example.org"))
        depot.add_license("CC0-1.0", "Creative Commons Zero v1.0 Universal", "The CC0 text.")
        return depot
    return make


# each revision of a text given, in its column tags, the tags the text had while it was its current one (until the
# change before the next revision), as a format older than 13 kept them on its revisions
TAGS_ON_REVISIONS = ("UPDATE texts_revisions SET tags = (SELECT json_group_array(g.tag ORDER BY g.tag) FROM taggings g "
                     "WHERE g.text = texts_revisions.id AND g.joined_change <= u.until AND (g.left_change IS NULL OR "
                     "g.left_change > u.until)) FROM (SELECT r.id, r.revision, coalesce((SELECT min(n.change) - 1 FROM "
                     "texts_revisions n WHERE n.id = r.id AND n.revision > r.revision), 1 << 62) AS until "
                     "FROM texts_revisions r) u WHERE u.id = texts_revisions.id AND u.revision = texts_revisions.revision")


class LegacyRows:
    """Writes the rows of the legacy tables (schema.LEGACY) that no code
    writes any more into a depot of the code's format, as an older format
    left them, with the tags of each text on its revisions, as those
    formats kept them: each write gives every revision the tags its text
    had while it was the current one (TAGS_ON_REVISIONS)."""

    def library(self, depot: Depot, name: str, texts: list[str], locked: bool = False) -> str:
        """A library of the depot holding texts from now on, locked at once
        when locked (its pins at each text's current revision): its id."""
        with depot.db.write("legacy library") as (con, number):
            con.execute(TAGS_ON_REVISIONS)
            library = depot._id(depot._take(con, "libraries"))
            con.execute("INSERT INTO libraries_revisions (id, revision, change, latest, name, locked_at) "
                        "VALUES (?, 1, ?, 1, ?, ?)", (library, number, name, "2026-01-01T00:00:00Z" if locked else None))
            for text in texts:
                key = export_key(text)
                con.execute("INSERT INTO memberships (library, text, joined_change, export_key) VALUES (?, ?, ?, ?)",
                            (library, text, number, key))
                if locked:
                    con.execute("INSERT INTO pins (library, text, revision, change, export_key) SELECT ?, id, "
                                "revision, ?, ? FROM texts_revisions WHERE id = ? AND latest", (library, number, key, text))
            if texts:
                self._moved(con, library, number)
        return library

    def _moved(self, con, library: str, number: int):
        """The library's memberships moved at the change number, as library_moves records it."""
        con.execute("INSERT INTO library_moves (library, change) VALUES (?, ?) ON CONFLICT (library) DO UPDATE SET "
                    "change = excluded.change", (library, number))

    def put(self, depot: Depot, library: str, texts: list[str]):
        """The texts in the open library from now on."""
        with depot.db.write("legacy put") as (con, number):
            con.executemany("INSERT INTO memberships (library, text, joined_change, export_key) VALUES (?, ?, ?, ?)",
                            [(library, text, number, export_key(text)) for text in texts])
            self._moved(con, library, number)

    def lock(self, depot: Depot, library: str):
        """The open library locked now: a revision of it with locked_at, its
        texts pinned at their current revisions."""
        with depot.db.write("legacy lock") as (con, number):
            [(revision, name)] = con.execute("SELECT revision, name FROM libraries_revisions WHERE id = ? AND latest",
                                             (library,)).fetchall()
            con.execute("UPDATE libraries_revisions SET latest = 0 WHERE id = ?", (library,))
            con.execute("INSERT INTO libraries_revisions (id, revision, change, latest, name, locked_at) "
                        "VALUES (?, ?, ?, 1, ?, '2026-01-01T00:00:00Z')", (library, revision + 1, number, name))
            con.execute("INSERT INTO pins (library, text, revision, change, export_key) SELECT m.library, m.text, "
                        "t.revision, ?, m.export_key FROM memberships m JOIN texts_revisions t ON t.id = m.text AND "
                        "t.latest WHERE m.library = ? AND m.left_change IS NULL", (number, library))

    def dataset(self, depot: Depot, name: str, libraries: list[str], shares: list[tuple[str, float]] | None = None,
                max_tokens: int | None = None) -> dict:
        """A dataset of the depot reading its libraries at the current
        change, with no figures stored: its current row."""
        with depot.db.write("legacy dataset") as (con, number):
            con.execute(TAGS_ON_REVISIONS)
            dataset = depot._id(depot._take(con, "datasets"))
            refs = [{"depot": None, "library": one, "change": number - 1} for one in libraries]
            con.execute("INSERT INTO datasets_revisions (id, revision, change, latest, name, tokenizer, libraries, "
                        "shares, max_tokens) VALUES (?, 1, ?, 1, ?, 'tok', ?, ?, ?)",
                        (dataset, number, name, json.dumps(refs),
                         None if shares is None else json.dumps([{"tag": tag, "share": share} for tag, share in shares]),
                         max_tokens))
        return depot.rows("SELECT id, revision, change, name, tokenizer, libraries, shares, max_tokens, vocabulary "
                          "FROM datasets_revisions WHERE latest AND id = ?", (dataset,))[0]


@pytest.fixture
def legacy_rows():
    """The writer of legacy rows (LegacyRows)."""
    return LegacyRows()


def read_title_index(depot: Depot) -> dict:
    """What the depot's title index holds, as far as it can be read: {terms: each trigram it holds with how many
    texts it gives for it, unfound: the current texts with a title the index does not give for every trigram of
    their title}; a recount makes the terms again from the texts, so a write kept the index exact when they stay
    equal and unfound stays empty."""
    con = depot.db.reader()
    con.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp.title_terms USING fts5vocab(main, {titles.TABLE}, row)")
    terms = con.execute("SELECT term, doc FROM temp.title_terms ORDER BY term").fetchall()
    unfound = [text for text, title in con.execute("SELECT id, title FROM texts_revisions WHERE latest AND title "
                                                   "IS NOT NULL AND length(title) >= 3 ORDER BY id")
               if not con.execute(f"SELECT 1 FROM (SELECT ? AS id) x, {titles.TABLE} WHERE {titles.TABLE} MATCH ? "
                                  f"AND rowid = {titles.row_sql('x.id')}", (text, titles.match([title]))).fetchall()]
    return {"terms": terms, "unfound": unfound}


@pytest.fixture
def title_index():
    """title_index(depot): read_title_index."""
    return read_title_index


@pytest.fixture
def serve():
    """serve(depot): the web address of a server answering the follow routes
    over the depot, as the web app's do (depot.follow), stopped after
    the test."""
    servers = []

    def start(depot: Depot) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                route = self.path.rsplit("/", 1)[-1]
                if route == "head":
                    data = [json.dumps(follow.head(depot)).encode()]
                elif route == "rows":
                    data = follow.rows(depot, body["table"], body.get("ranges"), body.get("after"), body.get("texts"))
                else:
                    data = follow.parts(depot, body["keys"])
                self.send_response(200)
                self.end_headers()
                for chunk in data:
                    self.wfile.write(chunk)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()
