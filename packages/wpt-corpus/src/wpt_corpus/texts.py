"""The text file format a corpus delivery is written in (the corpus job
writes it, wpt_corpus.writing) and training turns into token files
(wpt_corpus.tokens).

A text file is a Parquet file with one row per item taken:

    content   binary   the item's content as the depot gave it: a plain text's
                       or a piece's UTF-8 bytes, a conversation's JSON
    source    string   source id
    document  string   document id (<source id>/<path>)
    pool      string   the mixture pool it was drawn for ("held-out" for evaluation)
    pass      int32    which repetition of the pool this row belongs to

A file is also identified by its text hash, which covers only the rows'
content: a newer pyarrow may write different file bytes for the same rows,
and the text hash stays the same.
"""

import hashlib
import struct

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("content", pa.binary()),
    ("source", pa.string()),
    ("document", pa.string()),
    ("pool", pa.string()),
    ("pass", pa.int32()),
])
ROW_GROUP_ROWS = 1024


class TextHash:
    """sha256 over rows: each field length-prefixed."""

    def __init__(self):
        self._h = hashlib.sha256()

    def add(self, content: bytes, source: str, document: str, pool: str, pass_: int):
        for data in (content, source.encode(), document.encode(), pool.encode()):
            self._h.update(struct.pack("<Q", len(data)) + data)
        self._h.update(struct.pack("<i", pass_))

    def hexdigest(self) -> str:
        return self._h.hexdigest()


def write_texts(path, rows) -> str:
    """Write rows, (content, source, document, pool, pass) tuples, to path, a path or a binary file. Returns the
    text hash."""
    digest = TextHash()
    columns = {name: [] for name in SCHEMA.names}
    for row in rows:
        digest.add(*row)
        for name, value in zip(SCHEMA.names, row):
            columns[name].append(value)
    pq.write_table(pa.table(columns, schema=SCHEMA), path, compression="zstd", row_group_size=ROW_GROUP_ROWS)
    return digest.hexdigest()


def read_texts(path):
    """Yield (content, source, document, pool, pass), in order."""
    file = pq.ParquetFile(path)
    for i in range(file.num_row_groups):
        group = file.read_row_group(i)
        columns = [group.column(name).to_pylist() for name in SCHEMA.names]
        yield from zip(*columns)


def text_hash(path) -> str:
    """The text hash of a text file's rows."""
    digest = TextHash()
    for row in read_texts(path):
        digest.add(*row)
    return digest.hexdigest()
