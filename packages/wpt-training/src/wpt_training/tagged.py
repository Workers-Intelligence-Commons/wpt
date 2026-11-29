"""Which texts of a corpus carry a tag: the corpus's texts table holds each
text's tags (wpt_corpus.encoding), in files, and a step that learns from
conversations or tasks picks the ones with its `tag` setting. Of a corpus
delivered in parts, only the rows of the parts training reads count (the
record's `trains_on`)."""

import pyarrow.parquet as pq


def tagged(record, dock, tag) -> set[tuple[str, str]]:
    """(depot address, text id) of every text of the corpus carrying tag."""
    found, trains_on = set(), record.get("trains_on")
    for file in record["tables"]["texts"]:
        table = pq.read_table(dock.path(file), columns=["depot", "id", "tags"] + (["part"] if trains_on else []))
        parts = table["part"].to_pylist() if trains_on else [None] * table.num_rows
        found |= {(depot, text) for depot, text, tags, part in zip(
            *(table[name].to_pylist() for name in ("depot", "id", "tags")), parts)
            if tag in tags and (not trains_on or part in trains_on)}
    return found
