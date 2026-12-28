"""The bytes of a JSON record as the dock stores it: its fields, and in `check`
the sha256 of the others."""

import hashlib
import json

from .errors import CorruptFile

CHECK = "check"


def _bytes(record: dict) -> bytes:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8", "surrogatepass")


def sealed(record: dict) -> tuple[dict, bytes]:
    """The record with its check, whatever check it came with, and its bytes."""
    record = {name: value for name, value in record.items() if name != CHECK}
    record[CHECK] = hashlib.sha256(_bytes(record)).hexdigest()
    return record, _bytes(record)


def opened(key: str, data: bytes) -> dict:
    """The record those bytes hold. CorruptFile when they are not one, or do
    not match its check."""
    try:
        record = json.loads(data)
        check = record.pop(CHECK)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise CorruptFile(f"{key} is not a record") from None
    if hashlib.sha256(_bytes(record)).hexdigest() != check:
        raise CorruptFile(f"{key} does not match its check")
    record[CHECK] = check
    return record
