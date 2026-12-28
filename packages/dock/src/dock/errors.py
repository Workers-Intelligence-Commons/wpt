"""The dock's failures. Each that a request can meet carries the code and the
status openapi.yaml gives it."""


class DockError(Exception):
    code, status = "internal", 500


class DockSettingError(DockError):
    """A setting is missing or cannot be used."""


class NoDockFolder(DockSettingError):
    """The folder the dock should keep its files in does not exist."""


class Invalid(DockError):
    code, status = "invalid", 400


class Unauthorized(DockError):
    code, status = "unauthorized", 401


class MissingFile(DockError):
    code, status = "not_found", 404


class MixedRecord(DockError):
    """A run's file is written whole or added to line by line, never both."""

    code, status = "mixed_record", 409


class OutOfSequence(DockError):
    code, status = "out_of_sequence", 409


class RangeNotSatisfiable(DockError):
    code, status = "range_not_satisfiable", 416

    def __init__(self, size):
        super().__init__(f"the range starts past the end: there are {size} bytes")
        self.size = size


class DigestMismatch(DockError):
    code, status = "digest_mismatch", 422


class CorruptFile(DockError):
    """A stored file no longer matches what was stored."""

    code, status = "corrupt", 500


class Unavailable(DockError):
    """What the dock keeps its files on does not answer, or refused."""

    code, status = "unavailable", 503
