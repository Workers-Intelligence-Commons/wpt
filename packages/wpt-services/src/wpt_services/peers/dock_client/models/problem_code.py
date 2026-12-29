from enum import StrEnum


class ProblemCode(StrEnum):
    BUSY = "busy"
    CORRUPT = "corrupt"
    DIGEST_MISMATCH = "digest_mismatch"
    FILE_TOO_LARGE = "file_too_large"
    HEADERS_TOO_LARGE = "headers_too_large"
    INTERNAL = "internal"
    INVALID = "invalid"
    MIXED_RECORD = "mixed_record"
    NOT_FOUND = "not_found"
    OUT_OF_SEQUENCE = "out_of_sequence"
    RANGE_NOT_SATISFIABLE = "range_not_satisfiable"
    RECORD_TOO_LARGE = "record_too_large"
    UNAUTHORIZED = "unauthorized"
    UNAVAILABLE = "unavailable"

    def __str__(self) -> str:
        return str(self.value)
