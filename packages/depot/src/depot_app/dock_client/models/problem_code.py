from enum import StrEnum


class ProblemCode(StrEnum):
    CORRUPT = "corrupt"
    DIGEST_MISMATCH = "digest_mismatch"
    INTERNAL = "internal"
    INVALID = "invalid"
    MIXED_RECORD = "mixed_record"
    NOT_FOUND = "not_found"
    OUT_OF_SEQUENCE = "out_of_sequence"
    RANGE_NOT_SATISFIABLE = "range_not_satisfiable"
    UNAUTHORIZED = "unauthorized"
    UNAVAILABLE = "unavailable"

    def __str__(self) -> str:
        return str(self.value)
