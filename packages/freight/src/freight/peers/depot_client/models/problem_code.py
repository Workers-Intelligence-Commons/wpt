from enum import StrEnum


class ProblemCode(StrEnum):
    INTERNAL = "internal"
    INVALID = "invalid"
    NOT_FOUND = "not_found"
    REFUSED = "refused"
    UNAVAILABLE = "unavailable"

    def __str__(self) -> str:
        return str(self.value)
