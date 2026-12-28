from enum import StrEnum


class ProblemCode(StrEnum):
    BUSY = "busy"
    ENDED = "ended"
    INTERNAL = "internal"
    INVALID = "invalid"
    NOT_FOUND = "not_found"
    REFUSED = "refused"
    UNAUTHORIZED = "unauthorized"
    UNAVAILABLE = "unavailable"

    def __str__(self) -> str:
        return str(self.value)
