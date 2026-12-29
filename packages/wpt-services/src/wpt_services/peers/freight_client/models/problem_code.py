from enum import StrEnum


class ProblemCode(StrEnum):
    BUSY = "busy"
    ENDED = "ended"
    INCOMPATIBLE = "incompatible"
    INTERNAL = "internal"
    INVALID = "invalid"
    NOT_FOUND = "not_found"
    QUEUE_FULL = "queue_full"
    REFUSED = "refused"
    TOO_LARGE = "too_large"
    UNAUTHORIZED = "unauthorized"
    UNAVAILABLE = "unavailable"

    def __str__(self) -> str:
        return str(self.value)
