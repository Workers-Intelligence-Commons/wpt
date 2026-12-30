from enum import StrEnum


class ReadFlagsItem(StrEnum):
    CONTENT = "content"
    CREDITS = "credits"
    HELD = "held"
    LISTED = "listed"
    PLACES = "places"
    QUOTES = "quotes"

    def __str__(self) -> str:
        return str(self.value)
