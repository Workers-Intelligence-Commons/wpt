from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar

from attrs import define as _attrs_define

T = TypeVar("T", bound="FindQuotedTextsBodyAskedItem")


@_attrs_define
class FindQuotedTextsBodyAskedItem:
    """
    Attributes:
        id (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
    """

    id: str
    revision: int

    def to_dict(self) -> dict[str, Any]:
        id = self.id

        revision = self.revision

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "id": id,
                "revision": revision,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        id = d.pop("id")

        revision = d.pop("revision")

        find_quoted_texts_body_asked_item = cls(
            id=id,
            revision=revision,
        )

        return find_quoted_texts_body_asked_item
