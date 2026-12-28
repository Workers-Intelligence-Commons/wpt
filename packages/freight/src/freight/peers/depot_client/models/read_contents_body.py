from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define

if TYPE_CHECKING:
    from ..models.read_contents_body_asked_item import ReadContentsBodyAskedItem


T = TypeVar("T", bound="ReadContentsBody")


@_attrs_define
class ReadContentsBody:
    """
    Attributes:
        asked (list[ReadContentsBodyAskedItem]):
    """

    asked: list[ReadContentsBodyAskedItem]

    def to_dict(self) -> dict[str, Any]:
        asked = []
        for asked_item_data in self.asked:
            asked_item = asked_item_data.to_dict()
            asked.append(asked_item)

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "asked": asked,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.read_contents_body_asked_item import ReadContentsBodyAskedItem

        d = dict(src_dict)
        asked = []
        _asked = d.pop("asked")
        for asked_item_data in _asked:
            asked_item = ReadContentsBodyAskedItem.from_dict(asked_item_data)

            asked.append(asked_item)

        read_contents_body = cls(
            asked=asked,
        )

        return read_contents_body
