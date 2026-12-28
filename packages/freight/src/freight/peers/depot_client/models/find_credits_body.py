from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define

if TYPE_CHECKING:
    from ..models.find_credits_body_asked_item import FindCreditsBodyAskedItem


T = TypeVar("T", bound="FindCreditsBody")


@_attrs_define
class FindCreditsBody:
    """
    Attributes:
        asked (list[FindCreditsBodyAskedItem]):
    """

    asked: list[FindCreditsBodyAskedItem]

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
        from ..models.find_credits_body_asked_item import FindCreditsBodyAskedItem

        d = dict(src_dict)
        asked = []
        _asked = d.pop("asked")
        for asked_item_data in _asked:
            asked_item = FindCreditsBodyAskedItem.from_dict(asked_item_data)

            asked.append(asked_item)

        find_credits_body = cls(
            asked=asked,
        )

        return find_credits_body
