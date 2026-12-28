from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.selector import Selector


T = TypeVar("T", bound="FindMatchesBodyAskedItem")


@_attrs_define
class FindMatchesBodyAskedItem:
    """
    Attributes:
        id (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
        selectors (list[Selector]):
        pieced (bool | Unset): Whether to name the pieces a passage lies in Default: False.
    """

    id: str
    revision: int
    selectors: list[Selector]
    pieced: bool | Unset = False

    def to_dict(self) -> dict[str, Any]:
        id = self.id

        revision = self.revision

        selectors = []
        for selectors_item_data in self.selectors:
            selectors_item = selectors_item_data.to_dict()
            selectors.append(selectors_item)

        pieced = self.pieced

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "id": id,
                "revision": revision,
                "selectors": selectors,
            }
        )
        if pieced is not UNSET:
            field_dict["pieced"] = pieced

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.selector import Selector

        d = dict(src_dict)
        id = d.pop("id")

        revision = d.pop("revision")

        selectors = []
        _selectors = d.pop("selectors")
        for selectors_item_data in _selectors:
            selectors_item = Selector.from_dict(selectors_item_data)

            selectors.append(selectors_item)

        pieced = d.pop("pieced", UNSET)

        find_matches_body_asked_item = cls(
            id=id,
            revision=revision,
            selectors=selectors,
            pieced=pieced,
        )

        return find_matches_body_asked_item
