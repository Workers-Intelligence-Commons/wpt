from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.erasure import Erasure


T = TypeVar("T", bound="ListErasuresResponse200")


@_attrs_define
class ListErasuresResponse200:
    """
    Attributes:
        mark (int):
        erasures (list[Erasure]):
    """

    mark: int
    erasures: list[Erasure]
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        mark = self.mark

        erasures = []
        for erasures_item_data in self.erasures:
            erasures_item = erasures_item_data.to_dict()
            erasures.append(erasures_item)

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "mark": mark,
                "erasures": erasures,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.erasure import Erasure

        d = dict(src_dict)
        mark = d.pop("mark")

        erasures = []
        _erasures = d.pop("erasures")
        for erasures_item_data in _erasures:
            erasures_item = Erasure.from_dict(erasures_item_data)

            erasures.append(erasures_item)

        list_erasures_response_200 = cls(
            mark=mark,
            erasures=erasures,
        )

        list_erasures_response_200.additional_properties = d
        return list_erasures_response_200

    @property
    def additional_keys(self) -> list[str]:
        return list(self.additional_properties.keys())

    def __getitem__(self, key: str) -> Any:
        return self.additional_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.additional_properties[key] = value

    def __delitem__(self, key: str) -> None:
        del self.additional_properties[key]

    def __contains__(self, key: str) -> bool:
        return key in self.additional_properties
