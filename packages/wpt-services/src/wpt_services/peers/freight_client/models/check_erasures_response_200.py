from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..types import UNSET, Unset

T = TypeVar("T", bound="CheckErasuresResponse200")


@_attrs_define
class CheckErasuresResponse200:
    """
    Attributes:
        mark (int): How far the depot's erasures have been applied
        erasures (list[str]): Their ids
        reached (list[str]): The keys of the deliveries they reached
        unreadable (list[str] | Unset): The keys of the deliveries that may hold an erased text and whose note or read
            log cannot be read or changed
    """

    mark: int
    erasures: list[str]
    reached: list[str]
    unreadable: list[str] | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        mark = self.mark

        erasures = self.erasures

        reached = self.reached

        unreadable: list[str] | Unset = UNSET
        if not isinstance(self.unreadable, Unset):
            unreadable = self.unreadable

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "mark": mark,
                "erasures": erasures,
                "reached": reached,
            }
        )
        if unreadable is not UNSET:
            field_dict["unreadable"] = unreadable

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        mark = d.pop("mark")

        erasures = cast(list[str], d.pop("erasures"))

        reached = cast(list[str], d.pop("reached"))

        unreadable = cast(list[str], d.pop("unreadable", UNSET))

        check_erasures_response_200 = cls(
            mark=mark,
            erasures=erasures,
            reached=reached,
            unreadable=unreadable,
        )

        check_erasures_response_200.additional_properties = d
        return check_erasures_response_200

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
