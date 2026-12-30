from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.read_flags_item import ReadFlagsItem

T = TypeVar("T", bound="Read")


@_attrs_define
class Read:
    """
    Attributes:
        depot (str):
        id (str):
        revision (int):
        flags (list[ReadFlagsItem]):
        credited (bool): Whether the code read its content, so its authors are credited
    """

    depot: str
    id: str
    revision: int
    flags: list[ReadFlagsItem]
    credited: bool
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        depot = self.depot

        id = self.id

        revision = self.revision

        flags = []
        for flags_item_data in self.flags:
            flags_item = flags_item_data.value
            flags.append(flags_item)

        credited = self.credited

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "depot": depot,
                "id": id,
                "revision": revision,
                "flags": flags,
                "credited": credited,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        depot = d.pop("depot")

        id = d.pop("id")

        revision = d.pop("revision")

        flags = []
        _flags = d.pop("flags")
        for flags_item_data in _flags:
            flags_item = ReadFlagsItem(flags_item_data)

            flags.append(flags_item)

        credited = d.pop("credited")

        read = cls(
            depot=depot,
            id=id,
            revision=revision,
            flags=flags,
            credited=credited,
        )

        read.additional_properties = d
        return read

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
