from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

T = TypeVar("T", bound="About")


@_attrs_define
class About:
    """
    Attributes:
        name (str): What the ids of its texts begin with
        maintainer (str):
        takedown_contact (str):
        upstream (None | str): The address of the depot it follows
        format_ (int):
        revision (int):
        change (int):
    """

    name: str
    maintainer: str
    takedown_contact: str
    upstream: None | str
    format_: int
    revision: int
    change: int
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        name = self.name

        maintainer = self.maintainer

        takedown_contact = self.takedown_contact

        upstream: None | str
        upstream = self.upstream

        format_ = self.format_

        revision = self.revision

        change = self.change

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "name": name,
                "maintainer": maintainer,
                "takedown_contact": takedown_contact,
                "upstream": upstream,
                "format": format_,
                "revision": revision,
                "change": change,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        name = d.pop("name")

        maintainer = d.pop("maintainer")

        takedown_contact = d.pop("takedown_contact")

        def _parse_upstream(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        upstream = _parse_upstream(d.pop("upstream"))

        format_ = d.pop("format")

        revision = d.pop("revision")

        change = d.pop("change")

        about = cls(
            name=name,
            maintainer=maintainer,
            takedown_contact=takedown_contact,
            upstream=upstream,
            format_=format_,
            revision=revision,
            change=change,
        )

        about.additional_properties = d
        return about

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
