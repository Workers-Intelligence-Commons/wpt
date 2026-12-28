from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar

from attrs import define as _attrs_define

from ..types import UNSET, Unset

T = TypeVar("T", bound="NamedSnapshot")


@_attrs_define
class NamedSnapshot:
    """
    Attributes:
        name (str):
        owner (str | Unset): The name of the depot that made it. By default, the depot asked.
        change (int | Unset):
        digest (str | Unset):
    """

    name: str
    owner: str | Unset = UNSET
    change: int | Unset = UNSET
    digest: str | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        name = self.name

        owner = self.owner

        change = self.change

        digest = self.digest

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "name": name,
            }
        )
        if owner is not UNSET:
            field_dict["owner"] = owner
        if change is not UNSET:
            field_dict["change"] = change
        if digest is not UNSET:
            field_dict["digest"] = digest

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        name = d.pop("name")

        owner = d.pop("owner", UNSET)

        change = d.pop("change", UNSET)

        digest = d.pop("digest", UNSET)

        named_snapshot = cls(
            name=name,
            owner=owner,
            change=change,
            digest=digest,
        )

        return named_snapshot
