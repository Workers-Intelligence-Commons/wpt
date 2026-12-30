from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.resolved_snapshot import ResolvedSnapshot


T = TypeVar("T", bound="ResolveRequestResponse200")


@_attrs_define
class ResolveRequestResponse200:
    """
    Attributes:
        key (str):
        snapshot (ResolvedSnapshot):
    """

    key: str
    snapshot: ResolvedSnapshot
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        key = self.key

        snapshot = self.snapshot.to_dict()

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "key": key,
                "snapshot": snapshot,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.resolved_snapshot import ResolvedSnapshot

        d = dict(src_dict)
        key = d.pop("key")

        snapshot = ResolvedSnapshot.from_dict(d.pop("snapshot"))

        resolve_request_response_200 = cls(
            key=key,
            snapshot=snapshot,
        )

        resolve_request_response_200.additional_properties = d
        return resolve_request_response_200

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
