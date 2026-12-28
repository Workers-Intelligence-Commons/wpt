from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.earlier_delivery_files_item import EarlierDeliveryFilesItem
    from ..models.earlier_delivery_snapshot import EarlierDeliverySnapshot


T = TypeVar("T", bound="EarlierDelivery")


@_attrs_define
class EarlierDelivery:
    """The note of a delivery made before the freight kept a read log. It has no `reads`, it may lack anything not
    named here, and no request may read it as an input.

        Attributes:
            key (str):
            id (str):
            snapshot (EarlierDeliverySnapshot):
            files (list[EarlierDeliveryFilesItem]):
            made_at (str):
    """

    key: str
    id: str
    snapshot: EarlierDeliverySnapshot
    files: list[EarlierDeliveryFilesItem]
    made_at: str
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        key = self.key

        id = self.id

        snapshot = self.snapshot.to_dict()

        files = []
        for files_item_data in self.files:
            files_item = files_item_data.to_dict()
            files.append(files_item)

        made_at = self.made_at

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "key": key,
                "id": id,
                "snapshot": snapshot,
                "files": files,
                "made_at": made_at,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.earlier_delivery_files_item import EarlierDeliveryFilesItem
        from ..models.earlier_delivery_snapshot import EarlierDeliverySnapshot

        d = dict(src_dict)
        key = d.pop("key")

        id = d.pop("id")

        snapshot = EarlierDeliverySnapshot.from_dict(d.pop("snapshot"))

        files = []
        _files = d.pop("files")
        for files_item_data in _files:
            files_item = EarlierDeliveryFilesItem.from_dict(files_item_data)

            files.append(files_item)

        made_at = d.pop("made_at")

        earlier_delivery = cls(
            key=key,
            id=id,
            snapshot=snapshot,
            files=files,
            made_at=made_at,
        )

        earlier_delivery.additional_properties = d
        return earlier_delivery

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
