from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.snapshot_origin_type_0 import SnapshotOriginType0
    from ..models.snapshot_summary import SnapshotSummary


T = TypeVar("T", bound="Snapshot")


@_attrs_define
class Snapshot:
    """
    Attributes:
        id (str):
        owner (str): The name of the depot that made it
        name (str):
        change (int):
        at_change (int): The change number it reads
        made_at (str):
        origin (None | SnapshotOriginType0): How it was made
        note (None | str):
        texts (int):
        characters (int):
        bytes_ (int):
        digest (str): The SHA-256 of what it holds
        summary (SnapshotSummary): Texts, characters and bytes by kind, tag and license, and texts by owner
    """

    id: str
    owner: str
    name: str
    change: int
    at_change: int
    made_at: str
    origin: None | SnapshotOriginType0
    note: None | str
    texts: int
    characters: int
    bytes_: int
    digest: str
    summary: SnapshotSummary
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from ..models.snapshot_origin_type_0 import SnapshotOriginType0

        id = self.id

        owner = self.owner

        name = self.name

        change = self.change

        at_change = self.at_change

        made_at = self.made_at

        origin: dict[str, Any] | None
        if isinstance(self.origin, SnapshotOriginType0):
            origin = self.origin.to_dict()
        else:
            origin = self.origin

        note: None | str
        note = self.note

        texts = self.texts

        characters = self.characters

        bytes_ = self.bytes_

        digest = self.digest

        summary = self.summary.to_dict()

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "id": id,
                "owner": owner,
                "name": name,
                "change": change,
                "at_change": at_change,
                "made_at": made_at,
                "origin": origin,
                "note": note,
                "texts": texts,
                "characters": characters,
                "bytes": bytes_,
                "digest": digest,
                "summary": summary,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.snapshot_origin_type_0 import SnapshotOriginType0
        from ..models.snapshot_summary import SnapshotSummary

        d = dict(src_dict)
        id = d.pop("id")

        owner = d.pop("owner")

        name = d.pop("name")

        change = d.pop("change")

        at_change = d.pop("at_change")

        made_at = d.pop("made_at")

        def _parse_origin(data: object) -> None | SnapshotOriginType0:
            if data is None:
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                origin_type_0 = SnapshotOriginType0.from_dict(data)

                return origin_type_0
            except TypeError, ValueError, AttributeError, KeyError:
                pass
            return cast(None | SnapshotOriginType0, data)

        origin = _parse_origin(d.pop("origin"))

        def _parse_note(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        note = _parse_note(d.pop("note"))

        texts = d.pop("texts")

        characters = d.pop("characters")

        bytes_ = d.pop("bytes")

        digest = d.pop("digest")

        summary = SnapshotSummary.from_dict(d.pop("summary"))

        snapshot = cls(
            id=id,
            owner=owner,
            name=name,
            change=change,
            at_change=at_change,
            made_at=made_at,
            origin=origin,
            note=note,
            texts=texts,
            characters=characters,
            bytes_=bytes_,
            digest=digest,
            summary=summary,
        )

        snapshot.additional_properties = d
        return snapshot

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
