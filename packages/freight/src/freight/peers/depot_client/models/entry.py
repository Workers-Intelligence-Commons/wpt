from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

T = TypeVar("T", bound="Entry")


@_attrs_define
class Entry:
    """
    Attributes:
        key (str): What the listing is sorted by, a signed 64-bit integer in decimal
        owner (str):
        number (int):
        id (str): The name of the depot that numbers the text, a hyphen and its number
        piece (int | None): Null for a whole text
        name (str): The text's id, or `<id>#<piece>` for a piece
        revision (int):
        kind (str):
        tags (list[str]):
        bytes_ (int): The content's length. A piece's is its share of its text's.
    """

    key: str
    owner: str
    number: int
    id: str
    piece: int | None
    name: str
    revision: int
    kind: str
    tags: list[str]
    bytes_: int
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        key = self.key

        owner = self.owner

        number = self.number

        id = self.id

        piece: int | None
        piece = self.piece

        name = self.name

        revision = self.revision

        kind = self.kind

        tags = self.tags

        bytes_ = self.bytes_

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "key": key,
                "owner": owner,
                "number": number,
                "id": id,
                "piece": piece,
                "name": name,
                "revision": revision,
                "kind": kind,
                "tags": tags,
                "bytes": bytes_,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        key = d.pop("key")

        owner = d.pop("owner")

        number = d.pop("number")

        id = d.pop("id")

        def _parse_piece(data: object) -> int | None:
            if data is None:
                return data
            return cast(int | None, data)

        piece = _parse_piece(d.pop("piece"))

        name = d.pop("name")

        revision = d.pop("revision")

        kind = d.pop("kind")

        tags = cast(list[str], d.pop("tags"))

        bytes_ = d.pop("bytes")

        entry = cls(
            key=key,
            owner=owner,
            number=number,
            id=id,
            piece=piece,
            name=name,
            revision=revision,
            kind=kind,
            tags=tags,
            bytes_=bytes_,
        )

        entry.additional_properties = d
        return entry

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
