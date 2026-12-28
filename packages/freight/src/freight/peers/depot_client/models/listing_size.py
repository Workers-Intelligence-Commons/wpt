from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

T = TypeVar("T", bound="ListingSize")


@_attrs_define
class ListingSize:
    """
    Attributes:
        entries (int):
        long_texts (int): The plain texts that come as pieces
        pieces (int): Their pieces in all
        piece_characters (int): The length past which a plain text comes as pieces
    """

    entries: int
    long_texts: int
    pieces: int
    piece_characters: int
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        entries = self.entries

        long_texts = self.long_texts

        pieces = self.pieces

        piece_characters = self.piece_characters

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "entries": entries,
                "long_texts": long_texts,
                "pieces": pieces,
                "piece_characters": piece_characters,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        entries = d.pop("entries")

        long_texts = d.pop("long_texts")

        pieces = d.pop("pieces")

        piece_characters = d.pop("piece_characters")

        listing_size = cls(
            entries=entries,
            long_texts=long_texts,
            pieces=pieces,
            piece_characters=piece_characters,
        )

        listing_size.additional_properties = d
        return listing_size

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
