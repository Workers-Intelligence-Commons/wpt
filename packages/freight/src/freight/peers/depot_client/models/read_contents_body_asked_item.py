from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define

from ..types import UNSET, Unset

T = TypeVar("T", bound="ReadContentsBodyAskedItem")


@_attrs_define
class ReadContentsBodyAskedItem:
    """
    Attributes:
        id (str): The name of the depot that numbers the text, a hyphen and its number
        revision (int):
        piece (int | None | Unset): Null or absent for a whole text
    """

    id: str
    revision: int
    piece: int | None | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        id = self.id

        revision = self.revision

        piece: int | None | Unset
        if isinstance(self.piece, Unset):
            piece = UNSET
        else:
            piece = self.piece

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "id": id,
                "revision": revision,
            }
        )
        if piece is not UNSET:
            field_dict["piece"] = piece

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        id = d.pop("id")

        revision = d.pop("revision")

        def _parse_piece(data: object) -> int | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(int | None | Unset, data)

        piece = _parse_piece(d.pop("piece", UNSET))

        read_contents_body_asked_item = cls(
            id=id,
            revision=revision,
            piece=piece,
        )

        return read_contents_body_asked_item
