from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define

from ..types import UNSET, Unset

T = TypeVar("T", bound="ReadListingBody")


@_attrs_define
class ReadListingBody:
    """
    Attributes:
        after (list[int | str] | None | Unset): Where to go on from. Absent or null, from the start.
        limit (int | Unset):  Default: 4096.
    """

    after: list[int | str] | None | Unset = UNSET
    limit: int | Unset = 4096

    def to_dict(self) -> dict[str, Any]:
        after: list[int | str] | None | Unset
        if isinstance(self.after, Unset):
            after = UNSET
        elif isinstance(self.after, list):
            after = []
            for componentsschemas_place_item_data in self.after:
                componentsschemas_place_item: int | str
                componentsschemas_place_item = componentsschemas_place_item_data
                after.append(componentsschemas_place_item)

        else:
            after = self.after

        limit = self.limit

        field_dict: dict[str, Any] = {}

        field_dict.update({})
        if after is not UNSET:
            field_dict["after"] = after
        if limit is not UNSET:
            field_dict["limit"] = limit

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)

        def _parse_after(data: object) -> list[int | str] | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, list):
                    raise TypeError()
                after_type_0 = []
                _after_type_0 = data
                for componentsschemas_place_item_data in _after_type_0:

                    def _parse_componentsschemas_place_item(data: object) -> int | str:
                        return cast(int | str, data)

                    componentsschemas_place_item = _parse_componentsschemas_place_item(
                        componentsschemas_place_item_data
                    )

                    after_type_0.append(componentsschemas_place_item)

                return after_type_0
            except TypeError, ValueError, AttributeError, KeyError:
                pass
            return cast(list[int | str] | None | Unset, data)

        after = _parse_after(d.pop("after", UNSET))

        limit = d.pop("limit", UNSET)

        read_listing_body = cls(
            after=after,
            limit=limit,
        )

        return read_listing_body
