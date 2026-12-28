from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.entry import Entry


T = TypeVar("T", bound="ReadListingResponse200")


@_attrs_define
class ReadListingResponse200:
    """
    Attributes:
        entries (list[Entry]):
        after (list[int | str] | None): Where the next page goes on from. Null once the listing ended.
    """

    entries: list[Entry]
    after: list[int | str] | None
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        entries = []
        for entries_item_data in self.entries:
            entries_item = entries_item_data.to_dict()
            entries.append(entries_item)

        after: list[int | str] | None
        if isinstance(self.after, list):
            after = []
            for componentsschemas_place_item_data in self.after:
                componentsschemas_place_item: int | str
                componentsschemas_place_item = componentsschemas_place_item_data
                after.append(componentsschemas_place_item)

        else:
            after = self.after

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "entries": entries,
                "after": after,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.entry import Entry

        d = dict(src_dict)
        entries = []
        _entries = d.pop("entries")
        for entries_item_data in _entries:
            entries_item = Entry.from_dict(entries_item_data)

            entries.append(entries_item)

        def _parse_after(data: object) -> list[int | str] | None:
            if data is None:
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
            return cast(list[int | str] | None, data)

        after = _parse_after(d.pop("after"))

        read_listing_response_200 = cls(
            entries=entries,
            after=after,
        )

        read_listing_response_200.additional_properties = d
        return read_listing_response_200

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
