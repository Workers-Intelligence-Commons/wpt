from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

T = TypeVar("T", bound="Credits")


@_attrs_define
class Credits:
    """
    Attributes:
        kind (str):
        title (None | str):
        authors (list[str] | None):
        address (None | str):
        licenses (list[str]):
        tags (list[str]): The text's tags now
        notice (None | str): The id of its notice
        scores (Any): The scores it was given, each with the content version it was made from
    """

    kind: str
    title: None | str
    authors: list[str] | None
    address: None | str
    licenses: list[str]
    tags: list[str]
    notice: None | str
    scores: Any
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        kind = self.kind

        title: None | str
        title = self.title

        authors: list[str] | None
        if isinstance(self.authors, list):
            authors = self.authors

        else:
            authors = self.authors

        address: None | str
        address = self.address

        licenses = self.licenses

        tags = self.tags

        notice: None | str
        notice = self.notice

        scores = self.scores

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "kind": kind,
                "title": title,
                "authors": authors,
                "address": address,
                "licenses": licenses,
                "tags": tags,
                "notice": notice,
                "scores": scores,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)
        kind = d.pop("kind")

        def _parse_title(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        title = _parse_title(d.pop("title"))

        def _parse_authors(data: object) -> list[str] | None:
            if data is None:
                return data
            try:
                if not isinstance(data, list):
                    raise TypeError()
                authors_type_0 = cast(list[str], data)

                return authors_type_0
            except TypeError, ValueError, AttributeError, KeyError:
                pass
            return cast(list[str] | None, data)

        authors = _parse_authors(d.pop("authors"))

        def _parse_address(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        address = _parse_address(d.pop("address"))

        licenses = cast(list[str], d.pop("licenses"))

        tags = cast(list[str], d.pop("tags"))

        def _parse_notice(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        notice = _parse_notice(d.pop("notice"))

        scores = d.pop("scores")

        credits_ = cls(
            kind=kind,
            title=title,
            authors=authors,
            address=address,
            licenses=licenses,
            tags=tags,
            notice=notice,
            scores=scores,
        )

        credits_.additional_properties = d
        return credits_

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
