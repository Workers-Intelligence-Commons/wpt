from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeVar, cast

from attrs import define as _attrs_define

from ..types import UNSET, Unset

T = TypeVar("T", bound="Origin")


@_attrs_define
class Origin:
    """The checkout the request was sent from

    Attributes:
        repository_commit (None | str | Unset):
        repository_dirty (bool | None | Unset): Whether it had uncommitted changes
    """

    repository_commit: None | str | Unset = UNSET
    repository_dirty: bool | None | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        repository_commit: None | str | Unset
        if isinstance(self.repository_commit, Unset):
            repository_commit = UNSET
        else:
            repository_commit = self.repository_commit

        repository_dirty: bool | None | Unset
        if isinstance(self.repository_dirty, Unset):
            repository_dirty = UNSET
        else:
            repository_dirty = self.repository_dirty

        field_dict: dict[str, Any] = {}

        field_dict.update({})
        if repository_commit is not UNSET:
            field_dict["repository_commit"] = repository_commit
        if repository_dirty is not UNSET:
            field_dict["repository_dirty"] = repository_dirty

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        d = dict(src_dict)

        def _parse_repository_commit(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        repository_commit = _parse_repository_commit(d.pop("repository_commit", UNSET))

        def _parse_repository_dirty(data: object) -> bool | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(bool | None | Unset, data)

        repository_dirty = _parse_repository_dirty(d.pop("repository_dirty", UNSET))

        origin = cls(
            repository_commit=repository_commit,
            repository_dirty=repository_dirty,
        )

        return origin
