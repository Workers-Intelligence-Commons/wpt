from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

from attrs import define as _attrs_define

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.code import Code
    from ..models.named_snapshot import NamedSnapshot
    from ..models.origin import Origin
    from ..models.request_inputs import RequestInputs
    from ..models.request_settings import RequestSettings


T = TypeVar("T", bound="Request")


@_attrs_define
class Request:
    """
    Attributes:
        depot (str): The public address of the depot to read. It must be the one this freight reads.
        code (Code):
        snapshot (NamedSnapshot | None | Unset): The snapshot to read. Null or absent, the last the depot made. By its
            `name` and `owner` alone, the freight
            finds its `change` and `digest`. With all four, the freight checks them.
        settings (RequestSettings | Unset): What the code reads, and the freight never does
        inputs (RequestInputs | Unset): Earlier deliveries the code reads, each by its key, under a name the code uses
        origin (Origin | Unset): The checkout the request was sent from
    """

    depot: str
    code: Code
    snapshot: NamedSnapshot | None | Unset = UNSET
    settings: RequestSettings | Unset = UNSET
    inputs: RequestInputs | Unset = UNSET
    origin: Origin | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        from ..models.named_snapshot import NamedSnapshot

        depot = self.depot

        code = self.code.to_dict()

        snapshot: dict[str, Any] | None | Unset
        if isinstance(self.snapshot, Unset):
            snapshot = UNSET
        elif isinstance(self.snapshot, NamedSnapshot):
            snapshot = self.snapshot.to_dict()
        else:
            snapshot = self.snapshot

        settings: dict[str, Any] | Unset = UNSET
        if not isinstance(self.settings, Unset):
            settings = self.settings.to_dict()

        inputs: dict[str, Any] | Unset = UNSET
        if not isinstance(self.inputs, Unset):
            inputs = self.inputs.to_dict()

        origin: dict[str, Any] | Unset = UNSET
        if not isinstance(self.origin, Unset):
            origin = self.origin.to_dict()

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "depot": depot,
                "code": code,
            }
        )
        if snapshot is not UNSET:
            field_dict["snapshot"] = snapshot
        if settings is not UNSET:
            field_dict["settings"] = settings
        if inputs is not UNSET:
            field_dict["inputs"] = inputs
        if origin is not UNSET:
            field_dict["origin"] = origin

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.code import Code
        from ..models.named_snapshot import NamedSnapshot
        from ..models.origin import Origin
        from ..models.request_inputs import RequestInputs
        from ..models.request_settings import RequestSettings

        d = dict(src_dict)
        depot = d.pop("depot")

        code = Code.from_dict(d.pop("code"))

        def _parse_snapshot(data: object) -> NamedSnapshot | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                snapshot_type_0 = NamedSnapshot.from_dict(data)

                return snapshot_type_0
            except TypeError, ValueError, AttributeError, KeyError:
                pass
            return cast(NamedSnapshot | None | Unset, data)

        snapshot = _parse_snapshot(d.pop("snapshot", UNSET))

        _settings = d.pop("settings", UNSET)
        settings: RequestSettings | Unset
        if isinstance(_settings, Unset):
            settings = UNSET
        else:
            settings = RequestSettings.from_dict(_settings)

        _inputs = d.pop("inputs", UNSET)
        inputs: RequestInputs | Unset
        if isinstance(_inputs, Unset):
            inputs = UNSET
        else:
            inputs = RequestInputs.from_dict(_inputs)

        _origin = d.pop("origin", UNSET)
        origin: Origin | Unset
        if isinstance(_origin, Unset):
            origin = UNSET
        else:
            origin = Origin.from_dict(_origin)

        request = cls(
            depot=depot,
            code=code,
            snapshot=snapshot,
            settings=settings,
            inputs=inputs,
            origin=origin,
        )

        return request
