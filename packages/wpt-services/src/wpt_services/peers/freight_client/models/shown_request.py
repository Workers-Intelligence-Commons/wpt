from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.shown_request_code import ShownRequestCode
    from ..models.shown_request_inputs import ShownRequestInputs
    from ..models.shown_request_settings import ShownRequestSettings
    from ..models.shown_request_snapshot import ShownRequestSnapshot


T = TypeVar("T", bound="ShownRequest")


@_attrs_define
class ShownRequest:
    """The request, its snapshot resolved and its code named by its hash

    Attributes:
        depot (str):
        snapshot (ShownRequestSnapshot):
        code (ShownRequestCode):
        settings (ShownRequestSettings):
        inputs (ShownRequestInputs):
    """

    depot: str
    snapshot: ShownRequestSnapshot
    code: ShownRequestCode
    settings: ShownRequestSettings
    inputs: ShownRequestInputs
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        depot = self.depot

        snapshot = self.snapshot.to_dict()

        code = self.code.to_dict()

        settings = self.settings.to_dict()

        inputs = self.inputs.to_dict()

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "depot": depot,
                "snapshot": snapshot,
                "code": code,
                "settings": settings,
                "inputs": inputs,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.shown_request_code import ShownRequestCode
        from ..models.shown_request_inputs import ShownRequestInputs
        from ..models.shown_request_settings import ShownRequestSettings
        from ..models.shown_request_snapshot import ShownRequestSnapshot

        d = dict(src_dict)
        depot = d.pop("depot")

        snapshot = ShownRequestSnapshot.from_dict(d.pop("snapshot"))

        code = ShownRequestCode.from_dict(d.pop("code"))

        settings = ShownRequestSettings.from_dict(d.pop("settings"))

        inputs = ShownRequestInputs.from_dict(d.pop("inputs"))

        shown_request = cls(
            depot=depot,
            snapshot=snapshot,
            code=code,
            settings=settings,
            inputs=inputs,
        )

        shown_request.additional_properties = d
        return shown_request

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
