from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.delivered_file import DeliveredFile
    from ..models.delivery_erasures_item import DeliveryErasuresItem
    from ..models.delivery_inputs import DeliveryInputs
    from ..models.delivery_reads import DeliveryReads
    from ..models.delivery_snapshot import DeliverySnapshot
    from ..models.origin import Origin
    from ..models.shown_request import ShownRequest


T = TypeVar("T", bound="Delivery")


@_attrs_define
class Delivery:
    """A delivery's note. One made before the freight kept a read log has no `reads`.

    Attributes:
        key (str):
        id (str):
        request (ShownRequest): The request, its snapshot resolved and its code named by its hash
        snapshot (DeliverySnapshot):
        inputs (DeliveryInputs):
        result (Any): What the code answered when it ended
        files (list[DeliveredFile]):
        made_at (str):
        format_ (int):
        depot (str | Unset):
        origin (Origin | Unset): The checkout the request was sent from
        code (DeliveredFile | Unset):
        reads (DeliveryReads | Unset):
        erasures (list[DeliveryErasuresItem] | Unset): The erasures that reached it. Its files are deleted once there is
            one.
        check (str | Unset):
    """

    key: str
    id: str
    request: ShownRequest
    snapshot: DeliverySnapshot
    inputs: DeliveryInputs
    result: Any
    files: list[DeliveredFile]
    made_at: str
    format_: int
    depot: str | Unset = UNSET
    origin: Origin | Unset = UNSET
    code: DeliveredFile | Unset = UNSET
    reads: DeliveryReads | Unset = UNSET
    erasures: list[DeliveryErasuresItem] | Unset = UNSET
    check: str | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        key = self.key

        id = self.id

        request = self.request.to_dict()

        snapshot = self.snapshot.to_dict()

        inputs = self.inputs.to_dict()

        result = self.result

        files = []
        for files_item_data in self.files:
            files_item = files_item_data.to_dict()
            files.append(files_item)

        made_at = self.made_at

        format_ = self.format_

        depot = self.depot

        origin: dict[str, Any] | Unset = UNSET
        if not isinstance(self.origin, Unset):
            origin = self.origin.to_dict()

        code: dict[str, Any] | Unset = UNSET
        if not isinstance(self.code, Unset):
            code = self.code.to_dict()

        reads: dict[str, Any] | Unset = UNSET
        if not isinstance(self.reads, Unset):
            reads = self.reads.to_dict()

        erasures: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.erasures, Unset):
            erasures = []
            for erasures_item_data in self.erasures:
                erasures_item = erasures_item_data.to_dict()
                erasures.append(erasures_item)

        check = self.check

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "key": key,
                "id": id,
                "request": request,
                "snapshot": snapshot,
                "inputs": inputs,
                "result": result,
                "files": files,
                "made_at": made_at,
                "format": format_,
            }
        )
        if depot is not UNSET:
            field_dict["depot"] = depot
        if origin is not UNSET:
            field_dict["origin"] = origin
        if code is not UNSET:
            field_dict["code"] = code
        if reads is not UNSET:
            field_dict["reads"] = reads
        if erasures is not UNSET:
            field_dict["erasures"] = erasures
        if check is not UNSET:
            field_dict["check"] = check

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.delivered_file import DeliveredFile
        from ..models.delivery_erasures_item import DeliveryErasuresItem
        from ..models.delivery_inputs import DeliveryInputs
        from ..models.delivery_reads import DeliveryReads
        from ..models.delivery_snapshot import DeliverySnapshot
        from ..models.origin import Origin
        from ..models.shown_request import ShownRequest

        d = dict(src_dict)
        key = d.pop("key")

        id = d.pop("id")

        request = ShownRequest.from_dict(d.pop("request"))

        snapshot = DeliverySnapshot.from_dict(d.pop("snapshot"))

        inputs = DeliveryInputs.from_dict(d.pop("inputs"))

        result = d.pop("result")

        files = []
        _files = d.pop("files")
        for files_item_data in _files:
            files_item = DeliveredFile.from_dict(files_item_data)

            files.append(files_item)

        made_at = d.pop("made_at")

        format_ = d.pop("format")

        depot = d.pop("depot", UNSET)

        _origin = d.pop("origin", UNSET)
        origin: Origin | Unset
        if isinstance(_origin, Unset):
            origin = UNSET
        else:
            origin = Origin.from_dict(_origin)

        _code = d.pop("code", UNSET)
        code: DeliveredFile | Unset
        if isinstance(_code, Unset):
            code = UNSET
        else:
            code = DeliveredFile.from_dict(_code)

        _reads = d.pop("reads", UNSET)
        reads: DeliveryReads | Unset
        if isinstance(_reads, Unset):
            reads = UNSET
        else:
            reads = DeliveryReads.from_dict(_reads)

        _erasures = d.pop("erasures", UNSET)
        erasures: list[DeliveryErasuresItem] | Unset = UNSET
        if _erasures is not UNSET:
            erasures = []
            for erasures_item_data in _erasures:
                erasures_item = DeliveryErasuresItem.from_dict(erasures_item_data)

                erasures.append(erasures_item)

        check = d.pop("check", UNSET)

        delivery = cls(
            key=key,
            id=id,
            request=request,
            snapshot=snapshot,
            inputs=inputs,
            result=result,
            files=files,
            made_at=made_at,
            format_=format_,
            depot=depot,
            origin=origin,
            code=code,
            reads=reads,
            erasures=erasures,
            check=check,
        )

        delivery.additional_properties = d
        return delivery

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
