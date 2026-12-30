from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

if TYPE_CHECKING:
    from ..models.delivery import Delivery
    from ..models.earlier_delivery import EarlierDelivery


T = TypeVar("T", bound="ListDeliveriesResponse200")


@_attrs_define
class ListDeliveriesResponse200:
    """
    Attributes:
        deliveries (list[Delivery | EarlierDelivery]):
        after (None | str): What the next page asks after. Null on the last one.
    """

    deliveries: list[Delivery | EarlierDelivery]
    after: None | str
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from ..models.delivery import Delivery

        deliveries = []
        for deliveries_item_data in self.deliveries:
            deliveries_item: dict[str, Any]
            if isinstance(deliveries_item_data, Delivery):
                deliveries_item = deliveries_item_data.to_dict()
            else:
                deliveries_item = deliveries_item_data.to_dict()

            deliveries.append(deliveries_item)

        after: None | str
        after = self.after

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "deliveries": deliveries,
                "after": after,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.delivery import Delivery
        from ..models.earlier_delivery import EarlierDelivery

        d = dict(src_dict)
        deliveries = []
        _deliveries = d.pop("deliveries")
        for deliveries_item_data in _deliveries:

            def _parse_deliveries_item(data: object) -> Delivery | EarlierDelivery:
                try:
                    if not isinstance(data, dict):
                        raise TypeError()
                    componentsschemas_held_delivery_type_0 = Delivery.from_dict(data)

                    return componentsschemas_held_delivery_type_0
                except TypeError, ValueError, AttributeError, KeyError:
                    pass
                if not isinstance(data, dict):
                    raise TypeError()
                componentsschemas_held_delivery_type_1 = EarlierDelivery.from_dict(data)

                return componentsschemas_held_delivery_type_1

            deliveries_item = _parse_deliveries_item(deliveries_item_data)

            deliveries.append(deliveries_item)

        def _parse_after(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        after = _parse_after(d.pop("after"))

        list_deliveries_response_200 = cls(
            deliveries=deliveries,
            after=after,
        )

        list_deliveries_response_200.additional_properties = d
        return list_deliveries_response_200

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
