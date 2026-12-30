from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.job_state import JobState
from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.delivery import Delivery
    from ..models.shown_request import ShownRequest


T = TypeVar("T", bound="Job")


@_attrs_define
class Job:
    """
    Attributes:
        id (str):
        key (str):
        request (ShownRequest): The request, its snapshot resolved and its code named by its hash
        state (JobState): `refused` is a request that cannot be met as it is, `failed` a job that ran and did not end
            well
        answer (Delivery | None): Once `done`, the delivery's note
        problem (None | str): Why it ended without a delivery
        created (float): Seconds since 1970, in UTC, as are the two below
        started (float | None):
        ended (float | None):
        restarts (int): How many times it was cut short and resumed
        waiting (None | str | Unset): Why a job that began waits in the queue again: what the depot or the dock did not
            answer, a full disk, a
            freight that was stopped. Null for a job that never ran, or that is not queued.
    """

    id: str
    key: str
    request: ShownRequest
    state: JobState
    answer: Delivery | None
    problem: None | str
    created: float
    started: float | None
    ended: float | None
    restarts: int
    waiting: None | str | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from ..models.delivery import Delivery

        id = self.id

        key = self.key

        request = self.request.to_dict()

        state = self.state.value

        answer: dict[str, Any] | None
        if isinstance(self.answer, Delivery):
            answer = self.answer.to_dict()
        else:
            answer = self.answer

        problem: None | str
        problem = self.problem

        created = self.created

        started: float | None
        started = self.started

        ended: float | None
        ended = self.ended

        restarts = self.restarts

        waiting: None | str | Unset
        if isinstance(self.waiting, Unset):
            waiting = UNSET
        else:
            waiting = self.waiting

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "id": id,
                "key": key,
                "request": request,
                "state": state,
                "answer": answer,
                "problem": problem,
                "created": created,
                "started": started,
                "ended": ended,
                "restarts": restarts,
            }
        )
        if waiting is not UNSET:
            field_dict["waiting"] = waiting

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.delivery import Delivery
        from ..models.shown_request import ShownRequest

        d = dict(src_dict)
        id = d.pop("id")

        key = d.pop("key")

        request = ShownRequest.from_dict(d.pop("request"))

        state = JobState(d.pop("state"))

        def _parse_answer(data: object) -> Delivery | None:
            if data is None:
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                answer_type_0 = Delivery.from_dict(data)

                return answer_type_0
            except TypeError, ValueError, AttributeError, KeyError:
                pass
            return cast(Delivery | None, data)

        answer = _parse_answer(d.pop("answer"))

        def _parse_problem(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        problem = _parse_problem(d.pop("problem"))

        created = d.pop("created")

        def _parse_started(data: object) -> float | None:
            if data is None:
                return data
            return cast(float | None, data)

        started = _parse_started(d.pop("started"))

        def _parse_ended(data: object) -> float | None:
            if data is None:
                return data
            return cast(float | None, data)

        ended = _parse_ended(d.pop("ended"))

        restarts = d.pop("restarts")

        def _parse_waiting(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        waiting = _parse_waiting(d.pop("waiting", UNSET))

        job = cls(
            id=id,
            key=key,
            request=request,
            state=state,
            answer=answer,
            problem=problem,
            created=created,
            started=started,
            ended=ended,
            restarts=restarts,
            waiting=waiting,
        )

        job.additional_properties = d
        return job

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
