"""What WPT makes of a freight's answers that a real one gives only rarely:
another version, a full queue, a request too large, the same work twice."""

import json

import pytest

import services
from scripted import healthy, problem
from wpt_services import dock as docks
from wpt_services import freight as api
from wpt_services.errors import Busy, FreightError, FreightUnavailable, FreightVersionError, Refused

WORKS = {"sandbox": True, "depot": True, "dock": True}


def asking(scripted, answer):
    """The address of a freight that answers a request for work with answer, and the paths it was asked."""
    asked = []

    def answers(method, path):
        asked.append((method, path))
        return healthy(state=WORKS) if path == "/v1/health" else answer
    return scripted(answers), asked


@pytest.mark.parametrize("status, code, kind, to_do", [
    (413, "too_large", Refused, "less"), (429, "queue_full", FreightError, "jobs have ended"),
    (502, "incompatible", FreightError, "runs the freight")])
def test_each_refusal_says_what_to_do_and_is_not_asked_again(scripted, status, code, kind, to_do):
    address, asked = asking(scripted, problem(status, code))
    with pytest.raises(kind, match=to_do) as refused:
        api.jobs(address)
    assert refused.value.code == code and len(asked) == 2  # its version, then once


def test_the_same_work_already_asked_for_is_said_at_once_and_never_waited_for(scripted):
    address, asked = asking(scripted, (409, {}, json.dumps({"code": "busy", "detail": "it runs", "job": "j1"}).encode()))
    with pytest.raises(Busy) as busy:
        api.jobs(address)
    assert busy.value.job == "j1" and len(asked) == 2


def test_a_freight_of_another_version_is_refused_and_one_whose_depot_is_says_so(scripted):
    with pytest.raises(FreightVersionError, match="0.3.0.*0.1.1"):
        api.ready(scripted(lambda method, path: healthy("0.3.0", WORKS)))
    with pytest.raises(FreightUnavailable, match="its depot .*version"):
        api.ready(scripted(lambda method, path: healthy(state={**WORKS, "depot": False})))


def test_one_damaged_note_leaves_the_other_deliveries_readable_and_is_said(dock, capsys):
    for key in ("a", "b"):
        docks.put_json(dock, f"deliveries/{key}/delivery.json", {"key": key, "made_at": "2026-12-28T00:00:00Z"})
    note = services.folder(dock) / "deliveries" / "a" / "delivery.json"
    note.write_text(note.read_text().replace("2026", "2025"))
    assert [one["key"] for one in api.deliveries_on(dock=dock)] == ["b"]
    assert "delivery a is left out" in capsys.readouterr().err
