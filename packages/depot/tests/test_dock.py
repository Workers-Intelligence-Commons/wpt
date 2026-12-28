"""How the depot asks the dock (depot_app.dock), against the stand-in dock."""

import hashlib
import io

import pytest
from stand_in_dock import TOKEN

from depot_app import dock as docks
from depot_app.dock import Dock, DockCorrupt, DockRefused, DockSettingError, DockUnreachable

DATA = b"a file of the depot\n" * 200_000  # several blocks


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """The .env file of a folder, written by settings(text), with no setting in the environment."""
    monkeypatch.delenv("DOCK", raising=False)
    monkeypatch.delenv("DOCK_TOKEN", raising=False)
    path = tmp_path / ".env"

    def write(text=""):
        path.write_text(text, encoding="utf-8")
        return path
    return write


def test_the_dock_and_its_token_come_from_the_settings(settings, dock_service, monkeypatch):
    monkeypatch.delenv("DOCK")
    monkeypatch.delenv("DOCK_TOKEN")
    named = docks.named(settings(f"DOCK={dock_service.url}/\nDOCK_TOKEN={TOKEN}\n"))

    assert named.put_json("backups/d/record.json", {"a": 1})["a"] == 1
    assert named.get_json("backups/d/record.json")["a"] == 1
    assert named.get_json("backups/none.json") is None


@pytest.mark.parametrize("old", ["file:///srv/dock", "s3://bucket/prefix", "/srv/dock", "localhost:8001"])
def test_a_dock_that_is_no_web_address_is_refused_with_what_to_set_now(settings, old):
    with pytest.raises(DockSettingError, match="web address.*http://127.0.0.1:8001"):
        docks.named(settings(f"DOCK={old}\n"))


def test_no_dock_set_is_refused_with_what_to_set(settings):
    with pytest.raises(DockSettingError, match="DOCK is not set"):
        docks.named(settings())


def test_a_write_the_dock_refuses_says_which_setting_to_change_and_never_shows_the_token(dock_service, tmp_path):
    (tmp_path / "file").write_bytes(DATA)

    with pytest.raises(DockRefused, match="DOCK_TOKEN") as refused:
        Dock(dock_service.url, "another-token").put_from("backups/d/file", tmp_path / "file")
    assert refused.value.code == "unauthorized" and "another-token" not in str(refused.value)
    assert dock_service.files == {}


def test_a_file_read_from_the_dock_is_whole_and_checked_or_not_there(dock_service, dock, tmp_path):
    (tmp_path / "file").write_bytes(DATA)
    stored = dock.put_from("backups/d/file", tmp_path / "file")
    assert stored["sha256"] == hashlib.sha256(DATA).hexdigest()
    target = tmp_path / "read"

    dock.fetch_into(stored, target)
    assert target.read_bytes() == DATA
    target.unlink()
    with pytest.raises(DockCorrupt):
        dock.fetch_into({**stored, "sha256": "0" * 64}, target)
    with pytest.raises(DockRefused):
        dock.fetch_into({**stored, "key": "backups/none"}, target)
    dock_service.cut = True
    with pytest.raises(DockUnreachable):
        dock.fetch_into(stored, target)
    assert sorted(one.name for one in tmp_path.iterdir()) == ["file"]  # nothing half read is left


def test_a_dock_that_does_not_answer_is_unreachable(dock_service, tmp_path):
    dock_service.close()

    with pytest.raises(DockUnreachable):
        Dock(dock_service.url, TOKEN).has_content("0" * 64)
    with pytest.raises(DockUnreachable):
        Dock(dock_service.url, TOKEN).read_content("0" * 64, io.BytesIO())
