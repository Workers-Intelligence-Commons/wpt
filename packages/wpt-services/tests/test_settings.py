"""What the settings naming the services take and refuse."""

import pytest

from wpt_services import dock, freight
from wpt_services.errors import DockSettingError, FreightSettingError


@pytest.mark.parametrize("value, says", [
    ("file:///home/someone/dock", ["DOCK_STORE=file:///home/someone/dock", "dock serve", "DOCK=http://127.0.0.1:8001",
                                   "DOCK_TOKEN"]),
    ("s3://bucket/prefix", ["DOCK_STORE=s3://bucket/prefix", "DOCK_STORE_ACCESS_KEY_ID", "dock serve"]),
    ("/home/someone/dock", ["dock serve", "DOCK=http://127.0.0.1:8001"]),
])
def test_a_dock_named_by_its_folder_or_bucket_is_refused_with_how_to_start_it_there(tmp_path, value, says):
    with pytest.raises(DockSettingError) as refused:
        dock.url(tmp_path / ".env", {"DOCK": value})
    assert all(one in str(refused.value) for one in says)


@pytest.mark.parametrize("value", ["s3://name:hidden@bucket/prefix", "https://name:hidden@dock.example",
                                   "https://dock.example?token=hidden"])
def test_a_refused_value_that_may_hold_a_password_is_never_repeated(tmp_path, value):
    with pytest.raises(DockSettingError) as refused:
        dock.url(tmp_path / ".env", {"DOCK": value})
    assert "hidden" not in str(refused.value)


def test_a_freight_that_was_only_a_folder_is_told_how_to_serve_it(tmp_path):
    (tmp_path / ".env").write_text("FREIGHT_HOME=/home/someone/freight\n")
    with pytest.raises(FreightSettingError, match="freight serve.*FREIGHT_HOME.*FREIGHT=http://127.0.0.1:8002"):
        freight.url(tmp_path / ".env", {})


def test_an_address_comes_from_the_environment_before_the_env_file_and_loses_its_last_slash(tmp_path):
    (tmp_path / ".env").write_text("DOCK=http://127.0.0.1:1\n")
    assert dock.url(tmp_path / ".env", {}) == "http://127.0.0.1:1"
    assert dock.url(tmp_path / ".env", {"DOCK": "https://dock.example/"}) == "https://dock.example"
