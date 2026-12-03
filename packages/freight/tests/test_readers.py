"""How many readers the settings name (freight.readers.count)."""

import pytest

from freight import readers


def test_the_readers_are_as_many_as_the_setting_says_never_past_the_most(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no settings file of the checkout is read
    assert readers.count(12, {}) == readers.READERS and readers.count(2, {}) == 2
    assert readers.count(12, {"FREIGHT_READERS": "8"}) == 8 and readers.count(3, {"FREIGHT_READERS": "8"}) == 3
    for wrong in ("0", "two", "-1"):
        with pytest.raises(ValueError, match="FREIGHT_READERS"):
            readers.count(12, {"FREIGHT_READERS": wrong})
