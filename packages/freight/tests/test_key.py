"""What the delivery key covers, worked out with no service at hand
(freight.api), and that it is the one the freight gave before it was a
service and before a request could name packages."""

import pytest

from freight import api

REQUEST = {"depot": "fox", "snapshot": {"name": "s1", "change": 10, "digest": "d" * 64},
           "code": {"files": {"walk.py": "def main():\n    pass  # é\n"}, "entry": "walk:main"},
           "settings": {"page": 7, "name": "é"}, "inputs": {"earlier": "e" * 64}}
WHEELS = [{"key": f"wheels/{name}.whl", "sha256": name * 64} for name in "ab"]


def test_the_key_of_a_request_is_the_one_it_always_had():
    # what freight.api.key gave for REQUEST at commit 376b857d69 of the repository WPT, the freight still a library
    assert api.key(REQUEST) == "cec028edbf0fb7af90f958b68c360cc802f48e80842d279406987bcc14fbdc9d"


def test_the_key_covers_the_code_settings_snapshot_and_inputs_and_never_the_origin():
    origin = {"repository_commit": "a" * 40, "repository_dirty": True}
    assert api.key({**REQUEST, "origin": origin}) == api.key(REQUEST)
    assert "origin" not in api.canonical({**REQUEST, "origin": origin})
    assert api.key({**REQUEST, "depot": "elsewhere", "snapshot": {**REQUEST["snapshot"], "name": "x"}}) == \
        api.key(REQUEST)
    others = [{**REQUEST, "settings": {"read": 1}}, {**REQUEST, "inputs": {"a": "k"}},
              {**REQUEST, "code": {**REQUEST["code"], "entry": "walk:other"}},
              {**REQUEST, "snapshot": {**REQUEST["snapshot"], "change": 0}}]
    assert len({api.key(REQUEST), *map(api.key, others)}) == 5
    for wrong in ({**REQUEST, "origin": "abc"}, {**REQUEST, "parts": []}, {**REQUEST, "settings": []},
                  {**REQUEST, "inputs": {"a": 1}}):
        with pytest.raises(api.Refused):
            api.key(wrong)
    with pytest.raises(api.Refused, match="resolved"):
        api.key({**REQUEST, "snapshot": {"name": "x"}})
    for wrong in ({"owner": "fox"}, {"name": "x", "change": 1}, {"name": "x", "digest": "d"}, {"change": 1}):
        with pytest.raises(api.Refused):
            api.canonical({**REQUEST, "snapshot": wrong})


def test_the_key_covers_the_sha256_of_the_packages_when_there_are_some():
    def key(packages) -> str:
        return api.key({**REQUEST, "code": {**REQUEST["code"], "packages": packages}})
    assert key([]) == api.key(REQUEST)
    assert len({api.key(REQUEST), key(WHEELS), key(WHEELS[:1])}) == 3
    # neither where a wheel lies on the dock nor the order they are named in changes what the code imports
    assert key([{**one, "key": "elsewhere.whl"} for one in reversed(WHEELS)]) == key(WHEELS)
    for wrong in ("numpy", [{"key": "a.whl"}], [{"key": "../a.whl", "sha256": "a" * 64}],
                  [{"key": "a.whl", "sha256": "A" * 64}]):
        with pytest.raises(api.Refused):
            key(wrong)
