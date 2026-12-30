import hashlib
import os

import services
from wpt_services import dock as api
from wpt_corpus.files import DockFiles, FileCache, cache_folder


def stored(dock, data):
    key = f"corpus/{hashlib.sha256(data).hexdigest()[:8]}.parquet"
    return api.put(dock, key, data)


def test_a_file_kept_in_the_cache_is_given_to_a_later_reader_without_fetching_it(tmp_path, monkeypatch):
    # the first reader fetches the file and keeps it; a later one, in a folder of its own, takes the kept copy,
    # checked against its sha256, and fetches nothing; a kept copy that no longer matches is fetched again and
    # kept anew; a file asked for without keep never reaches the cache
    dock = services.dock(tmp_path / "dock")
    reference = {key: value for key, value in stored(dock, b"tokens " * 1000).items() if key in ("key", "sha256")}
    cache = FileCache(tmp_path / "cache", 10**6)
    fetched = []
    real = api.fetch_into

    def fetch_into(dock, key, path, sha256):
        fetched.append(key)
        return real(dock, key, path, sha256)

    monkeypatch.setattr(api, "fetch_into", fetch_into)
    first = DockFiles(dock, tmp_path / "first", cache).path(reference, keep=True)
    assert fetched == [reference["key"]]
    later = DockFiles(dock, tmp_path / "later", cache)
    assert later.path(reference, keep=True).read_bytes() == first.read_bytes()
    assert fetched == [reference["key"]]
    later.release(reference)  # the run's copy goes, the cache's stays
    assert later.path(reference, keep=True).read_bytes() == b"tokens " * 1000 and len(fetched) == 1

    kept = tmp_path / "cache" / reference["sha256"][:2] / reference["sha256"]
    kept.unlink()  # a hard link shares the run's bytes: a new file, changed, as a fault would leave it
    kept.write_bytes(b"tokens " * 999 + b"broken ")
    again = DockFiles(dock, tmp_path / "again", cache)
    assert again.path(reference, keep=True).read_bytes() == b"tokens " * 1000
    assert len(fetched) == 2 and kept.read_bytes() == b"tokens " * 1000

    other = {key: value for key, value in stored(dock, b"other").items() if key in ("key", "sha256")}
    DockFiles(dock, tmp_path / "plain", cache).path(other)
    assert not (tmp_path / "cache" / other["sha256"][:2] / other["sha256"]).exists()


def test_the_cache_drops_the_least_recently_used_files_down_to_its_limit(tmp_path):
    cache = FileCache(tmp_path / "cache", 250)
    files = {}
    for number, name in enumerate("abcd"):
        data = name.encode() * 100
        path = tmp_path / name
        path.write_bytes(data)
        files[name] = {"key": name, "sha256": hashlib.sha256(data).hexdigest()}
        cache.put(files[name], path)
        kept = tmp_path / "cache" / files[name]["sha256"][:2] / files[name]["sha256"]
        os.utime(kept, ns=(number * 10**9, number * 10**9))  # an order of use the clock cannot blur
        if name == "b":
            assert cache.get(files["a"], tmp_path / "a-given")  # a used again: b is now the oldest
            os.utime(tmp_path / "cache" / files["a"]["sha256"][:2] / files["a"]["sha256"], ns=(15 * 10**8,) * 2)
    left = {name for name, reference in files.items() if cache.get(reference, tmp_path / f"{name}-out")}
    assert left == {"c", "d"}  # 400 bytes kept in turn, 250 at most: the two least recently used went

    big = tmp_path / "big"
    big.write_bytes(b"x" * 300)
    cache.put({"key": "big", "sha256": hashlib.sha256(b"x" * 300).hexdigest()}, big)  # larger than the limit
    assert not (tmp_path / "cache" / hashlib.sha256(b"x" * 300).hexdigest()[:2]).exists()


def test_the_cache_folder_is_under_the_machines_cache_folder(tmp_path):
    name = "LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME"
    assert cache_folder({name: str(tmp_path)}) == tmp_path / "wpt" / "files"
