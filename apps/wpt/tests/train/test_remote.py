import threading
from types import SimpleNamespace

from wpt.train.remote import Training, following_shards


def shard(name):
    return {"key": f"corpus/{name}.parquet", "sha256": name * 8, "token_sha256": "t", "tokens": 10}


def test_a_shard_offered_starts_copying_the_shard_after_it_which_is_then_copied_once(tmp_path):
    # the job reads a part's shards in order: offering one copies the next from the dock on the thread ahead, and
    # the job's own offer of that next one takes the same copy, fetched once; the last shard of a list has none
    # after it, and a file that is no shard (a state) starts nothing
    plain, held = [shard("a"), shard("b"), shard("c")], [shard("d"), shard("e")]
    record = {"shards": {"plain": plain, "conversation": []}, "held_out": {"shards": held},
              "state": {"key": "steps/s", "sha256": "s" * 8}}
    fetched, released = [], []

    kept = []

    def path(file, keep=False):  # as DockFiles.path: fetched unless the local copy is there
        kept.append((file["sha256"], keep))
        local = tmp_path / file["sha256"]
        if not local.is_file():
            fetched.append((file["sha256"], threading.current_thread().name.startswith("wpt-train-ahead")))
            local.write_bytes(file["sha256"].encode())
        return local

    run = SimpleNamespace(record=record, done=[], files=SimpleNamespace(path=path, release=released.append),
                          dock=None, log=print)
    offers = SimpleNamespace(offer=lambda local, sha: {"sha": sha, "bytes": local.read_bytes()},
                             handlers=dict, close=lambda: None, folder=tmp_path / "link")
    training = Training(run, [], offers, RuntimeError)
    for file in plain + held + [record["state"]]:
        assert training._file({"sha": file["sha256"]}, b"")[0] == {"sha": file["sha256"],
                                                                     "bytes": file["sha256"].encode()}
        training.ahead.submit(lambda: None).result()  # the copy ahead, done before the job asks for it
    training.close()
    assert sorted(fetched) == sorted([("aaaaaaaa", False), ("bbbbbbbb", True), ("cccccccc", True),
                                      ("dddddddd", False), ("eeeeeeee", True), ("ssssssss", False)])
    assert sorted(file["sha256"] for file in released) == sorted(sha for sha, _ in fetched)
    assert {sha for sha, keep in kept if keep} == {one["sha256"] for one in plain + held}  # the machine keeps shards
    assert ("ssssssss", False) in kept  # and never a state


def test_the_shard_after_each_is_the_next_one_of_its_list():
    plain, held = [shard("a"), shard("b")], [shard("c"), shard("d")]
    following = following_shards({"shards": {"plain": plain, "conversation": [shard("e")]},
                                  "held_out": {"shards": held}})
    assert following == {"aaaaaaaa": {"key": "corpus/b.parquet", "sha256": "bbbbbbbb"},
                         "cccccccc": {"key": "corpus/d.parquet", "sha256": "dddddddd"}}
    assert following_shards({"shards": {"plain": plain}}) == {"aaaaaaaa": {"key": "corpus/b.parquet",
                                                                           "sha256": "bbbbbbbb"}}
