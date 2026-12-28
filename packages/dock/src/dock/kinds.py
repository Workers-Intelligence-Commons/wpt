"""Dock kinds: where a dock keeps its files, a local folder (Folder) or
an S3-compatible bucket (Bucket). A file is named by a key, '/'-separated
parts such as models/<name>/config.json, and a kind supplies these
operations on them, nothing else; compression, the records and the runs are
built above them, alike for every kind:

    write(key, source, move=False, durable=False)
                                      write a whole file, from bytes or a local
                                      file, replacing one already there; with
                                      move, the local file is gone afterwards;
                                      durable: on the disk, name included, when
                                      it returns (a folder syncs it; S3 holds
                                      every file it answered for)
    read(key, start=0, length=None)   (bytes, version): length bytes from start
                                      (start < 0: that many from the end; length
                                      None: up to the end; fewer when the file
                                      ends first) and the file's version
    look(key)                         (size, version) of the file, without reading it
    replace(key, source, version)     the new version: source (a local file,
                                      left as it is) written whole only if
                                      the file is still at version (None:
                                      only if there is no file); Changed
                                      otherwise, and nothing is written
    list(prefix, deep=True)           {key: size} of every file whose key starts
                                      with prefix; not deep: only those with no
                                      '/' after prefix, and each folder holding
                                      the others once, as its key ending in '/'
                                      with size None (S3's listing by
                                      delimiter), so a folder's sub-folders are
                                      found without listing all their files. A
                                      local folder is given even when it holds
                                      no file
    walk(prefix, after="")            (key, size) of the files whose key starts
                                      with prefix and sorts after `after`, in
                                      the order of their keys, as they are found
    delete(key)                       remove a file; nothing when absent
    ready()                           nothing when the files can be reached

A version is a string the kind gives and compares, nothing more: the
file's ETag on S3, its file number, time and size in a folder. S3 checks it
itself (If-Match and If-None-Match); a folder checks it while holding a
lock the operating system keeps on a file beside the target, which no
other process can then take.

A kind may also say where a file lies on this machine's disk (on_disk), so
the dock reads a local folder's files in place instead of copying them.

Failures: Absent (read or look of a key with no file), Changed (replace refused,
nothing written). Anything else is what the folder or the bucket raised
(OSError, botocore's errors): a write is then not known to be stored, and
a folder leaves no partial file under the key.
"""

import errno
import http.client
import os
import stat
import tempfile
import time
from pathlib import Path

from .errors import NoDockFolder
from .files import lock_file, unlock_file
from .transfers import uploads

CHUNK = 1 << 20  # bytes copied at once
PART = 64 << 20  # bytes per part of an S3 upload: a file larger than this goes up in parts, several at once
TRIES = 5  # times one read of an object's bytes is asked for in all, when its answer is cut while it is read
WAIT = 1  # seconds waited after the first cut answer of a read; doubled after each one that follows


class Absent(Exception):
    """No file under that key."""


class Changed(Exception):
    """replace refused: the file is no longer at the version given."""


class Folder:
    """A dock's files under one local folder, each key a path below it."""

    ahead = False  # whether a read waits so long that several are worth keeping in flight (dock.ahead)

    def __init__(self, root):
        self.root = Path(root)

    def __repr__(self):
        return f"Folder({str(self.root)!r})"

    def _path(self, key):
        return self.root.joinpath(*key.split("/"))

    def on_disk(self, key) -> Path | None:
        path = self._path(key)
        return path if path.is_file() else None

    def write(self, key, source, move=False, durable=False):
        target = self._path(key)
        if isinstance(source, (bytes, bytearray, memoryview)):
            atomic_write(target, source, durable)
            return
        if move:
            target.parent.mkdir(parents=True, exist_ok=True)
            if durable:
                sync_file(source)
            try:
                os.replace(source, target)
                if durable:
                    sync_folder(target.parent)
                return
            except OSError:
                if not os.path.exists(source):
                    raise
                # another file system (or a target another process has open, on Windows): copy instead
        atomic_copy(source, target, durable)
        if move:
            Path(source).unlink()

    def read(self, key, start=0, length=None):
        path = self._path(key)
        try:
            file = open(path, "rb")
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            raise Absent(key) from None
        except OSError as error:
            if error.errno == errno.ENAMETOOLONG or path.is_dir():  # Windows refuses to open a folder
                raise Absent(key) from None
            raise
        with file:
            found = os.fstat(file.fileno())
            file.seek(max(0, found.st_size + start) if start < 0 else start)
            return (file.read() if length is None else file.read(length)), _version(found)

    def look(self, key):
        path = self._path(key)
        try:
            found = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            raise Absent(key) from None
        except OSError as error:
            if error.errno == errno.ENAMETOOLONG:
                raise Absent(key) from None
            raise
        if not stat.S_ISREG(found.st_mode):
            raise Absent(key)
        return found.st_size, _version(found)

    def replace(self, key, source, version):
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        lock = lock_file(target.with_name(f".{target.name}.lock"))
        try:
            try:
                current = _version(target.stat())
            except FileNotFoundError:
                current = None
            if current != version:
                raise Changed(key)
            atomic_copy(source, target, durable=True)
            return _version(target.stat())
        finally:
            unlock_file(lock)

    def list(self, prefix, deep=True):
        if deep:
            return dict(self.walk(prefix))
        found = {}
        folder, _, _ = prefix.rpartition("/")
        for entry in _entries(self._path(folder) if folder else self.root):
            key = f"{folder}/{entry.name}" if folder else entry.name
            if not key.startswith(prefix):
                continue
            try:
                if entry.is_dir():
                    found[key + "/"] = None
                else:
                    found[key] = entry.stat().st_size
            except FileNotFoundError:
                pass  # removed meanwhile
        return found

    def walk(self, prefix, after=""):
        folder, slash, _ = prefix.rpartition("/")
        return self._walk(self._path(folder) if folder else self.root, folder + slash, prefix, after)

    def _walk(self, directory, above, prefix, after):
        # a folder sorts among the names beside it as its name with the '/' its keys go on with
        entries = [(entry.name + "/" if entry.is_dir(follow_symlinks=False) else entry.name, entry)
                   for entry in _entries(directory)]
        for name, entry in sorted(entries, key=lambda named: named[0]):
            key = above + name
            if name.endswith("/"):
                if key.startswith(prefix) and (key > after or after.startswith(key)):
                    yield from self._walk(entry.path, key, prefix, after)
            elif key.startswith(prefix) and key > after:
                try:
                    yield key, entry.stat().st_size
                except FileNotFoundError:
                    pass  # removed meanwhile

    def delete(self, key):
        try:
            self._path(key).unlink(missing_ok=True)
        except OSError as error:
            if error.errno not in (errno.ENOTDIR, errno.ENAMETOOLONG) and not self._path(key).is_dir():
                raise  # else no file can be there: its name is a folder's, too long, or lies under a file

    def ready(self):
        if not self.root.is_dir():
            raise NoDockFolder(f"{self.root} does not exist")


def _entries(directory):
    """What a folder holds that may be the dock's: a name starting with '.'
    is a lock, a partial file or this machine's own folder. Nothing for a
    folder that is not there."""
    try:
        with os.scandir(directory) as entries:
            return [entry for entry in entries if not entry.name.startswith(".")]
    except (FileNotFoundError, NotADirectoryError):
        return []


def _version(found):
    return f"{found.st_ino}:{found.st_mtime_ns}:{found.st_size}"  # every replace makes a new file, so a new number


class Bucket:
    """A dock's files as keys under s3://bucket/prefix. A file larger than
    part goes up in parts of that size, sent with those of every other
    upload of this process (dock.transfers); a replace in parts puts its
    condition on the request that completes it, which S3 and R2 refuse as they refuse a conditional single upload."""

    ahead = True

    def __init__(self, client, bucket, prefix, part=PART, sending=None):
        self.client, self.bucket, self.prefix, self.part = client, bucket, prefix.strip("/"), part
        self.sending = sending  # the Transfers its parts go through; None: those of the whole process

    def __repr__(self):
        return f"Bucket(s3://{self.bucket}/{self.prefix})"

    def key(self, key):
        """The bucket's own key for a dock key."""
        return f"{self.prefix}/{key}" if self.prefix else key

    def on_disk(self, key):
        return None

    def write(self, key, source, move=False, durable=False):
        # S3 answers a write once it holds the file: every write is durable
        if isinstance(source, (bytes, bytearray, memoryview)):
            self.client.put_object(Bucket=self.bucket, Key=self.key(key), Body=bytes(source))
            return
        size = os.path.getsize(source)
        if size <= self.part:
            with open(source, "rb") as file:
                self.client.put_object(Bucket=self.bucket, Key=self.key(key), Body=file.read())
        else:
            self._write_parts(key, source, size)
        if move:
            Path(source).unlink()

    def _write_parts(self, key, source, size, guard=None):
        """source sent in parts, then completed under guard (the conditional
        headers of a replace, none for a write): the new version's ETag."""
        upload = self.client.create_multipart_upload(Bucket=self.bucket, Key=self.key(key))["UploadId"]

        def send(number):
            with open(source, "rb") as file:
                file.seek((number - 1) * self.part)
                body = file.read(self.part)
            answer = self.client.upload_part(Bucket=self.bucket, Key=self.key(key), UploadId=upload,
                                             PartNumber=number, Body=body)
            return {"PartNumber": number, "ETag": answer["ETag"]}

        try:
            parts = (self.sending or uploads()).run(send, range(1, -(-size // self.part) + 1))
            return self.client.complete_multipart_upload(Bucket=self.bucket, Key=self.key(key), UploadId=upload,
                                                         MultipartUpload={"Parts": parts}, **(guard or {}))["ETag"]
        except BaseException:
            self.client.abort_multipart_upload(Bucket=self.bucket, Key=self.key(key), UploadId=upload)
            raise

    def _get(self, key, span):
        """The bytes and ETag of the answer to a get of key. An answer cut
        while its body is read (a broken or timed out connection) is asked
        for again, the same request, TRIES times in all with a wait that
        doubles from WAIT; the last cut raises as it is. An answer that is
        an error is raised at once."""
        from botocore.exceptions import ConnectionClosedError, ReadTimeoutError, ResponseStreamingError
        from urllib3.exceptions import ProtocolError

        cut = (ResponseStreamingError, ReadTimeoutError, ConnectionClosedError, ProtocolError,
               http.client.IncompleteRead, ConnectionError, TimeoutError)
        for attempt in range(TRIES):
            answer = self.client.get_object(Bucket=self.bucket, Key=self.key(key), **span)
            try:
                return answer["Body"].read(), answer["ETag"]
            except cut:
                if attempt == TRIES - 1:
                    raise
            time.sleep(WAIT * 2 ** attempt)

    def read(self, key, start=0, length=None):
        from botocore.exceptions import ClientError

        try:
            if length == 0:
                return b"", self.client.head_object(Bucket=self.bucket, Key=self.key(key))["ETag"]
            if start < 0:
                span = {"Range": f"bytes={start}"}  # the last -start bytes
            elif length is None:
                span = {"Range": f"bytes={start}-"} if start else {}
            else:
                span = {"Range": f"bytes={start}-{start + length - 1}"}
            data, etag = self._get(key, span)
            return (data if length is None else data[:length]), etag
        except ClientError as error:
            code = error.response["Error"]["Code"]
            if code in ("404", "NoSuchKey", "NotFound"):
                raise Absent(key) from None
            if code in ("416", "InvalidRange"):  # start past the end
                return b"", None
            raise

    def look(self, key):
        from botocore.exceptions import ClientError

        try:
            answer = self.client.head_object(Bucket=self.bucket, Key=self.key(key))
        except ClientError as error:
            if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                raise Absent(key) from None
            raise
        return answer["ContentLength"], answer["ETag"]

    def replace(self, key, source, version):
        from botocore.exceptions import ClientError

        guard = {"IfNoneMatch": "*"} if version is None else {"IfMatch": version}
        size = os.path.getsize(source)
        try:
            if size > self.part:  # a single upload is refused above 5 GiB
                return self._write_parts(key, source, size, guard)
            with open(source, "rb") as body:  # sent as it is read from the disk
                return self.client.put_object(Bucket=self.bucket, Key=self.key(key), Body=body, **guard)["ETag"]
        except ClientError as error:
            # 409: another conditional write to the key was under way; it may have changed it
            if error.response["Error"]["Code"] in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409"):
                raise Changed(key) from None
            raise

    def list(self, prefix, deep=True):
        if deep:
            return dict(self.walk(prefix))
        found, start = {}, len(self.key(""))
        for page in self._pages(prefix, Delimiter="/"):
            for item in page.get("Contents", []):
                found[item["Key"][start:]] = item["Size"]
            for item in page.get("CommonPrefixes", []):
                found[item["Prefix"][start:]] = None
        return found

    def walk(self, prefix, after=""):
        start = len(self.key(""))
        for page in self._pages(prefix, **({"StartAfter": self.key(after)} if after else {})):
            for item in page.get("Contents", []):
                yield item["Key"][start:], item["Size"]

    def _pages(self, prefix, **how):
        return self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.key(prefix), **how)

    def delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=self.key(key))  # S3 answers the same when absent

    def ready(self):
        self.client.list_objects_v2(Bucket=self.bucket, MaxKeys=1)


def atomic_copy(source, target: Path, durable=False):
    """Copy a file to target whole: a failure leaves target as it was.
    durable: as atomic_write's."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "wb") as out, open(source, "rb") as src:
            while block := src.read(CHUNK):
                out.write(block)
            if durable:
                out.flush()
                os.fsync(out.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    if durable:
        sync_folder(target.parent)


def atomic_write(target: Path, data: bytes, durable=False):
    """durable: on the disk, name included, when it returns, not only in the
    system's memory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            if durable:
                out.flush()
                os.fsync(out.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    if durable:
        sync_folder(target.parent)


def sync_file(path):
    """Put a file's bytes on the disk, not only in the system's memory."""
    with open(path, "rb+") as file:
        os.fsync(file.fileno())


def sync_folder(folder: Path):
    """Put a folder's list of names on the disk, so a new file's name survives
    a power cut. Windows cannot open a folder this way: there, only the
    file itself is synced."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
