"""How the dock is given where it keeps its files: a file:// or s3:// URL, and
an S3 store's keys, endpoint and region."""

import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from .ahead import REQUESTS
from .errors import DockSettingError
from .kinds import Bucket, Folder
from .settings import read_env_file, setting
from .store import Store
from .transfers import DOWNLOADS, UPLOADS

STORE = "DOCK_STORE"
S3_SETTINGS = {"access_key_id": "DOCK_ACCESS_KEY_ID", "secret_access_key": "DOCK_SECRET_ACCESS_KEY",
               "session_token": "DOCK_SESSION_TOKEN", "endpoint_url": "DOCK_ENDPOINT_URL",
               "region": "DOCK_REGION"}
S3_REQUIRED = ("access_key_id", "secret_access_key")
S3_DEFAULT_REGION = "us-east-1"


def s3_settings(environ=None, env_file=None, prefix="DOCK") -> dict:
    """{name: value} of the S3 dock's own settings (S3_SETTINGS, their DOCK
    replaced by prefix) set in the environment, else in env_file (None: no
    file). DockSettingError when a key of S3_REQUIRED is not set. No AWS_*
    setting is read."""
    settings = {name: prefix + variable.removeprefix("DOCK") for name, variable in S3_SETTINGS.items()}
    environ = os.environ if environ is None else environ
    from_file = read_env_file(env_file) if env_file is not None else {}
    found = {name: value for name, variable in settings.items()
             if (value := environ.get(variable) or from_file.get(variable))}
    missing = [settings[name] for name in S3_REQUIRED if name not in found]
    if missing:
        raise DockSettingError(f"an s3 dock needs {' and '.join(missing)} (in the environment or in .env); it reads "
                                f"no AWS_* setting")
    return found


def s3_client(settings):
    """A client of boto3 made from those settings alone."""
    import boto3
    from botocore.config import Config

    return boto3.Session(botocore_session=_own_session()).client(
        "s3", aws_access_key_id=settings["access_key_id"], aws_secret_access_key=settings["secret_access_key"],
        aws_session_token=settings.get("session_token"), endpoint_url=settings.get("endpoint_url"),
        region_name=settings.get("region", S3_DEFAULT_REGION),
        # as many open connections as parts sent, parts fetched and reads in flight at once (dock.ahead)
        config=Config(ignore_configured_endpoint_urls=True, max_pool_connections=UPLOADS + DOWNLOADS + REQUESTS))


def _own_session():
    """A new botocore session that reads no AWS_* environment variable and
    no AWS configuration or credentials file (a client is built from its
    arguments alone). One per client: boto3 adds its methods to a
    session's client class once."""
    import botocore.session
    from botocore.configprovider import BOTOCORE_DEFAUT_SESSION_VARIABLES

    files = ("config_file", "credentials_file")
    return botocore.session.Session(session_vars={
        name: (config, None, os.devnull if name in files else default, convert)
        for name, (config, _variable, default, convert) in BOTOCORE_DEFAUT_SESSION_VARIABLES.items()})


def local_folder(url: str) -> Path | None:
    """The folder a file:// DOCK value names; None for any other
    value. DockSettingError for a file:// value that is not local."""
    parsed = urlparse(url)
    if parsed.scheme != "file":
        return None
    if parsed.netloc not in ("", "localhost"):
        raise DockSettingError(f"file URLs must name a local path: {url!r}")
    path = unquote(parsed.path)
    if os.name == "nt" and re.match(r"/[A-Za-z]:", path):
        path = path[1:]  # file:///C:/x -> C:/x
    return Path(path)


def default_cache() -> Path:
    """This machine's folder for the dock's own files."""
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "dock"


def open_store(environ=None, env_file=".env") -> Store:
    """The store DOCK_STORE names, taken for this process (Store.open)."""
    url = setting(STORE, environ, env_file)
    if url is None:
        raise DockSettingError(f"{STORE} is not set: it says where the dock's service keeps its files, "
                               f"file:///path or s3://bucket/prefix")
    parsed = urlparse(url)
    if parsed.scheme == "file":
        root = local_folder(url)
        store = Store(Folder(root), root / ".local" / "incoming")
    elif parsed.scheme == "s3" and parsed.netloc:
        prefix = parsed.path.strip("/")
        client = s3_client(s3_settings(environ, env_file, STORE))
        store = Store(Bucket(client, parsed.netloc, prefix),
                      default_cache() / parsed.netloc / (prefix or "_") / "incoming")
    else:
        raise DockSettingError(f"{STORE} is file:///path or s3://bucket/prefix, not {url!r}")
    store.open()
    return store
