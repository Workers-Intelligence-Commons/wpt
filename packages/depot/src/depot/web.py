"""Every web request the depot makes with the standard library, under its
own program name: sites behind Cloudflare refuse Python's default name
(Python-urllib) with 403."""

import urllib.request

AGENT = "wic-depot"


def urlopen(url: str, body: bytes | None = None, headers: dict | None = None,
            method: str | None = None, timeout: float | None = None):
    """The answer to a request for url, as urllib.request.urlopen gives it;
    HTTPError and OSError as it raises them."""
    request = urllib.request.Request(url, body, {"User-Agent": AGENT, **(headers or {})}, method=method)
    return urllib.request.urlopen(request, timeout=timeout)
