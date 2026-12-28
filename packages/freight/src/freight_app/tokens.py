"""Who may ask for work: the tokens of the file FREIGHT_TOKENS names, one a
line, the name of the caller then the SHA-256 of its token. The file is
read at each request, so a token added or removed counts at once. No token
and no part of one is ever printed.

    Tokens(path).caller(authorization)   the name of the caller an Authorization header names, None for no token known
    TokensWrong                          a file the freight does not trust, or cannot read
"""

import hashlib
import hmac
import os
import re
import stat
from pathlib import Path

LINE = re.compile(r"(\S+)\s+([0-9a-fA-F]{64})")


class TokensWrong(Exception):
    """The tokens file cannot be read, holds a line that is no name and SHA-256, or may be written by another user,
    who could then have the freight run code. No line is repeated: it may hold a token written there by mistake."""


class Tokens:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._read()  # a wrong file is told of when the service starts

    def _read(self) -> dict[str, str]:
        """{name: SHA-256 of its token}."""
        try:
            with open(self.path, encoding="utf-8") as held:
                about, lines = os.fstat(held.fileno()), held.read().splitlines()
        except (OSError, UnicodeDecodeError) as error:
            raise TokensWrong(f"the tokens file {self.path} cannot be read: {type(error).__name__}") from None
        if hasattr(os, "getuid") and (about.st_uid not in (os.getuid(), 0)
                                      or about.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise TokensWrong(f"the tokens file {self.path} belongs to another user or may be written by one, who "
                              f"could then have the freight run code (chmod go-w {self.path})")
        found = {}
        for number, line in enumerate(lines, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            one = LINE.fullmatch(line.strip())
            if one is None:
                raise TokensWrong(f"line {number} of the tokens file {self.path} is not a name and the SHA-256 of a "
                                  "token")
            found[one[1]] = one[2].lower()
        return found

    def caller(self, authorization: str | None) -> str | None:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        given = hashlib.sha256(token.strip().encode("utf-8", "surrogateescape")).hexdigest()
        named = [name for name, known in self._read().items() if hmac.compare_digest(known, given)]
        return named[0] if named else None
