"""What a call to the dock or the freight raises."""


class SettingError(Exception):
    """A setting that names a service, or says how it is asked, is missing or cannot be used."""


class Unavailable(Exception):
    """A service did not answer for as long as the caller waits for it: what was asked may be asked again."""


class WrongVersion(Exception):
    """A service answers with a version this WPT was not made for: nothing else is asked of it."""


class DockError(Exception):
    """The dock did not do what was asked. code: the one its description gives, None when it named none."""

    code = None


class DockSettingError(DockError, SettingError):
    """DOCK, or a setting beside it, is missing or cannot be used."""


class DockUnavailable(DockError, Unavailable):
    """The dock did not answer."""

    code = "unavailable"


class DockVersionError(DockError, WrongVersion):
    """The dock's version is not one this WPT was made for."""


class MissingFile(DockError):
    """The dock holds no such file, record or run's file."""

    code = "not_found"


class CorruptFile(DockError):
    """A file is not the one its sha256 names: nothing of it was kept."""

    code = "corrupt"


class MixedRecord(DockError):
    """A run's file is written whole or added to line by line, never both."""

    code = "mixed_record"


class Unauthorized(DockError):
    """The dock does not know the token it was sent, or was sent none."""

    code = "unauthorized"


class FreightError(Exception):
    """The freight did not do what was asked. code: the one its description gives, None when it named none."""

    code = None


class FreightSettingError(FreightError, SettingError):
    """FREIGHT, or a setting beside it, is missing or cannot be used."""


class FreightUnavailable(FreightError, Unavailable):
    """The freight did not answer, or the depot or the dock it works with did not."""

    code = "unavailable"


class FreightVersionError(FreightError, WrongVersion):
    """The freight's version is not one this WPT was made for."""


class Refused(FreightError):
    """A request that cannot be met as it is."""

    code = "refused"


class Busy(FreightError):
    """The same work is queued or running. job: the id of the job that does it."""

    code = "busy"

    def __init__(self, said: str, job: str | None = None):
        super().__init__(said)
        self.job = job
