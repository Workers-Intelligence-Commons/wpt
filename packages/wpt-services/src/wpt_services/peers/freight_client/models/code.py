from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self, TypeVar

from attrs import define as _attrs_define

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.code_files import CodeFiles
    from ..models.file_reference import FileReference


T = TypeVar("T", bound="Code")


@_attrs_define
class Code:
    """
    Attributes:
        files (CodeFiles): Python files, each by its relative path, 8 MiB at most in all
        entry (str): The function to run, which takes no argument, as `module:function`
        packages (list[FileReference] | Unset): The Python packages the code imports, as wheels the dock holds. The
            freight installs these and nothing
            else: beside Python's own library, the code finds only what its request names.
    """

    files: CodeFiles
    entry: str
    packages: list[FileReference] | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        files = self.files.to_dict()

        entry = self.entry

        packages: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.packages, Unset):
            packages = []
            for packages_item_data in self.packages:
                packages_item = packages_item_data.to_dict()
                packages.append(packages_item)

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "files": files,
                "entry": entry,
            }
        )
        if packages is not UNSET:
            field_dict["packages"] = packages

        return field_dict

    @classmethod
    def from_dict(cls, src_dict: Mapping[str, Any]) -> Self:
        from ..models.code_files import CodeFiles
        from ..models.file_reference import FileReference

        d = dict(src_dict)
        files = CodeFiles.from_dict(d.pop("files"))

        entry = d.pop("entry")

        _packages = d.pop("packages", UNSET)
        packages: list[FileReference] | Unset = UNSET
        if _packages is not UNSET:
            packages = []
            for packages_item_data in _packages:
                packages_item = FileReference.from_dict(packages_item_data)

                packages.append(packages_item)

        code = cls(
            files=files,
            entry=entry,
            packages=packages,
        )

        return code
