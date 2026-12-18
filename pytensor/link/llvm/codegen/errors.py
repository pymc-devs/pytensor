"""The places where generated code can fail: error sites.

A failing check (`Codegen.check`) reports a constant site of its module, which says
everything known about the failure before running: the kind of error, whether the
caller may go on after it, the exception class by its qualified name, the message and
the node. Sites don't depend on the rest of the program, so a module's code is the same
whatever program it is part of. The call raises the class the site names, which
`ExceptionClasses` finds by name. The design: the note
`pytensor/link/llvm/notes/2026-12-07-error-sites.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np


@cache
def _fixed_kinds() -> dict[type[BaseException], int]:
    # The extension is optional: imported when code is generated.
    from pytensor_llvm import runtime as rt

    return {
        RuntimeError: rt.ERR_RUNTIME,
        ValueError: rt.ERR_VALUE,
        IndexError: rt.ERR_INDEX,
        np.linalg.LinAlgError: rt.ERR_LINALG,
        AssertionError: rt.ERR_ASSERTION,
    }


def error_kind(exc: type[BaseException]) -> int:
    """The kind of error of sites that raise `exc`: that of its nearest fixed base
    class, so that `ParameterValueError`, a subclass of `ValueError`, is `ERR_VALUE`.
    `ERR_RUNTIME` if it has none."""
    kinds = _fixed_kinds()
    for base in exc.__mro__:
        kind = kinds.get(base)
        if kind is not None:
            return kind
    return kinds[RuntimeError]


def exception_name(exc: type[BaseException]) -> str:
    """The name a site gives its exception class: the qualified name, or the plain one
    for builtins, e.g. "pymc.logprob.utils.ParameterValueError", "ValueError"."""
    if exc.__module__ == "builtins":
        return exc.__qualname__
    return f"{exc.__module__}.{exc.__qualname__}"


def site_text(text: str) -> str:
    """`text` as the strings of the C API must be: valid UTF-8, so lone surrogates
    become escapes, and without NUL inside, which becomes the two characters `\\0`."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8").replace("\0", "\\0")


@dataclass(eq=False)
class ExceptionClasses:
    """The exception classes of a program's error sites that aren't builtins, by the
    names the sites give them (`exception_name`): what a failed call looks up to raise
    the class. Everything generated for one program shares one
    (`KernelModule.exceptions`)."""

    classes: dict[str, type[BaseException]] = field(default_factory=dict)

    def name(self, exc: type[BaseException]) -> str:
        """The name of `exc` for a site, recording the class. Two classes of one
        program with the same name are an error: a call couldn't tell which to raise."""
        name = exception_name(exc)
        if exc.__module__ == "builtins":
            return name
        known = self.classes.setdefault(name, exc)
        if known is not exc:
            raise ValueError(
                f"two exception classes of the graph are named {name}: the LLVM "
                "backend raises them by name"
            )
        return name

    def update(self, other: ExceptionClasses) -> None:
        """Add the classes of `other`, the table of a module the program reuses
        (cache.py), with the same check as `name`."""
        for exc in other.classes.values():
            self.name(exc)


__all__ = ["ExceptionClasses", "error_kind", "exception_name", "site_text"]
