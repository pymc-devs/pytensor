"""`pytensor_llvm.runtime`: compiled functions, Rust kernels, the C API (the kernels
aren't typed yet)."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: The kinds of error sites (`IRBuilder.error_site`), and the exception a call raises
#: for a site whose own exception class isn't known.
ERR_RUNTIME: int  # RuntimeError: an internal error
ERR_VALUE: int  # ValueError
ERR_INDEX: int  # IndexError
ERR_LINALG: int  # numpy.linalg.LinAlgError
ERR_ASSERTION: int  # AssertionError
ERR_ARGUMENT: int  # ValueError: arguments that don't match the function
#: The flag of error sites after which a caller may reject the point and go on.
PT_RECOVERABLE: int

#: The offset of each function in the runtime table (`ctx->rt`), by name.
RUNTIME_OFFSETS: dict[str, int]

#: The kernel ABI's array (`PtArray`): its size in bytes, and the byte offset of each
#: field by name (`data`, `shape`, `strides`, `owner`, `ndim`, `dtype`, `flags`).
PTARRAY_SIZE: int
PTARRAY_OFFSETS: dict[str, int]
#: Bits of `PtArray.flags`. In: the caller asks for scratch memory for an allocated
#: output, or provides the output's memory. Out: the caller holds one reference to
#: `owner`, or `data` is the start of scratch memory the caller frees.
PT_WANT_SCRATCH: int
PT_PROVIDED: int
PT_OWNED: int
PT_SCRATCH: int

class Function:
    """A compiled program's function, callable from Python and (`c_function`) from C."""

    def __init__(
        self,
        address: int,
        config: int,
        inputs: Sequence[tuple[np.dtype, Sequence[int | None], bool]],
        outputs: Sequence[tuple[np.dtype, Sequence[int | None], bool]],
        keepalive: Sequence[Any],
        uses_pool: bool,
        exceptions: Mapping[str, type[BaseException]],
    ) -> None:
        """`inputs`: `(dtype, shape, contiguous)` per graph input (shape: None where
        only known at run time; contiguous: the generated code assumes C-contiguous
        memory); `outputs`: `(dtype, shape, provided)` per graph output (provided:
        written into memory the caller provides, else returned in a buffer).
        `keepalive` is kept as long as the function: what `address` and `config` belong
        to. `uses_pool`: may the function run work on the runtime's thread pool?
        `exceptions`: the exception classes of the program's error sites that aren't
        builtins, by their qualified names.

        A failed call raises the exception of the site that failed, with the
        attribute `llvm_error`: its `kind`, `recoverable`, `origin`, `message`,
        `detail`, and `path`, the (step, iteration) of each level, outermost first."""
    def __call__(self, *args: Any) -> list[Any]: ...
    def seed(self, seed: int) -> None:
        """Restart the random state of Python calls from `seed`."""
    def set_parallel(self, on: bool) -> None:
        """Allow or forbid parallel loops for Python calls."""
    def set_check_memory(self, on: bool) -> None:
        """Check after every successful call that it released all memory it took but
        the outputs it returns (a leak is an error)."""
    def c_function(self) -> int:
        """A new reference to this function for the C API, as the address of a
        `PtFunction` (release it with `function_decref` from `c_api_table()`)."""
    @staticmethod
    def c_api_table() -> int:
        """The address of the `PtFunctionApi` table for functions from `c_function()`."""

def c_api_table() -> int:
    """The address of the `PtFunctionApi` table for functions from
    `Function.c_function()` (header: `pytensor_llvm.c_header()`)."""

def __getattr__(name: str) -> Any: ...
