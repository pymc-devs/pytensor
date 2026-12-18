"""Types of `pytensor_llvm`, the Rust extension of PyTensor's LLVM backend."""

from . import ir as ir
from . import runtime as runtime

ABI_VERSION: int
#: The symbol only a runtime of this version and ABI defines: an exported package's
#: entry calls it, so that linking it with another runtime fails.
RUNTIME_SYMBOL: str
#: the version of the extension and of the runtime crate it was built with
__version__: str

def llvm_version() -> str: ...
def c_header() -> str:
    """The C header of the C API (`pytensor_llvm.h`)."""

def threads() -> int:
    """The number of threads parallel loops use."""

def set_threads(n: int) -> None:
    """Set the number of threads (before the pool is first used)."""
