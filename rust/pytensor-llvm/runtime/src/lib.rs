#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]
//! The runtime of programs compiled by PyTensor's LLVM backend: everything a compiled
//! program needs to run, and nothing that compiles. It has no Python and no LLVM, so a
//! program can run where neither is: the Python extension (`pytensor-llvm`) depends on
//! it, and so does a host that links an exported program.
//!
//! * `abi`, `array`, `dtype`, `layout`: the data: the kernel ABI (arrays, buffers),
//!   arrays as Rust uses them, dtypes, what is known about strides;
//! * `runtime`: the process-wide runtime (runtime functions, thread pool) and the
//!   context of a call, and what generated code calls (`math`, `random`, `parallel`);
//! * `kernels`: writing Rust kernels, and the kernels (`linalg`, `sort`);
//! * `function`: calling a compiled program (and from C: `capi`);
//! * `testing`: calling kernels in tests.

pub mod abi;
pub mod array;
pub mod dtype;
pub mod function;
pub mod kernels;
pub mod layout;
pub mod package;
pub mod runtime;
#[cfg(test)]
pub mod testing;

/// Contents of the C header of the C API (`include/pytensor_llvm.h`).
pub const C_HEADER: &str = include_str!("../include/pytensor_llvm.h");
