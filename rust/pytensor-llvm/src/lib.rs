#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]
//! Native code generation for PyTensor's LLVM backend (`pytensor/link/llvm`), and its
//! Python extension.
//!
//! The runtime, everything compiled programs need to run, is its own crate
//! (`pytensor-llvm-runtime`); its modules are re-exported here:
//! * `abi`, `array`, `dtype`, `layout`: the data: the kernel ABI (arrays, buffers),
//!   arrays as Rust uses them, dtypes, what is known about strides;
//! * `runtime`: the process-wide runtime (runtime functions, thread pool) and the
//!   context of a call, and what generated code calls (`math`, `random`, `parallel`);
//! * `kernels`: writing Rust kernels, and the kernels (`linalg`, `sort`);
//! * `function`: calling a compiled program (and from C: `capi`).
//!
//! This crate:
//! * `ir` (Python: `pytensor_llvm.ir`): the IR builder Python generates code with,
//!   modules, compilation;
//! * `jit`: the process-wide JIT and LLVM setup (`target`), perf maps (`perf`);
//! * `python` (Python: `pytensor_llvm.runtime`): compiled functions and Rust kernels
//!   for Python.

use pyo3::prelude::*;

pub use pytensor_llvm_runtime::{abi, array, dtype, function, kernels, layout, runtime};

pub mod ir;
pub mod jit;
pub mod python;

/// Contents of the C header (`runtime/include/pytensor_llvm.h`).
#[pyfunction]
fn c_header() -> &'static str {
    pytensor_llvm_runtime::C_HEADER
}

#[pyfunction]
fn llvm_version() -> String {
    let (mut a, mut b, mut c) = (0, 0, 0);
    // SAFETY: plain out-parameters.
    unsafe { llvm_sys::core::LLVMGetVersion(&mut a, &mut b, &mut c) };
    format!("{a}.{b}.{c}")
}

#[pymodule]
fn pytensor_llvm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(llvm_version, m)?)?;
    m.add_function(wrap_pyfunction!(c_header, m)?)?;
    m.add("ABI_VERSION", abi::ABI_VERSION)?;
    m.add("RUNTIME_SYMBOL", abi::RUNTIME_SYMBOL)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    let ir_mod = PyModule::new(m.py(), "ir")?;
    ir::register(&ir_mod)?;
    m.add_submodule(&ir_mod)?;
    m.py()
        .import("sys")?
        .getattr("modules")?
        .set_item("pytensor_llvm.ir", &ir_mod)?;
    let runtime_mod = PyModule::new(m.py(), "runtime")?;
    python::register(&runtime_mod)?;
    m.add_submodule(&runtime_mod)?;
    m.py()
        .import("sys")?
        .getattr("modules")?
        .set_item("pytensor_llvm.runtime", &runtime_mod)?;
    // the process-wide runtime
    m.add_function(wrap_pyfunction!(python::set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(python::threads, m)?)?;
    Ok(())
}
