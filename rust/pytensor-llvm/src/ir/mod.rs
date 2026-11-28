//! `pytensor_llvm.ir`: a small LLVM IR builder for Python.
//!
//! Code generation happens in Python (one dispatch function per PyTensor op); this
//! module gives it modules, functions, values and a checked instruction builder, and
//! compiles finished modules into the JIT.

pub mod builder;
pub mod debug;
pub mod module;
pub mod testing;
pub mod ty;

use pyo3::prelude::*;
use ty::{PyType, Ty};

/// The SIMD registers of the JIT's target, `(width in bits, number of registers)`:
/// `(256, 16)` on x86-64 with AVX2, `(512, 32)` with AVX-512. Emitters that keep tiles
/// of a computation in registers size them with it. The code they generate is for this
/// target, which is part of the object cache's key.
#[pyfunction]
fn target_simd() -> (u32, u32) {
    crate::jit::target::simd()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyType>()?;
    m.add_class::<module::Module>()?;
    m.add_class::<module::Function>()?;
    m.add_class::<module::Value>()?;
    m.add_class::<module::CompiledModule>()?;
    m.add_class::<module::Inline>()?;
    m.add_class::<builder::Builder>()?;
    m.add_class::<builder::Loop>()?;
    m.add_class::<builder::If>()?;
    m.add_class::<builder::Else>()?;
    m.add_class::<builder::ICmp>()?;
    m.add_class::<builder::FCmp>()?;
    m.add_class::<builder::Intrinsic>()?;
    m.add_class::<builder::Libm>()?;
    m.add_class::<builder::Rng>()?;
    m.add_class::<builder::Parallel>()?;
    m.add_class::<builder::RustMath>()?;
    for (name, t) in [
        ("void", Ty::Void),
        ("i1", Ty::Int(1)),
        ("i8", Ty::Int(8)),
        ("i16", Ty::Int(16)),
        ("i32", Ty::Int(32)),
        ("i64", Ty::Int(64)),
        ("f32", Ty::F32),
        ("f64", Ty::F64),
        ("ptr", Ty::Ptr),
    ] {
        m.add(name, PyType(t))?;
    }
    m.add_function(wrap_pyfunction!(testing::call_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(target_simd, m)?)?;
    m.add_function(wrap_pyfunction!(module::compile_many, m)?)?;
    Ok(())
}
