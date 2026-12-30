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

use crate::jit::target::Target;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;
use ty::{PyType, Ty};

/// What code is generated for (`crate::jit::target::Target`): `Target.host()`, the
/// default, or e.g. `Target(cpu="x86-64-v3")`. Every module has one
/// (`Module(..., target=...)`, `Module.target`); emitters whose code depends on it read
/// it there, e.g. Dot sizes its tiles with `simd`. Targets are equal if they generate
/// the same code, and hashable.
#[pyclass(module = "pytensor_llvm.ir", name = "Target", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyTarget(pub Arc<Target>);

#[pymethods]
impl PyTarget {
    /// `triple` default the host's; `cpu` and `features` default the host's for the
    /// host's triple, else "generic" and none. `vector_variants`: the libmvec variants
    /// (VFABI ISA letter, f64 lanes) calls may be vectorized to, default libmvec's for
    /// the architecture and features if the target runs here, else none. Fails if
    /// LLVM can't generate code for the target.
    #[new]
    #[pyo3(signature = (triple = None, cpu = None, features = None, vector_variants = None))]
    fn new(
        triple: Option<&str>,
        cpu: Option<&str>,
        features: Option<&str>,
        vector_variants: Option<Vec<(char, u32)>>,
    ) -> PyResult<Self> {
        Target::new(triple, cpu, features, vector_variants)
            .map(|t| PyTarget(Arc::new(t)))
            .map_err(PyValueError::new_err)
    }

    /// The host, with its CPU and features: the default target.
    #[staticmethod]
    fn host() -> Self {
        PyTarget(Target::host().clone())
    }

    /// WebAssembly with 32-bit pointers (`wasm32-unknown-unknown`, with SIMD), for
    /// packages that run in a browser. Code for it can only be exported.
    #[staticmethod]
    fn wasm32() -> PyResult<Self> {
        Target::wasm32()
            .map(|t| PyTarget(Arc::new(t)))
            .map_err(PyValueError::new_err)
    }

    /// The integer type of C's `size_t` (Rust's `usize`): i64 or i32, by the pointer
    /// width. Lengths passed to the runtime have it, e.g. those of a kernel loader.
    #[getter]
    fn size_t(&self) -> PyType {
        PyType(Ty::Int(self.0.pointer_bits))
    }

    /// The byte offset of each field of the kernel ABI's array (`PtArray`) on this
    /// target: `data`, `shape`, `strides`, `owner` (pointers), `ndim`, `dtype`,
    /// `flags` (i32), e.g. `{"data": 0, "shape": 8, ...}` with 64-bit pointers.
    #[getter]
    fn ptarray_offsets(&self) -> std::collections::HashMap<&'static str, u64> {
        self.0.ptarray_layout().0.into_iter().collect()
    }

    /// The size in bytes of the kernel ABI's array on this target: 48 with 64-bit
    /// pointers, 28 with 32-bit ones.
    #[getter]
    fn ptarray_size(&self) -> u64 {
        self.0.ptarray_layout().1
    }

    #[getter]
    fn triple(&self) -> &str {
        &self.0.triple
    }

    #[getter]
    fn cpu(&self) -> &str {
        &self.0.cpu
    }

    #[getter]
    fn features(&self) -> &str {
        &self.0.features
    }

    #[getter]
    fn pointer_bits(&self) -> u32 {
        self.0.pointer_bits
    }

    /// The SIMD registers code should be written for, `(width in bits, number of
    /// registers)`: `(256, 16)` on x86-64 with AVX2, `(512, 32)` with AVX-512.
    #[getter]
    fn simd(&self) -> (u32, u32) {
        self.0.simd
    }

    #[getter]
    fn vector_variants(&self) -> Vec<(char, u32)> {
        self.0.vector_variants.clone()
    }

    /// Can code for it be linked into this process (`Module.compile`)?
    #[getter]
    fn runs_here(&self) -> bool {
        self.0.runs_here
    }

    fn __repr__(&self) -> String {
        format!("Target({:?}, cpu={:?})", self.0.triple, self.0.cpu)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyType>()?;
    m.add_class::<module::Module>()?;
    m.add_class::<module::Function>()?;
    m.add_class::<module::Value>()?;
    m.add_class::<module::CompiledModule>()?;
    m.add_class::<module::ObjectFile>()?;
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
    m.add_class::<PyTarget>()?;
    m.add_function(wrap_pyfunction!(module::compile_many, m)?)?;
    m.add_function(wrap_pyfunction!(module::export_object, m)?)?;
    Ok(())
}
