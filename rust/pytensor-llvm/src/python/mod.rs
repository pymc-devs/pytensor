//! `pytensor_llvm.runtime`: compiled functions (`function`) and Rust kernels
//! (`kernels`) for Python, the threads of the runtime, and the addresses C callers and
//! numba kernels need.

mod function;
mod kernels;
pub mod layout;

use self::function::Function;
use self::kernels::*;
use crate::dtype::DType;
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

pub(crate) fn err<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(PyValueError::new_err(msg.into()))
}

pub(crate) fn dtype_of(d: &Bound<'_, PyArrayDescr>) -> PyResult<DType> {
    DType::from_numpy(d.kind(), d.itemsize())
        .ok_or_else(|| PyTypeError::new_err(format!("dtype {d} is not supported")))
}

pub(crate) fn descr<'py>(py: Python<'py>, dt: DType) -> Bound<'py, PyArrayDescr> {
    match dt {
        DType::Float64 => numpy::dtype::<f64>(py),
        DType::Float32 => numpy::dtype::<f32>(py),
        DType::Int64 => numpy::dtype::<i64>(py),
        DType::Int32 => numpy::dtype::<i32>(py),
        DType::Int16 => numpy::dtype::<i16>(py),
        DType::Int8 => numpy::dtype::<i8>(py),
        DType::Uint8 => numpy::dtype::<u8>(py),
        DType::Bool => numpy::dtype::<bool>(py),
        DType::Uint16 => numpy::dtype::<u16>(py),
        DType::Uint32 => numpy::dtype::<u32>(py),
        DType::Uint64 => numpy::dtype::<u64>(py),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use crate::runtime::{
        ERR_ARGUMENT, ERR_ASSERTION, ERR_INDEX, ERR_LINALG, ERR_RUNTIME, ERR_VALUE, PT_RECOVERABLE,
    };
    m.add("ERR_RUNTIME", ERR_RUNTIME)?;
    m.add("ERR_VALUE", ERR_VALUE)?;
    m.add("ERR_INDEX", ERR_INDEX)?;
    m.add("ERR_LINALG", ERR_LINALG)?;
    m.add("ERR_ASSERTION", ERR_ASSERTION)?;
    m.add("ERR_ARGUMENT", ERR_ARGUMENT)?;
    m.add("PT_RECOVERABLE", PT_RECOVERABLE)?;
    let offsets = pyo3::types::PyDict::new(m.py());
    for (name, offset) in crate::runtime::PtRuntime::offsets() {
        offsets.set_item(name, offset)?;
    }
    m.add("RUNTIME_OFFSETS", offsets)?;
    // The kernel ABI's array, for code that builds or reads one (generated code, the
    // numba wrapper): its size, the byte offset of each field, and the bits of `flags`.
    use crate::abi::{PT_OWNED, PT_PROVIDED, PT_SCRATCH, PT_WANT_SCRATCH, PtArray};
    use std::mem::offset_of;
    let fields = pyo3::types::PyDict::new(m.py());
    for (name, offset) in [
        ("data", offset_of!(PtArray, data)),
        ("shape", offset_of!(PtArray, shape)),
        ("strides", offset_of!(PtArray, strides)),
        ("owner", offset_of!(PtArray, owner)),
        ("ndim", offset_of!(PtArray, ndim)),
        ("dtype", offset_of!(PtArray, dtype)),
        ("flags", offset_of!(PtArray, flags)),
    ] {
        fields.set_item(name, offset)?;
    }
    m.add("PTARRAY_OFFSETS", fields)?;
    m.add("PTARRAY_SIZE", size_of::<PtArray>())?;
    m.add("PT_WANT_SCRATCH", PT_WANT_SCRATCH)?;
    m.add("PT_OWNED", PT_OWNED)?;
    m.add("PT_SCRATCH", PT_SCRATCH)?;
    m.add("PT_PROVIDED", PT_PROVIDED)?;
    m.add_class::<RustKernel>()?;
    m.add_class::<Dot>()?;
    m.add_class::<Sort>()?;
    m.add_class::<Cholesky>()?;
    m.add_class::<SolveTriangular>()?;
    m.add_class::<Solve>()?;
    m.add_class::<CholeskySolve>()?;
    m.add_class::<MatrixInverse>()?;
    m.add_class::<Det>()?;
    m.add_class::<SLogDet>()?;
    m.add_class::<LUFactor>()?;
    m.add_class::<LU>()?;
    m.add_class::<PivotToPermutations>()?;
    m.add_class::<Eigh>()?;
    m.add_class::<SVD>()?;
    m.add_class::<QR>()?;
    m.add_class::<MatrixPinv>()?;
    m.add_class::<Function>()?;
    m.add_function(wrap_pyfunction!(c_api_table, m)?)?;
    m.add_function(wrap_pyfunction!(function::save_function_signature, m)?)?;
    m.add_function(wrap_pyfunction!(numba_entry, m)?)?;
    Ok(())
}

/// The address of the kernel that runs a numba kernel: the task's config is the address
/// of the numba cfunc (`kernel::numba_entry`).
#[pyfunction]
fn numba_entry() -> usize {
    crate::kernels::numba_entry as *const () as usize
}

/// The address of the `PtFunctionApi` table for functions from `Function.c_function()`
/// (header: `pytensor_llvm.c_header()`).
#[pyfunction]
fn c_api_table() -> usize {
    &crate::function::capi::API as *const _ as usize
}

/// Choose the number of threads parallel loops use (process-wide; only before the
/// first parallel loop runs). Default: `PYTENSOR_LLVM_THREADS`, else one per CPU.
#[pyfunction]
pub fn set_threads(n: usize) -> PyResult<()> {
    crate::runtime::runtime()
        .set_threads(n)
        .map_err(PyRuntimeError::new_err)
}

/// The number of threads parallel loops use.
#[pyfunction]
pub fn threads() -> usize {
    crate::runtime::runtime().threads()
}
