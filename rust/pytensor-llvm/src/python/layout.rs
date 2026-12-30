//! Layouts (`crate::layout`) exchanged with Python as `(order, strides)`, a stride
//! being `"P"`, `"?"` or a number of bytes.

pub use crate::layout::{Layout, Stride};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

/// A layout from Python's `(order, strides)`.
pub fn layout(ob: &Bound<'_, PyAny>) -> PyResult<Layout> {
    let (order, strides): (Vec<usize>, Vec<Bound<'_, PyAny>>) = ob.extract()?;
    let strides = strides
        .iter()
        .map(|s| {
            if let Ok(n) = s.extract::<i64>() {
                return Ok(Stride::Static(n));
            }
            match s.extract::<String>()?.as_str() {
                "P" => Ok(Stride::Packed),
                "?" => Ok(Stride::Dynamic),
                other => Err(PyValueError::new_err(format!("unknown stride {other:?}"))),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    if order.len() != strides.len() {
        return Err(PyValueError::new_err("a layout needs one stride per axis"));
    }
    Ok(Layout { order, strides })
}

/// An optional layout argument (`#[pyo3(from_py_with = optional_layout)]`): None where
/// unknown.
pub fn optional_layout(ob: &Bound<'_, PyAny>) -> PyResult<Option<Layout>> {
    if ob.is_none() {
        Ok(None)
    } else {
        layout(ob).map(Some)
    }
}

/// A list of optional layouts, as the kernels' `in_layouts`
/// (`#[pyo3(from_py_with = optional_layouts)]`).
pub fn optional_layouts(ob: &Bound<'_, PyAny>) -> PyResult<Vec<Option<Layout>>> {
    ob.try_iter()?.map(|l| optional_layout(&l?)).collect()
}

/// A layout as Python's `(order, strides)`.
pub fn layout_to_py<'py>(py: Python<'py>, layout: &Layout) -> PyResult<Bound<'py, PyTuple>> {
    let strides = PyList::empty(py);
    for s in &layout.strides {
        match s {
            Stride::Packed => strides.append(PyString::new(py, "P"))?,
            Stride::Dynamic => strides.append(PyString::new(py, "?"))?,
            Stride::Static(n) => strides.append(n)?,
        }
    }
    PyTuple::new(
        py,
        [
            PyList::new(py, &layout.order)?.into_any(),
            strides.into_any(),
        ],
    )
}
