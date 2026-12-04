//! LLVM types as plain data (independent of any module).

use llvm_sys::core as c;
use llvm_sys::prelude::{LLVMContextRef, LLVMTypeRef};
use pyo3::prelude::*;
use std::sync::Arc;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Ty {
    Void,
    Int(u32),
    F32,
    F64,
    Ptr,
    Struct(Arc<[Ty]>),
    Array(Arc<Ty>, u64),
    /// `<n x elem>`, of an integer or float element
    Vector(Arc<Ty>, u32),
}

impl Ty {
    pub fn is_int(&self) -> bool {
        matches!(self, Ty::Int(_))
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Ty::F32 | Ty::F64)
    }

    pub fn is_bool(&self) -> bool {
        *self == Ty::Int(1)
    }

    /// A vector of floats?
    pub fn is_float_vector(&self) -> bool {
        matches!(self, Ty::Vector(e, _) if e.is_float())
    }

    /// A float, or a vector of floats: what float arithmetic takes.
    pub fn is_float_like(&self) -> bool {
        self.is_float() || self.is_float_vector()
    }

    /// The element type of a vector; any other type is its own.
    pub fn scalar(&self) -> &Ty {
        match self {
            Ty::Vector(e, _) => e,
            t => t,
        }
    }

    /// The element types of a cast from `self` to `to`: their own for scalars, their
    /// elements for vectors of one length (casts convert element by element). None
    /// for a vector and a scalar, or vectors of different lengths.
    pub fn cast_elements<'t>(&'t self, to: &'t Ty) -> Option<(&'t Ty, &'t Ty)> {
        match (self, to) {
            (Ty::Vector(a, n), Ty::Vector(b, m)) if n == m => Some((a, b)),
            (Ty::Vector(..), _) | (_, Ty::Vector(..)) => None,
            _ => Some((self, to)),
        }
    }

    pub fn int_bits(&self) -> Option<u32> {
        match self {
            Ty::Int(b) => Some(*b),
            _ => None,
        }
    }

    pub fn float_bits(&self) -> Option<u32> {
        match self {
            Ty::F32 => Some(32),
            Ty::F64 => Some(64),
            _ => None,
        }
    }

    /// Can be held in a value (an SSA register).
    pub fn is_first_class(&self) -> bool {
        !matches!(self, Ty::Void)
    }

    /// The type of the element at `index` of an aggregate.
    pub fn member(&self, index: u32) -> Option<&Ty> {
        match self {
            Ty::Struct(fields) => fields.get(index as usize),
            Ty::Array(elem, n) if (index as u64) < *n => Some(elem),
            _ => None,
        }
    }

    pub fn to_llvm(&self, ctx: LLVMContextRef) -> LLVMTypeRef {
        // SAFETY: `ctx` is a live context; the type constructors only read their inputs.
        unsafe {
            match self {
                Ty::Void => c::LLVMVoidTypeInContext(ctx),
                Ty::Int(bits) => c::LLVMIntTypeInContext(ctx, *bits),
                Ty::F32 => c::LLVMFloatTypeInContext(ctx),
                Ty::F64 => c::LLVMDoubleTypeInContext(ctx),
                Ty::Ptr => c::LLVMPointerTypeInContext(ctx, 0),
                Ty::Struct(fields) => {
                    let mut f: Vec<LLVMTypeRef> = fields.iter().map(|t| t.to_llvm(ctx)).collect();
                    c::LLVMStructTypeInContext(ctx, f.as_mut_ptr(), f.len() as u32, 0)
                }
                Ty::Array(elem, n) => c::LLVMArrayType2(elem.to_llvm(ctx), *n),
                Ty::Vector(elem, n) => c::LLVMVectorType(elem.to_llvm(ctx), *n),
            }
        }
    }
}

impl std::fmt::Display for Ty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Ty::Void => write!(f, "void"),
            Ty::Int(b) => write!(f, "i{b}"),
            Ty::F32 => write!(f, "float"),
            Ty::F64 => write!(f, "double"),
            Ty::Ptr => write!(f, "ptr"),
            Ty::Struct(fields) => {
                write!(f, "{{ ")?;
                for (k, t) in fields.iter().enumerate() {
                    if k > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{t}")?;
                }
                write!(f, " }}")
            }
            Ty::Array(elem, n) => write!(f, "[{n} x {elem}]"),
            Ty::Vector(elem, n) => write!(f, "<{n} x {elem}>"),
        }
    }
}

/// An LLVM type.
#[pyclass(
    module = "pytensor_llvm.ir",
    name = "Type",
    frozen,
    eq,
    hash,
    from_py_object
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyType(pub Ty);

#[pymethods]
impl PyType {
    fn __repr__(&self) -> String {
        format!("ir.Type({})", self.0)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    /// An integer type of `bits` bits (1, 8, 16, 32 or 64).
    #[staticmethod]
    fn int(bits: u32) -> PyResult<Self> {
        if ![1, 8, 16, 32, 64].contains(&bits) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unsupported integer width {bits}"
            )));
        }
        Ok(PyType(Ty::Int(bits)))
    }

    /// A struct of the given field types.
    #[staticmethod]
    fn struct_(fields: Vec<PyType>) -> Self {
        PyType(Ty::Struct(fields.into_iter().map(|t| t.0).collect()))
    }

    /// An array of `n` elements.
    #[staticmethod]
    fn array(elem: PyType, n: u64) -> PyResult<Self> {
        if !elem.0.is_first_class() {
            return Err(pyo3::exceptions::PyValueError::new_err("array of void"));
        }
        Ok(PyType(Ty::Array(Arc::new(elem.0), n)))
    }

    /// A vector of `n` elements of `elem`, an integer or float type: what SIMD
    /// registers hold. Arithmetic on vectors works element by element (`b.fmul(x, y)`,
    /// `b.intrinsic(ir.Intrinsic.FmulAdd, [a, x, y])`); `b.splat`, `b.extract_element`
    /// and `b.reduce_fadd` go between vectors and scalars. For example
    /// `ir.Type.vector(ir.f64, 4)` is `<4 x double>`, one AVX register.
    #[staticmethod]
    fn vector(elem: PyType, n: u32) -> PyResult<Self> {
        if !(elem.0.is_int() || elem.0.is_float()) || n == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a vector of {n} x {}",
                elem.0
            )));
        }
        Ok(PyType(Ty::Vector(Arc::new(elem.0), n)))
    }

    /// The number of elements of a vector type (None for other types).
    #[getter]
    fn lanes(&self) -> Option<u32> {
        match &self.0 {
            Ty::Vector(_, n) => Some(*n),
            _ => None,
        }
    }

    /// The element type of a vector type; other types are their own.
    #[getter]
    fn element(&self) -> PyType {
        PyType(self.0.scalar().clone())
    }

    #[getter]
    fn is_int(&self) -> bool {
        self.0.is_int()
    }

    #[getter]
    fn is_float(&self) -> bool {
        self.0.is_float()
    }

    /// Bit width of integer and float types.
    #[getter]
    fn bits(&self) -> Option<u32> {
        self.0.int_bits().or(self.0.float_bits())
    }

    /// Field types of a struct.
    #[getter]
    fn fields(&self) -> Option<Vec<PyType>> {
        match &self.0 {
            Ty::Struct(f) => Some(f.iter().cloned().map(PyType).collect()),
            _ => None,
        }
    }
}
