//! The Rust kernels for Python: `RustKernel` and a class per kernel, whose constructor
//! makes the kernel for the layouts of its inputs.

use super::layout::Layout;
use super::{dtype_of, err};
use crate::abi::OutputMode;
use crate::dtype::DType;
use crate::kernels::{Config, Kernel, linalg};
use numpy::PyArrayDescr;
use pyo3::PyClassInitializer;
use pyo3::prelude::*;
use std::marker::PhantomData;
use std::sync::Mutex;

/// A Rust kernel: its address and its config (owned by this object).
///
/// Every kernel is made for the layouts of its inputs (`in_layouts`, None where
/// unknown) and the number of axes of its outputs (`out_ndims`), the last two arguments
/// of each constructor: it chooses the layouts of its outputs then. The planner chooses
/// whether each output is provided or allocated (the output modes, the first argument).
/// `outputs` says both.
#[pyclass(module = "pytensor_llvm.runtime", subclass, frozen)]
pub struct RustKernel {
    address: usize,
    /// the kernel, a `K`
    kernel: Box<dyn std::any::Any + Send + Sync>,
    /// its address
    kernel_ptr: usize,
    /// a config per set of writable inputs it was asked for (`config_for`), boxed so
    /// that their addresses stay
    configs: Mutex<Vec<Box<Config>>>,
    desc: String,
    /// the mode of each output
    modes: Vec<OutputMode>,
    /// the layout of each output (`Kernel::output_layouts`)
    layouts: Vec<Layout>,
    /// `Kernel::uses_pool`
    uses_pool: bool,
}

impl RustKernel {
    /// A kernel written with `crate::kernels`: its own function, and itself as config.
    /// `modes`: what the kernel was made with.
    fn of<K: Kernel>(kernel: K, modes: Vec<OutputMode>, desc: String) -> PyResult<Self> {
        let layouts = kernel.output_layouts().to_vec();
        let uses_pool = kernel.uses_pool();
        let n = kernel.arity().1;
        if modes.len() != n || layouts.len() != n {
            return err(format!(
                "{desc}: {} output modes and {} layouts for {n} outputs",
                modes.len(),
                layouts.len()
            ));
        }
        if modes.contains(&OutputMode::View) {
            return err(format!("{desc} can't produce a view"));
        }
        let kernel: Box<K> = Box::new(kernel);
        let configs = vec![Box::new(Config::new(&*kernel, 0))];
        Ok(RustKernel {
            address: crate::kernels::address::<K>(),
            kernel_ptr: &*kernel as *const K as usize,
            kernel,
            configs: Mutex::new(configs),
            desc,
            modes,
            layouts,
            uses_pool,
        })
    }
}

/// The layouts of the outputs of a faer kernel (`linalg::faer_layouts`).
fn faer(in_layouts: &[Option<Layout>], out_ndims: &[usize]) -> Vec<Layout> {
    linalg::faer_layouts(out_ndims, in_layouts)
}

/// The layout of the one output of a kernel that has the shape of input `input`, and
/// may be written in place of it: the input's, if that is packed, else C-contiguous.
/// faer writes any strides, and copying the input into its own layout is a plain copy.
fn like_input(
    what: &str,
    in_layouts: &[Option<Layout>],
    input: usize,
    out_ndims: &[usize],
) -> PyResult<Vec<Layout>> {
    let [ndim] = out_ndims[..] else {
        return err(format!("{what}: one output, got {out_ndims:?}"));
    };
    let like = in_layouts.get(input).and_then(|l| l.as_ref());
    Ok(vec![Layout::packed_like(like, ndim)])
}

/// Exactly `N` output modes.
fn modes<const N: usize>(what: &str, modes: &[OutputMode]) -> PyResult<[OutputMode; N]> {
    modes
        .try_into()
        .or_else(|_| err(format!("{what}: {N} outputs, got {} modes", modes.len())))
}

#[pymethods]
impl RustKernel {
    #[getter]
    fn address(&self) -> usize {
        self.address
    }

    /// Pointer to the kernel's config for calls that may overwrite no input, valid
    /// while this object lives.
    #[getter]
    fn config(&self) -> usize {
        let configs = self.configs.lock().unwrap_or_else(|e| e.into_inner());
        &*configs[0] as *const Config as usize
    }

    /// Pointer to the kernel's config for calls that let it overwrite the inputs at
    /// `writable` (argument positions), valid while this object lives. A kernel whose
    /// op destroys such an input may write an output into it instead of new memory
    /// (`kernels::Outputs::from_input`); the caller passes that output in a slot.
    fn config_for(&self, writable: Vec<usize>) -> PyResult<usize> {
        let _ = &self.kernel;
        let mut mask = 0u64;
        for i in writable {
            if i >= 64 {
                return err(format!("{}: input {i} can't be writable", self.desc));
            }
            mask |= 1 << i;
        }
        let mut configs = self.configs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(config) = configs.iter().find(|c| c.writable == mask) {
            return Ok(&**config as *const Config as usize);
        }
        let config = Box::new(Config {
            kernel: self.kernel_ptr,
            writable: mask,
        });
        let address = &*config as *const Config as usize;
        configs.push(config);
        Ok(address)
    }

    fn __repr__(&self) -> String {
        self.desc.clone()
    }

    /// May the kernel run work on the runtime's thread pool?
    #[getter]
    fn uses_pool(&self) -> bool {
        self.uses_pool
    }

    /// How the kernel produces each output: `[(mode, layout)]`, mode "provided"
    /// (written into memory provided in that layout) or "allocated" (the kernel
    /// allocates it in that layout).
    fn outputs(&self) -> Vec<(&'static str, Layout)> {
        self.modes
            .iter()
            .zip(&self.layouts)
            .map(|(&mode, layout)| {
                let mode = if mode == OutputMode::Provided {
                    "provided"
                } else {
                    "allocated"
                };
                (mode, layout.clone())
            })
            .collect()
    }
}

/// `$make` with the type `$t` the float type of `dtype` (float64 or float32).
macro_rules! for_float {
    ($dtype:expr, $what:expr, $t:ident => $make:expr) => {
        match dtype_of(&$dtype)? {
            DType::Float64 => {
                type $t = f64;
                $make
            }
            DType::Float32 => {
                type $t = f32;
                $make
            }
            dt => return err(format!("{} of {dt:?}", $what)),
        }
    };
}

/// numpy's dot of vectors and matrices (faer). `out_layout`: the layout to write the
/// result in (faer writes any strides), by default faer's own, column-major. Generated
/// code computing small products itself passes the layout it would produce, so that
/// both give the same.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct Dot;

#[pymethods]
impl Dot {
    #[new]
    #[pyo3(signature = (mode, dtype, parallel, in_layouts, out_ndims, out_layout = None))]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
        out_layout: Option<Layout>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layouts = match out_layout {
            Some(layout) if out_ndims == [layout.ndim()] => vec![layout],
            Some(layout) => {
                return err(format!(
                    "Dot: an output layout of {} axes for outputs of {out_ndims:?}",
                    layout.ndim()
                ));
            }
            None => faer(&in_layouts, &out_ndims),
        };
        let k = for_float!(dtype, "Dot", T => RustKernel::of(
            linalg::Dot::<T> { parallel, mode, layouts, element: PhantomData },
            vec![mode],
            "Dot".into(),
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(Dot))
    }
}

/// Sort along `axis` (float64, float32, int64), NaNs last.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct Sort;

#[pymethods]
impl Sort {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        axis: usize,
        stable: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("Sort(axis={axis})");
        let [ndim] = out_ndims[..] else {
            return err(format!("{desc}: one output, got {out_ndims:?}"));
        };
        let layout = in_layouts.first().and_then(|l| l.as_ref());
        fn sort<T: crate::kernels::sort::Sortable>(
            mode: OutputMode,
            axis: usize,
            stable: bool,
            layout: Option<&Layout>,
            ndim: usize,
            desc: String,
        ) -> PyResult<RustKernel> {
            RustKernel::of(
                crate::kernels::sort::Sort::<T>::new(mode, axis, stable, layout, ndim),
                vec![mode],
                desc,
            )
        }
        let k = match dtype_of(&dtype)? {
            DType::Float64 => sort::<f64>(mode, axis, stable, layout, ndim, desc)?,
            DType::Float32 => sort::<f32>(mode, axis, stable, layout, ndim, desc)?,
            DType::Int64 => sort::<i64>(mode, axis, stable, layout, ndim, desc)?,
            dt => return err(format!("Sort of {dt:?}")),
        };
        Ok(PyClassInitializer::from(k).add_subclass(Sort))
    }
}

/// Cholesky factor (faer), LAPACK potrf semantics: NaN if not positive definite.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct Cholesky;

#[pymethods]
impl Cholesky {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        lower: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("Cholesky(lower={lower})");
        let layouts = like_input("Cholesky", &in_layouts, 0, &out_ndims)?;
        let k = for_float!(dtype, "Cholesky", T => RustKernel::of(
            linalg::Cholesky::<T> { parallel, mode, layouts, lower, element: PhantomData },
            vec![mode],
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(Cholesky))
    }
}

/// Triangular solve (faer), LAPACK trtrs semantics: NaN if the diagonal has a zero.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct SolveTriangular;

#[pymethods]
impl SolveTriangular {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        lower: bool,
        unit_diagonal: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("SolveTriangular(lower={lower}, unit_diagonal={unit_diagonal})");
        let layouts = like_input("SolveTriangular", &in_layouts, 1, &out_ndims)?;
        let k = for_float!(dtype, "SolveTriangular", T => RustKernel::of(
            linalg::SolveTriangular::<T> {
                parallel,
                mode,
                layouts,
                lower,
                unit_diagonal,
                element: PhantomData,
            },
            vec![mode],
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(SolveTriangular))
    }
}

/// Solve (faer), scipy.linalg.solve semantics: NaN if A is singular. `assume_a`:
/// "gen", "sym" or "pos".
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct Solve;

#[pymethods]
impl Solve {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        assume_a: &str,
        lower: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let assume = match assume_a {
            "gen" => linalg::Assume::General,
            "sym" => linalg::Assume::Symmetric { lower },
            "pos" => linalg::Assume::PositiveDefinite { lower },
            other => return err(format!("Solve: assume_a={other:?} is not supported")),
        };
        let desc = format!("Solve(assume_a={assume_a}, lower={lower})");
        let layouts = like_input("Solve", &in_layouts, 1, &out_ndims)?;
        let k = for_float!(dtype, "Solve", T => RustKernel::of(
            linalg::Solve::<T> { parallel, mode, layouts, assume, element: PhantomData },
            vec![mode],
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(Solve))
    }
}

/// Solve with a Cholesky factor (faer), LAPACK potrs semantics.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct CholeskySolve;

#[pymethods]
impl CholeskySolve {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        lower: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("CholeskySolve(lower={lower})");
        let layouts = like_input("CholeskySolve", &in_layouts, 1, &out_ndims)?;
        let k = for_float!(dtype, "CholeskySolve", T => RustKernel::of(
            linalg::CholeskySolve::<T> { parallel, mode, layouts, lower, element: PhantomData },
            vec![mode],
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(CholeskySolve))
    }
}

/// Matrix inverse (faer LU): fails for a singular matrix, as numpy.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct MatrixInverse;

#[pymethods]
impl MatrixInverse {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layouts = like_input("MatrixInverse", &in_layouts, 0, &out_ndims)?;
        let k = for_float!(dtype, "MatrixInverse", T => RustKernel::of(
            linalg::MatrixInverse::<T> { parallel, mode, layouts, element: PhantomData },
            vec![mode],
            "MatrixInverse".into(),
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(MatrixInverse))
    }
}

/// Determinant (faer LU).
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct Det;

#[pymethods]
impl Det {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layouts = faer(&in_layouts, &out_ndims);
        let k = for_float!(dtype, "Det", T => RustKernel::of(
            linalg::Det::<T> { parallel, mode, layouts, element: PhantomData },
            vec![mode],
            "Det".into(),
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(Det))
    }
}

/// Sign and log of the absolute determinant (faer LU).
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct SLogDet;

#[pymethods]
impl SLogDet {
    #[new]
    fn new(
        modes: Vec<OutputMode>,
        dtype: Bound<'_, PyArrayDescr>,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layouts = faer(&in_layouts, &out_ndims);
        let fixed = self::modes::<2>("SLogDet", &modes)?;
        let k = for_float!(dtype, "SLogDet", T => RustKernel::of(
            linalg::SLogDet::<T> { parallel, modes: fixed, layouts, element: PhantomData },
            modes,
            "SLogDet".into(),
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(SLogDet))
    }
}

/// LU factorization as LAPACK getrf (faer): (LU, pivots), NaN if singular.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct LUFactor;

#[pymethods]
impl LUFactor {
    #[new]
    fn new(
        modes: Vec<OutputMode>,
        dtype: Bound<'_, PyArrayDescr>,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layouts = faer(&in_layouts, &out_ndims);
        let fixed = self::modes::<2>("LUFactor", &modes)?;
        let k = for_float!(dtype, "LUFactor", T => RustKernel::of(
            linalg::LUFactor::<T> { parallel, modes: fixed, layouts, element: PhantomData },
            modes,
            "LUFactor".into(),
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(LUFactor))
    }
}

/// LU decomposition as scipy.linalg.lu (faer). `form`: "matrix" (P, L, U), "indices"
/// (p, L, U) or "permute_l" (PL, U).
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct LU;

#[pymethods]
impl LU {
    #[new]
    fn new(
        modes: Vec<OutputMode>,
        dtype: Bound<'_, PyArrayDescr>,
        form: &str,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let form = match form {
            "matrix" => linalg::LuForm::Matrix,
            "indices" => linalg::LuForm::Indices,
            "permute_l" => linalg::LuForm::PermuteL,
            other => return err(format!("LU: unknown form {other:?}")),
        };
        let desc = format!("LU({form:?})");
        let layouts = faer(&in_layouts, &out_ndims);
        let k = for_float!(dtype, "LU", T => RustKernel::of(
            linalg::LU::<T> { parallel, modes: modes.clone(), layouts, form, element: PhantomData },
            modes,
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(LU))
    }
}

/// The permutation of LAPACK pivots (int32 or int64), as int64.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct PivotToPermutations;

#[pymethods]
impl PivotToPermutations {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        inverse: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("PivotToPermutations(inverse={inverse})");
        // The result is a vector: there is only one order.
        let layouts = faer(&in_layouts, &out_ndims);
        fn make<I: crate::kernels::Element + TryInto<usize>>(
            mode: OutputMode,
            layouts: Vec<Layout>,
            inverse: bool,
            desc: String,
        ) -> PyResult<RustKernel> {
            RustKernel::of(
                linalg::PivotToPermutations::<I> {
                    mode,
                    layouts,
                    inverse,
                    element: PhantomData,
                },
                vec![mode],
                desc,
            )
        }
        let k = match dtype_of(&dtype)? {
            DType::Int32 => make::<i32>(mode, layouts, inverse, desc)?,
            DType::Int64 => make::<i64>(mode, layouts, inverse, desc)?,
            dt => return err(format!("PivotToPermutations of {dt:?}")),
        };
        Ok(PyClassInitializer::from(k).add_subclass(PivotToPermutations))
    }
}

/// Symmetric eigendecomposition (faer): eigenvalues ascending, and eigenvectors if
/// `vectors` (Eigh) or not (Eigvalsh).
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct Eigh;

#[pymethods]
impl Eigh {
    #[new]
    fn new(
        modes: Vec<OutputMode>,
        dtype: Bound<'_, PyArrayDescr>,
        lower: bool,
        vectors: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("Eigh(lower={lower}, vectors={vectors})");
        let layouts = faer(&in_layouts, &out_ndims);
        let k = for_float!(dtype, "Eigh", T => RustKernel::of(
            linalg::Eigh::<T> {
                parallel,
                modes: modes.clone(),
                layouts,
                lower,
                vectors,
                element: PhantomData,
            },
            modes,
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(Eigh))
    }
}

/// Singular value decomposition (faer), numpy.linalg.svd semantics.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct SVD;

#[pymethods]
impl SVD {
    #[new]
    fn new(
        modes: Vec<OutputMode>,
        dtype: Bound<'_, PyArrayDescr>,
        full_matrices: bool,
        compute_uv: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("SVD(full_matrices={full_matrices}, compute_uv={compute_uv})");
        let layouts = faer(&in_layouts, &out_ndims);
        let k = for_float!(dtype, "SVD", T => RustKernel::of(
            linalg::Svd::<T> {
                parallel,
                modes: modes.clone(),
                layouts,
                full_matrices,
                compute_uv,
                element: PhantomData,
            },
            modes,
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(SVD))
    }
}

/// QR decomposition without pivoting (faer). `mode`: "full", "economic" or "r".
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct QR;

#[pymethods]
impl QR {
    #[new]
    fn new(
        modes: Vec<OutputMode>,
        dtype: Bound<'_, PyArrayDescr>,
        mode: &str,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let qr_mode = match mode {
            "full" => linalg::QrMode::Full,
            "economic" => linalg::QrMode::Economic,
            "r" => linalg::QrMode::R,
            other => return err(format!("QR: mode={other:?} is not supported")),
        };
        let desc = format!("QR(mode={mode})");
        let layouts = faer(&in_layouts, &out_ndims);
        let k = for_float!(dtype, "QR", T => RustKernel::of(
            linalg::Qr::<T> {
                parallel,
                modes: modes.clone(),
                layouts,
                mode: qr_mode,
                element: PhantomData,
            },
            modes,
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(QR))
    }
}

/// Pseudo-inverse (faer SVD, or symmetric eigendecomposition if `hermitian`), as
/// numpy.linalg.pinv.
#[pyclass(module = "pytensor_llvm.runtime", extends = RustKernel, frozen)]
pub struct MatrixPinv;

#[pymethods]
impl MatrixPinv {
    #[new]
    fn new(
        mode: OutputMode,
        dtype: Bound<'_, PyArrayDescr>,
        hermitian: bool,
        parallel: bool,
        in_layouts: Vec<Option<Layout>>,
        out_ndims: Vec<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let desc = format!("MatrixPinv(hermitian={hermitian})");
        let layouts = faer(&in_layouts, &out_ndims);
        let k = for_float!(dtype, "MatrixPinv", T => RustKernel::of(
            linalg::MatrixPinv::<T> { parallel, mode, layouts, hermitian, element: PhantomData },
            vec![mode],
            desc,
        )?);
        Ok(PyClassInitializer::from(k).add_subclass(MatrixPinv))
    }
}
