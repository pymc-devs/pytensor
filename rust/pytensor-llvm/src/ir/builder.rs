//! The instruction builder.
//!
//! Every method checks its operands before calling LLVM: values must come from this
//! module and function, have the right types, and the current block must be open.
//! LLVM's own checks are assertions, which release builds don't have.
//!
//! Operands may be Python literals (`b.add(i, 1)`, `b.select(c, x, 0.0)`): a literal
//! takes the type of the other operand, or the type the method asks for (`b.loop(4)`).
//!
//! Integer arithmetic simplifies what it can see: constants fold (LLVM's builder does
//! that), and so do `x + 0`, `x * 1`, `x * 0`, `x & 0`, a select on a constant
//! condition, ... The result of such a call may be one of its operands or a constant
//! (`value.const_int`), which is how emitters keep static shapes static.

use super::module::{Function, Handle, ModuleState, Shared, Value, add_fn_attr, cstring, err};
use super::ty::{PyType, Ty};
use llvm_sys::core as c;
use llvm_sys::prelude::{
    LLVMBasicBlockRef, LLVMBuilderRef, LLVMMetadataRef, LLVMTypeRef, LLVMValueRef,
};
use llvm_sys::{LLVMIntPredicate as IP, LLVMRealPredicate as RP};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::cell::{Cell, RefCell};
use std::ops::Deref;
use std::sync::Arc;

type BuildFn = unsafe extern "C" fn(
    LLVMBuilderRef,
    LLVMValueRef,
    LLVMValueRef,
    *const std::ffi::c_char,
) -> LLVMValueRef;
type CastFn = unsafe extern "C" fn(
    LLVMBuilderRef,
    LLVMValueRef,
    LLVMTypeRef,
    *const std::ffi::c_char,
) -> LLVMValueRef;

const NONAME: *const std::ffi::c_char = c"".as_ptr();

/// An operand: a value, or a Python literal that becomes a constant of the type the
/// operation needs (the other operand's type, or the one the method asks for).
#[derive(FromPyObject)]
pub enum Operand {
    Value(Value),
    Bool(bool),
    Int(i128),
    Float(f64),
}

impl Operand {
    fn ty(&self) -> Option<&Ty> {
        match self {
            Operand::Value(v) => Some(&v.ty),
            _ => None,
        }
    }
}

/// The values a body returned: None (no values), one value, or a sequence of values.
fn values_of(py: Python<'_>, r: Py<PyAny>) -> PyResult<Vec<Value>> {
    let r = r.bind(py);
    if r.is_none() {
        return Ok(vec![]);
    }
    if let Ok(v) = r.extract::<Value>() {
        return Ok(vec![v]);
    }
    r.extract()
}

const FAST: u32 = llvm_sys::LLVMFastMathAllowReassoc
    | llvm_sys::LLVMFastMathNoSignedZeros
    | llvm_sys::LLVMFastMathAllowReciprocal
    | llvm_sys::LLVMFastMathAllowContract
    | llvm_sys::LLVMFastMathApproxFunc;

#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ICmp {
    EQ,
    NE,
    SLT,
    SLE,
    SGT,
    SGE,
    ULT,
    ULE,
    UGT,
    UGE,
}

#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FCmp {
    /// ordered: false if either operand is NaN
    OEQ,
    ONE,
    OLT,
    OLE,
    OGT,
    OGE,
    /// unordered: true if either operand is NaN
    UEQ,
    UNE,
    ULT,
    ULE,
    UGT,
    UGE,
    /// neither is NaN
    ORD,
    /// either is NaN
    UNO,
}

/// LLVM intrinsics on floats (overloaded on the operand type).
///
/// Functions that have libmvec SIMD variants (exp, log, sin, pow, ...) are in `Libm`
/// instead: LLVM no longer maps vectorized intrinsics to libmvec, only calls that carry a
/// `vector-function-abi-variant` attribute get vectorized.
#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Intrinsic {
    Sqrt,
    Floor,
    Ceil,
    Trunc,
    RoundEven,
    Round,
    Fabs,
    Maximum,
    Minimum,
    Copysign,
    Fma,
    /// `a * b + c`, fused where the target has fused multiply-adds. `Fma` always
    /// fuses, so it is a slow library call where the target hasn't them.
    FmulAdd,
}

impl Intrinsic {
    fn name(self) -> &'static str {
        match self {
            Intrinsic::Sqrt => "llvm.sqrt",
            Intrinsic::Floor => "llvm.floor",
            Intrinsic::Ceil => "llvm.ceil",
            Intrinsic::Trunc => "llvm.trunc",
            Intrinsic::RoundEven => "llvm.roundeven",
            Intrinsic::Round => "llvm.round",
            Intrinsic::Fabs => "llvm.fabs",

            Intrinsic::Maximum => "llvm.maximum",
            Intrinsic::Minimum => "llvm.minimum",
            Intrinsic::Copysign => "llvm.copysign",
            Intrinsic::Fma => "llvm.fma",
            Intrinsic::FmulAdd => "llvm.fmuladd",
        }
    }

    fn arity(self) -> usize {
        match self {
            Intrinsic::Maximum | Intrinsic::Minimum | Intrinsic::Copysign => 2,
            Intrinsic::Fma | Intrinsic::FmulAdd => 3,
            _ => 1,
        }
    }
}

/// Random numbers from the call context (the runtime functions `ptl_rt_rng_*`,
/// `crate::runtime::random`).
#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rng {
    /// () -> i64: 64 random bits
    U64,
    /// () -> f64 on [0, 1)
    Uniform,
    /// () -> f64, standard normal
    Normal,
    /// (ptr out, i64 n): n uniforms on [0, 1)
    FillUniform,
    /// (ptr out, i64 n): n standard normals
    FillNormal,
    /// (f64 shape) -> f64, scale 1
    Gamma,
    /// (f64 a, f64 b) -> f64
    Beta,
    /// (f64 rate) -> i64
    Poisson,
    /// (i64 n, f64 p) -> i64
    Binomial,
}

impl Rng {
    fn signature(self) -> (&'static str, Vec<Ty>, Ty) {
        use Ty::*;
        match self {
            Rng::U64 => ("ptl_rt_rng_u64", vec![], Int(64)),
            Rng::Uniform => ("ptl_rt_rng_uniform", vec![], F64),
            Rng::Normal => ("ptl_rt_rng_normal", vec![], F64),
            Rng::FillUniform => ("ptl_rt_rng_fill_uniform", vec![Ptr, Int(64)], Void),
            Rng::FillNormal => ("ptl_rt_rng_fill_normal", vec![Ptr, Int(64)], Void),
            Rng::Gamma => ("ptl_rt_rng_gamma", vec![F64], F64),
            Rng::Beta => ("ptl_rt_rng_beta", vec![F64, F64], F64),
            Rng::Poisson => ("ptl_rt_rng_poisson", vec![F64], Int(64)),
            Rng::Binomial => ("ptl_rt_rng_binomial", vec![Int(64), F64], Int(64)),
        }
    }
}

/// libm functions (glibc). All have SIMD variants in libmvec, which we advertise.
#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Libm {
    Exp,
    Exp2,
    Log,
    Log2,
    Log10,
    Sin,
    Cos,
    Pow,
    Expm1,
    Log1p,
    Tan,
    Tanh,
    Sinh,
    Cosh,
    Asin,
    Acos,
    Atan,
    Asinh,
    Acosh,
    Atanh,
    Atan2,
    Erf,
    Erfc,
}

impl Libm {
    fn c_name(self) -> &'static str {
        match self {
            Libm::Exp => "exp",
            Libm::Exp2 => "exp2",
            Libm::Log => "log",
            Libm::Log2 => "log2",
            Libm::Log10 => "log10",
            Libm::Sin => "sin",
            Libm::Cos => "cos",
            Libm::Pow => "pow",
            Libm::Expm1 => "expm1",
            Libm::Log1p => "log1p",
            Libm::Tan => "tan",
            Libm::Tanh => "tanh",
            Libm::Sinh => "sinh",
            Libm::Cosh => "cosh",
            Libm::Asin => "asin",
            Libm::Acos => "acos",
            Libm::Atan => "atan",
            Libm::Asinh => "asinh",
            Libm::Acosh => "acosh",
            Libm::Atanh => "atanh",
            Libm::Atan2 => "atan2",
            Libm::Erf => "erf",
            Libm::Erfc => "erfc",
        }
    }

    fn arity(self) -> usize {
        if matches!(self, Libm::Atan2 | Libm::Pow) {
            2
        } else {
            1
        }
    }

    fn has_vector_variant(self) -> bool {
        !matches!(self, Libm::Erf | Libm::Erfc)
    }
}

/// Scalar functions precompiled in Rust.
#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RustMath {
    GammaLn,
    Gamma,
    Psi,
    Erfcx,
}

impl RustMath {
    fn symbol(self, f32: bool) -> &'static str {
        match (self, f32) {
            (RustMath::GammaLn, false) => "ptl_gammaln_f64",
            (RustMath::GammaLn, true) => "ptl_gammaln_f32",
            (RustMath::Gamma, false) => "ptl_gamma_f64",
            (RustMath::Gamma, true) => "ptl_gamma_f32",
            (RustMath::Psi, false) => "ptl_psi_f64",
            (RustMath::Psi, true) => "ptl_psi_f32",
            (RustMath::Erfcx, false) => "ptl_erfcx_f64",
            (RustMath::Erfcx, true) => "ptl_erfcx_f32",
        }
    }
}

/// Builds the body of one function: its module and its index in the module's builders.
#[pyclass(module = "pytensor_llvm.ir", frozen)]
pub struct Builder {
    m: Arc<Shared>,
    index: usize,
}

/// The state of a `Builder`, in its module's state (`ModuleState::builders`).
pub struct BuilderState {
    b: LLVMBuilderRef,
    /// positioned before the entry block's terminator of the current function: allocas
    /// go there
    allocas: Cell<LLVMBuilderRef>,
    /// the function code goes into: the builder's own, or the body of the innermost open
    /// parallel region (`b.parallel`)
    func: Cell<LLVMValueRef>,
    ret: RefCell<Ty>,
    /// blocks of open `with` contexts, innermost last (for error messages)
    depth: RefCell<usize>,
    /// open parallel regions, innermost last
    regions: RefCell<Vec<Region>>,
    /// alias information for this function's array accesses (`alias_domain`)
    alias: RefCell<Option<AliasInfo>>,
    /// the `if` that just ended: its conditional branch and the block after it.
    /// `else_` may follow while nothing was added there.
    last_if: Cell<Option<(LLVMValueRef, LLVMBasicBlockRef)>>,
    /// float instructions get only `contract`, not the module's fast-math flags
    strict_fp: Cell<bool>,
}

/// Alias information of a node function: pointers into arrays (`mark_array`, and
/// everything derived from them by GEPs or captured into parallel bodies) carry an alias
/// scope, the scopes they don't alias, and type-based (TBAA) tags per accessed type. Domain and TBAA root are per function: claims never cross
/// node functions, which may share memory (inlined into one unit) in other dtypes.
struct AliasInfo {
    domain: LLVMMetadataRef,
    tbaa_root: LLVMMetadataRef,
    prefix: String,
    scopes: std::collections::HashMap<String, LLVMMetadataRef>,
    tbaa: std::collections::HashMap<Ty, LLVMValueRef>,
    /// raw pointer -> (alias.scope list, noalias list)
    arrays: std::collections::HashMap<usize, (LLVMValueRef, LLVMValueRef)>,
}

/// An open parallel region: its body function, and how to get back to its parent.
struct Region {
    parent_func: LLVMValueRef,
    parent_allocas: LLVMBuilderRef,
    parent_ret: Ty,
    body: LLVMValueRef,
    body_allocas: LLVMBuilderRef,
    /// the body's `captures` parameter (the captured values, 8-byte slots)
    captures_param: LLVMValueRef,
    /// parent value -> the body's (the parent's ctx maps to the body's own)
    map: std::collections::HashMap<usize, LLVMValueRef>,
    /// captured parent values, in slot order
    captures: Vec<(LLVMValueRef, Ty)>,
}

impl Drop for BuilderState {
    fn drop(&mut self) {
        // SAFETY: we own these builders (regions left open by an error included).
        unsafe {
            c::LLVMDisposeBuilder(self.b);
            c::LLVMDisposeBuilder(self.allocas.get());
            for f in self.regions.borrow().iter() {
                c::LLVMDisposeBuilder(f.parent_allocas);
            }
        }
    }
}

impl BuilderState {
    pub fn new(m: &ModuleState, func: LLVMValueRef, ret: Ty) -> Self {
        // SAFETY: `func` is a function of `m` without blocks; both builders belong to
        // `m`'s context.
        unsafe {
            let entry = c::LLVMAppendBasicBlockInContext(m.ctx, func, c"entry".as_ptr());
            let body = c::LLVMAppendBasicBlockInContext(m.ctx, func, c"body".as_ptr());
            let b = c::LLVMCreateBuilderInContext(m.ctx);
            c::LLVMPositionBuilderAtEnd(b, entry);
            let br = c::LLVMBuildBr(b, body);
            let allocas = c::LLVMCreateBuilderInContext(m.ctx);
            c::LLVMPositionBuilderBefore(allocas, br);
            c::LLVMPositionBuilderAtEnd(b, body);
            let state = BuilderState {
                b,
                allocas: Cell::new(allocas),
                func: Cell::new(func),
                ret: RefCell::new(ret),
                depth: RefCell::new(0),
                regions: RefCell::new(vec![]),
                alias: RefCell::new(None),
                last_if: Cell::new(None),
                strict_fp: Cell::new(false),
            };
            update_location(m, &state);
            state
        }
    }
}

impl Builder {
    pub fn new(m: Arc<Shared>, index: usize) -> Self {
        Builder { m, index }
    }

    /// `f` on this builder, with its module locked.
    fn with<R>(&self, py: Python<'_>, f: impl FnOnce(&Cx<'_>) -> PyResult<R>) -> PyResult<R> {
        let st = self.m.lock(py)?;
        let builders = st.builders.borrow();
        f(&Cx {
            m: &st,
            s: &builders[self.index],
            shared: &self.m,
        })
    }
}

/// With debug information: what is built next is at the Python code running now
/// (`debug.rs`), in the builder's current function.
fn update_location(m: &ModuleState, s: &BuilderState) {
    if let Some(d) = &m.debug
        && let Some(loc) = d.location(m.ctx, s.func.get())
    {
        // SAFETY: a location in this module's context, scoped in the current function.
        unsafe { c::LLVMSetCurrentDebugLocation2(s.b, loc) };
    }
}

/// A builder with its module locked: all building goes through this. Derefs to the
/// builder's state.
pub struct Cx<'a> {
    m: &'a ModuleState,
    s: &'a BuilderState,
    shared: &'a Arc<Shared>,
}

impl Deref for Cx<'_> {
    type Target = BuilderState;

    fn deref(&self) -> &BuilderState {
        self.s
    }
}

impl Cx<'_> {
    fn update_location(&self) {
        update_location(self.m, self.s)
    }

    fn block(&self) -> LLVMBasicBlockRef {
        // SAFETY: the builder is always positioned in a block of `func`.
        unsafe { c::LLVMGetInsertBlock(self.b) }
    }

    fn is_terminated(&self) -> bool {
        // SAFETY: a live block.
        unsafe { !c::LLVMGetBasicBlockTerminator(self.block()).is_null() }
    }

    /// Ready to add an instruction?
    fn open(&self) -> PyResult<()> {
        self.m.check_open()?;
        if self.is_terminated() {
            return err(
                "the current block already ended (after ret); no more instructions can follow",
            );
        }
        self.update_location();
        Ok(())
    }

    /// The raw value, if it may be used here. Inside a parallel region, values of the
    /// enclosing functions are captured (passed to the body through its `captures`).
    fn v(&self, v: &Value) -> PyResult<LLVMValueRef> {
        let raw = v.raw.get(self.m, "value")?;
        match v.func {
            Some(f) => match f.get(self.m, "value")? {
                f if f != self.func.get() => self.capture(raw, &v.ty, f),
                _ => Ok(raw),
            },
            None => Ok(raw),
        }
    }

    /// The raw value of `v`, of this module (without capturing it into a parallel body).
    fn raw(&self, v: &Value) -> PyResult<LLVMValueRef> {
        v.raw.get(self.m, "value")
    }

    /// A handle of this module.
    fn h<T>(&self, raw: T) -> Handle<T> {
        self.m.handle(raw)
    }

    /// `raw` (of type `ty`) from function `owner`, an enclosing function of an open
    /// parallel region, as a value of the current function: loaded from the captures slot of
    /// each region in between (in its body's entry block).
    fn capture(&self, raw: LLVMValueRef, ty: &Ty, owner: LLVMValueRef) -> PyResult<LLVMValueRef> {
        let mut regions = self.regions.borrow_mut();
        let Some(first) = regions.iter().position(|f| f.parent_func == owner) else {
            return err("value from a different function");
        };
        if !matches!(ty, Ty::Int(_) | Ty::F32 | Ty::F64 | Ty::Ptr) {
            return err(format!(
                "a parallel region can't use a value of type {ty} from outside"
            ));
        }
        let mut raw = raw;
        for region in regions[first..].iter_mut() {
            if let Some(&r) = region.map.get(&(raw as usize)) {
                raw = r;
                continue;
            }
            let slot = region.captures.len();
            // SAFETY: a GEP and a load in the body's entry block (before its terminator);
            // `captures` holds a slot per capture, filled by the parent before the call.
            let loaded = unsafe {
                let i8t = c::LLVMInt8TypeInContext(self.m.ctx);
                let mut off = c::LLVMConstInt(self.lt(&Ty::Int(64)), 8 * slot as u64, 0);
                let p = c::LLVMBuildInBoundsGEP2(
                    region.body_allocas,
                    i8t,
                    region.captures_param,
                    &mut off,
                    1,
                    NONAME,
                );
                c::LLVMBuildLoad2(region.body_allocas, self.lt(ty), p, NONAME)
            };
            region.captures.push((raw, ty.clone()));
            region.map.insert(raw as usize, loaded);
            self.derive(raw, loaded);
            raw = loaded;
        }
        Ok(raw)
    }

    fn mk(&self, raw: LLVMValueRef, ty: Ty) -> Value {
        // SAFETY: `raw` is a live value of this module. A folded result is a constant,
        // and so is a vector of constants: it belongs to no function, so parallel
        // regions don't capture it.
        let konst = unsafe { !c::LLVMIsAConstant(raw).is_null() };
        Value {
            m: self.shared.clone(),
            raw: self.h(raw),
            ty,
            func: if konst {
                None
            } else {
                Some(self.h(self.func.get()))
            },
        }
    }

    /// `x` as a value of type `ty`: itself, or the literal as a constant of `ty`.
    fn lit(&self, what: &str, x: Operand, ty: &Ty) -> PyResult<Value> {
        if let (Ty::Vector(elem, n), false) = (ty, matches!(x, Operand::Value(_))) {
            // a literal for a vector: the vector of it in every element
            let element = self.lit(what, x, elem)?;
            let mut lanes = vec![self.raw(&element)?; *n as usize];
            // SAFETY: a constant vector of constants of one type.
            let r = unsafe { c::LLVMConstVector(lanes.as_mut_ptr(), *n) };
            return Ok(self.konst(r, ty.clone()));
        }
        match x {
            Operand::Value(v) => Ok(v),
            Operand::Bool(v) if ty.is_int() => self.const_int(PyType(ty.clone()), v as i128),
            Operand::Int(v) if ty.is_int() => self.const_int(PyType(ty.clone()), v),
            Operand::Int(v) if ty.is_float() => self.const_float(PyType(ty.clone()), v as f64),
            Operand::Float(v) if ty.is_float() => self.const_float(PyType(ty.clone()), v),
            Operand::Bool(v) => err(format!("{what}: the literal {v} can't be a {ty}")),
            Operand::Int(v) => err(format!("{what}: the literal {v} can't be a {ty}")),
            Operand::Float(v) => err(format!(
                "{what}: the literal {v} can't be a {ty} (convert it explicitly)"
            )),
        }
    }

    /// Two operands of one type: a literal takes the type of the other operand.
    fn pair(&self, what: &str, a: Operand, b: Operand) -> PyResult<(Value, Value)> {
        let Some(ty) = a.ty().or(b.ty()).cloned() else {
            return err(format!(
                "{what}: one operand must be a value (a literal takes the other operand's type)"
            ));
        };
        Ok((self.lit(what, a, &ty)?, self.lit(what, b, &ty)?))
    }

    /// Operands of one type: literals take the type of the first value.
    fn many(&self, what: &str, args: Vec<Operand>) -> PyResult<Vec<Value>> {
        let Some(ty) = args.iter().find_map(|a| a.ty()).cloned() else {
            return err(format!(
                "{what}: one argument must be a value (literals take its type)"
            ));
        };
        args.into_iter().map(|a| self.lit(what, a, &ty)).collect()
    }

    /// The integer constant `v` is (booleans: 0 or 1; others sign-extended). None also
    /// for a value of another module (which `v` rejects).
    fn ci(&self, v: &Value) -> Option<i64> {
        v.const_int_value(self.m).ok().flatten()
    }

    /// All bits set?
    fn all_ones(&self, v: &Value) -> bool {
        match self.ci(v) {
            Some(1) if v.ty.is_bool() => true,
            Some(-1) if !v.ty.is_bool() => true,
            _ => false,
        }
    }

    /// Checked operands of an integer operation.
    fn int_pair(&self, what: &str, a: Operand, b: Operand) -> PyResult<(Value, Value)> {
        self.open()?;
        let (a, b) = self.pair(what, a, b)?;
        self.same_type(what, &a, &b)?;
        if !a.ty.is_int() {
            return err(format!("{what} needs integers, got {}", a.ty));
        }
        self.v(&a)?;
        self.v(&b)?;
        Ok((a, b))
    }

    fn int_op(&self, f: BuildFn, a: &Value, b: &Value) -> PyResult<Value> {
        // SAFETY: two integer values of the same type in this function (`int_pair`).
        let r = unsafe { f(self.b, self.v(a)?, self.v(b)?, NONAME) };
        Ok(self.mk(r, a.ty.clone()))
    }

    fn compare(&self, pred: ICmp, a: Operand, b: Operand) -> PyResult<Value> {
        self.open()?;
        let (a, b) = self.pair("icmp", a, b)?;
        self.same_type("icmp", &a, &b)?;
        if !(a.ty.is_int() || a.ty == Ty::Ptr) {
            return err(format!("icmp of {}", a.ty));
        }
        let p = match pred {
            ICmp::EQ => IP::LLVMIntEQ,
            ICmp::NE => IP::LLVMIntNE,
            ICmp::SLT => IP::LLVMIntSLT,
            ICmp::SLE => IP::LLVMIntSLE,
            ICmp::SGT => IP::LLVMIntSGT,
            ICmp::SGE => IP::LLVMIntSGE,
            ICmp::ULT => IP::LLVMIntULT,
            ICmp::ULE => IP::LLVMIntULE,
            ICmp::UGT => IP::LLVMIntUGT,
            ICmp::UGE => IP::LLVMIntUGE,
        };
        // SAFETY: two integer (or pointer) values of the same type.
        let r = unsafe { c::LLVMBuildICmp(self.b, p, self.v(&a)?, self.v(&b)?, NONAME) };
        Ok(self.mk(r, Ty::Int(1)))
    }

    fn pick(&self, cond: &Value, a: Value, b: Value) -> PyResult<Value> {
        self.same_type("select", &a, &b)?;
        let (cr, ar, br) = (self.v(cond)?, self.v(&a)?, self.v(&b)?);
        match self.ci(cond) {
            Some(0) => return Ok(b),
            Some(_) => return Ok(a),
            None if a.raw == b.raw => return Ok(a),
            None => {}
        }
        // SAFETY: an i1 condition and two values of the same type.
        let r = unsafe { c::LLVMBuildSelect(self.b, cr, ar, br, NONAME) };
        Ok(self.mk(r, a.ty))
    }

    fn min_max(&self, what: &str, pred: ICmp, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair(what, a, b)?;
        let c = self.compare(pred, Operand::Value(a.clone()), Operand::Value(b.clone()))?;
        self.pick(&c, a, b)
    }

    /// An i64 operand (a count, a size, an index).
    fn i64_of(&self, what: &str, x: Operand) -> PyResult<Value> {
        let v = self.lit(what, x, &Ty::Int(64))?;
        if v.ty != Ty::Int(64) {
            return err(format!("{what} must be i64, got {}", v.ty));
        }
        Ok(v)
    }

    fn konst(&self, raw: LLVMValueRef, ty: Ty) -> Value {
        Value {
            m: self.shared.clone(),
            raw: self.h(raw),
            ty,
            func: None,
        }
    }

    fn lt(&self, t: &Ty) -> LLVMTypeRef {
        self.m.llvm_type(t)
    }

    /// `derived` points into the same array as `base` (a GEP of it, or its capture).
    fn derive(&self, base: LLVMValueRef, derived: LLVMValueRef) {
        if let Some(a) = self.alias.borrow_mut().as_mut() {
            if let Some(&tags) = a.arrays.get(&(base as usize)) {
                a.arrays.insert(derived as usize, tags);
            }
        }
    }

    fn md_string(&self, s: &str) -> LLVMMetadataRef {
        // SAFETY: an MDString in the module's context (copied by LLVM).
        unsafe { c::LLVMMDStringInContext2(self.m.ctx, s.as_ptr() as *const _, s.len()) }
    }

    fn md_node(&self, ops: &mut [LLVMMetadataRef]) -> LLVMMetadataRef {
        // SAFETY: a uniqued metadata tuple of valid operands.
        unsafe { c::LLVMMDNodeInContext2(self.m.ctx, ops.as_mut_ptr(), ops.len()) }
    }

    fn md_value(&self, md: LLVMMetadataRef) -> LLVMValueRef {
        // SAFETY: wrapping metadata of the module's context as a value.
        unsafe { c::LLVMMetadataAsValue(self.m.ctx, md) }
    }

    fn md_kind(&self, name: &str) -> u32 {
        // SAFETY: looking up (or registering) a metadata kind by name.
        unsafe {
            c::LLVMGetMDKindIDInContext(self.m.ctx, name.as_ptr() as *const _, name.len() as u32)
        }
    }

    /// Scope metadata for scope `name` of the function's domain.
    fn scope(&self, a: &mut AliasInfo, name: &str) -> LLVMMetadataRef {
        if let Some(&s) = a.scopes.get(name) {
            return s;
        }
        let id = self.md_string(&format!("{}.{name}", a.prefix));
        let s = self.md_node(&mut [id, a.domain]);
        a.scopes.insert(name.to_string(), s);
        s
    }

    /// TBAA access tag for a scalar access of type `ty` (None: no tag, e.g. vectors).
    fn tbaa_tag(&self, a: &mut AliasInfo, ty: &Ty) -> Option<LLVMValueRef> {
        if !matches!(ty, Ty::Int(_) | Ty::F32 | Ty::F64 | Ty::Ptr) {
            return None;
        }
        if let Some(&t) = a.tbaa.get(ty) {
            return Some(t);
        }
        // SAFETY: an i64 constant as metadata.
        let zero = unsafe { c::LLVMValueAsMetadata(c::LLVMConstInt(self.lt(&Ty::Int(64)), 0, 0)) };
        let name = self.md_string(&format!("{ty}"));
        let node = self.md_node(&mut [name, a.tbaa_root, zero]);
        let tag = self.md_node(&mut [node, node, zero]);
        let v = self.md_value(tag);
        a.tbaa.insert(ty.clone(), v);
        Some(v)
    }

    /// Alias metadata on load or store `inst` through `ptr` (accessing a `ty`), if `ptr`
    /// points into a marked array.
    fn annotate(&self, inst: LLVMValueRef, ptr: LLVMValueRef, ty: &Ty) {
        let mut guard = self.alias.borrow_mut();
        let Some(a) = guard.as_mut() else { return };
        let Some(&(scope, noalias)) = a.arrays.get(&(ptr as usize)) else {
            return;
        };
        let tag = self.tbaa_tag(a, ty);
        // SAFETY: attaching metadata of the module's context to an instruction.
        unsafe {
            c::LLVMSetMetadata(inst, self.md_kind("alias.scope"), scope);
            c::LLVMSetMetadata(inst, self.md_kind("noalias"), noalias);
            if let Some(t) = tag {
                c::LLVMSetMetadata(inst, self.md_kind("tbaa"), t);
            }
        }
    }

    fn fast(&self, v: LLVMValueRef) {
        if self.m.fastmath {
            let flags = if self.strict_fp.get() {
                llvm_sys::LLVMFastMathAllowContract
            } else {
                FAST
            };
            // SAFETY: `v` is a floating-point instruction (callers ensure it).
            unsafe {
                if c::LLVMCanValueUseFastMathFlags(v) != 0 {
                    c::LLVMSetFastMathFlags(v, flags);
                }
            }
        }
    }

    fn same_type(&self, what: &str, a: &Value, b: &Value) -> PyResult<()> {
        if a.ty != b.ty {
            return err(format!(
                "{what}: operand types differ ({} and {})",
                a.ty, b.ty
            ));
        }
        Ok(())
    }

    fn float_binop(&self, what: &str, f: BuildFn, a: Operand, b: Operand) -> PyResult<Value> {
        self.open()?;
        let (a, b) = self.pair(what, a, b)?;
        let (a, b) = (&a, &b);
        self.same_type(what, a, b)?;
        if !a.ty.is_float_like() {
            return err(format!("{what} needs floats, got {}", a.ty));
        }
        // SAFETY: two float values of the same type in this function.
        let r = unsafe { f(self.b, self.v(a)?, self.v(b)?, NONAME) };
        self.fast(r);
        Ok(self.mk(r, a.ty.clone()))
    }

    fn cast(&self, what: &str, f: CastFn, v: &Value, to: &Ty) -> PyResult<Value> {
        // SAFETY: the caller checked that this cast is valid between the two types.
        let r = unsafe { f(self.b, self.v(v)?, self.lt(to), NONAME) };
        let _ = what;
        Ok(self.mk(r, to.clone()))
    }

    fn int_cast(&self, what: &str, f: CastFn, v: &Value, to: &Ty, widen: bool) -> PyResult<Value> {
        self.open()?;
        let bits =
            v.ty.cast_elements(to)
                .map(|(a, b)| (a.int_bits(), b.int_bits()));
        match bits {
            Some((Some(a), Some(b))) if (widen && b > a) || (!widen && b < a) => {
                self.cast(what, f, v, to)
            }
            _ => err(format!("{what} from {} to {}", v.ty, to)),
        }
    }

    /// The target's `size_t`: the C type of the sizes and lengths runtime functions
    /// take (`usize` in Rust), i64 or i32 by the pointer width.
    fn size_t(&self) -> Ty {
        Ty::Int(self.m.target.pointer_bits)
    }

    /// The i64 `v`, a size, as an argument of type `size_t`: truncated on 32-bit
    /// targets. Code computes sizes in i64 everywhere; only where they are passed to
    /// the runtime do they take the target's width.
    fn size_t_arg(&self, v: LLVMValueRef) -> LLVMValueRef {
        if self.m.target.pointer_bits == 64 {
            return v;
        }
        let t = self.lt(&self.size_t());
        // SAFETY: `v` is an i64 of this module; a constant stays one (an entry block's
        // scratch needs a constant size), anything else is truncated where the
        // builder is.
        unsafe {
            if !c::LLVMIsAConstantInt(v).is_null() {
                c::LLVMConstInt(t, c::LLVMConstIntGetZExtValue(v), 0)
            } else {
                c::LLVMBuildTrunc(self.b, v, t, NONAME)
            }
        }
    }

    fn call_raw(
        &self,
        fnty: LLVMTypeRef,
        f: LLVMValueRef,
        args: &mut [LLVMValueRef],
        ret: &Ty,
    ) -> Option<Value> {
        // SAFETY: `f` has type `fnty` and the arguments were checked against it.
        let r = unsafe {
            c::LLVMBuildCall2(
                self.b,
                fnty,
                f,
                args.as_mut_ptr(),
                args.len() as u32,
                NONAME,
            )
        };
        if *ret == Ty::Void {
            None
        } else {
            Some(self.mk(r, ret.clone()))
        }
    }

    /// Declare (once) an external function.
    fn declare(
        &self,
        name: &str,
        params: &[Ty],
        ret: &Ty,
        pure: bool,
    ) -> (LLVMValueRef, LLVMTypeRef) {
        let n = cstring(name);
        // SAFETY: looking up / adding a declaration in this module.
        unsafe {
            let existing = c::LLVMGetNamedFunction(self.m.module, n.as_ptr());
            let f = if existing.is_null() {
                let mut ps: Vec<LLVMTypeRef> = params.iter().map(|t| self.lt(t)).collect();
                let fnty = c::LLVMFunctionType(self.lt(ret), ps.as_mut_ptr(), ps.len() as u32, 0);
                let f = c::LLVMAddFunction(self.m.module, n.as_ptr(), fnty);
                if pure {
                    for a in ["nounwind", "willreturn", "nosync", "nofree"] {
                        add_fn_attr(self.m, f, a);
                    }
                    // memory(none): we never read errno (like -fno-math-errno)
                    add_fn_attr(self.m, f, "memory");
                }
                f
            } else {
                existing
            };
            (f, c::LLVMGlobalGetValueType(f))
        }
    }

    fn phi(&self, ty: &Ty, incoming: &[(LLVMValueRef, LLVMBasicBlockRef)]) -> LLVMValueRef {
        // SAFETY: builds a phi at the start of the current block (callers position the
        // builder there) with incoming values of `ty`.
        unsafe {
            let p = c::LLVMBuildPhi(self.b, self.lt(ty), NONAME);
            for &(v, bb) in incoming {
                let (mut v, mut bb) = (v, bb);
                c::LLVMAddIncoming(p, &mut v, &mut bb, 1);
            }
            p
        }
    }

    fn new_block(&self, name: &std::ffi::CStr) -> LLVMBasicBlockRef {
        // SAFETY: appending a block to this function.
        unsafe { c::LLVMAppendBasicBlockInContext(self.m.ctx, self.func.get(), name.as_ptr()) }
    }

    fn position(&self, bb: LLVMBasicBlockRef) {
        // SAFETY: `bb` is a block of this function.
        unsafe { c::LLVMPositionBuilderAtEnd(self.b, bb) }
    }

    fn br(&self, bb: LLVMBasicBlockRef) {
        if !self.is_terminated() {
            // SAFETY: the current block is open; `bb` is a block of this function.
            unsafe { c::LLVMBuildBr(self.b, bb) };
        }
    }

    fn cond_br(&self, cond: LLVMValueRef, t: LLVMBasicBlockRef, f: LLVMBasicBlockRef) {
        // SAFETY: `cond` is an i1 in this function; the blocks belong to it.
        unsafe { c::LLVMBuildCondBr(self.b, cond, t, f) };
    }

    fn check_values(&self, what: &str, vals: &[Value], want: &[Ty]) -> PyResult<()> {
        if vals.len() != want.len() {
            return err(format!(
                "{what}: expected {} values, got {}",
                want.len(),
                vals.len()
            ));
        }
        for (k, (v, t)) in vals.iter().zip(want).enumerate() {
            self.v(v)?;
            if &v.ty != t {
                return err(format!("{what}: value {k} has type {}, expected {t}", v.ty));
            }
        }
        Ok(())
    }

    fn const_int(&self, ty: PyType, value: i128) -> PyResult<Value> {
        let bits = ty.0.int_bits().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("const_int of {}", ty.0))
        })?;
        let (lo, hi): (i128, i128) = if bits == 1 {
            (0, 1)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << bits) - 1)
        };
        if value < lo || value > hi {
            return err(format!("{value} doesn't fit in i{bits}"));
        }
        // SAFETY: an integer constant of a valid integer type.
        let r = unsafe { c::LLVMConstInt(self.lt(&ty.0), value as i64 as u64, 1) };
        Ok(self.konst(r, ty.0))
    }

    fn const_float(&self, ty: PyType, value: f64) -> PyResult<Value> {
        if !ty.0.is_float() {
            return err(format!("const_float of {}", ty.0));
        }
        // SAFETY: a float constant of a float type.
        let r = unsafe { c::LLVMConstReal(self.lt(&ty.0), value) };
        Ok(self.konst(r, ty.0))
    }

    fn i64(&self, value: i128) -> PyResult<Value> {
        self.const_int(PyType(Ty::Int(64)), value)
    }

    fn i32(&self, value: i128) -> PyResult<Value> {
        self.const_int(PyType(Ty::Int(32)), value)
    }

    fn i8(&self, value: i128) -> PyResult<Value> {
        self.const_int(PyType(Ty::Int(8)), value)
    }

    fn f64(&self, value: f64) -> PyResult<Value> {
        self.const_float(PyType(Ty::F64), value)
    }

    fn f32(&self, value: f64) -> PyResult<Value> {
        self.const_float(PyType(Ty::F32), value)
    }

    fn const_bool(&self, value: bool) -> Value {
        // SAFETY: an i1 constant.
        let r = unsafe { c::LLVMConstInt(self.lt(&Ty::Int(1)), value as u64, 0) };
        self.konst(r, Ty::Int(1))
    }

    fn null(&self) -> Value {
        // SAFETY: the null constant of ptr.
        let r = unsafe { c::LLVMConstNull(self.lt(&Ty::Ptr)) };
        self.konst(r, Ty::Ptr)
    }

    fn zero(&self, ty: PyType) -> PyResult<Value> {
        if !ty.0.is_first_class() {
            return err("zero of void");
        }
        // SAFETY: the null constant of a first-class type.
        let r = unsafe { c::LLVMConstNull(self.lt(&ty.0)) };
        Ok(self.konst(r, ty.0))
    }

    fn undef(&self, ty: PyType) -> PyResult<Value> {
        if !ty.0.is_first_class() {
            return err("undef of void");
        }
        // SAFETY: the undef constant of a first-class type.
        let r = unsafe { c::LLVMGetUndef(self.lt(&ty.0)) };
        Ok(self.konst(r, ty.0))
    }

    fn cstr(&self, s: &str) -> PyResult<Value> {
        self.open()?;
        let s = cstring(s);
        // SAFETY: creates a private global in this module.
        let r = unsafe { c::LLVMBuildGlobalString(self.b, s.as_ptr(), c"str".as_ptr()) };
        Ok(self.konst(r, Ty::Ptr))
    }

    fn const_bytes(&self, data: &[u8], align: u32) -> PyResult<Value> {
        self.open()?;
        // SAFETY: creates a private constant global in this module.
        let g = unsafe {
            let init =
                c::LLVMConstStringInContext2(self.m.ctx, data.as_ptr() as *const _, data.len(), 1);
            let g = c::LLVMAddGlobal(self.m.module, c::LLVMTypeOf(init), c"bytes".as_ptr());
            c::LLVMSetInitializer(g, init);
            c::LLVMSetGlobalConstant(g, 1);
            c::LLVMSetAlignment(g, align.max(1));
            c::LLVMSetLinkage(g, llvm_sys::LLVMLinkage::LLVMPrivateLinkage);
            g
        };
        Ok(self.konst(g, Ty::Ptr))
    }

    fn global_ptr(&self, name: &str, exported: bool) -> PyResult<Value> {
        self.open()?;
        let n = cstring(name);
        // SAFETY: looking up and adding a global in this module.
        let g = unsafe {
            if !c::LLVMGetNamedGlobal(self.m.module, n.as_ptr()).is_null() {
                return err(format!("global {name} already exists"));
            }
            let t = self.lt(&Ty::Ptr);
            let g = c::LLVMAddGlobal(self.m.module, t, n.as_ptr());
            c::LLVMSetInitializer(g, c::LLVMConstNull(t));
            c::LLVMSetLinkage(
                g,
                if exported {
                    llvm_sys::LLVMLinkage::LLVMExternalLinkage
                } else {
                    llvm_sys::LLVMLinkage::LLVMInternalLinkage
                },
            );
            g
        };
        if exported {
            self.m.add_exported_global(name, g);
        }
        Ok(self.konst(g, Ty::Ptr))
    }

    fn global_zeros(&self, name: &str, size: u64, align: u32, exported: bool) -> PyResult<Value> {
        self.open()?;
        let n = cstring(name);
        // SAFETY: looking up and adding a global in this module.
        let g = unsafe {
            if !c::LLVMGetNamedGlobal(self.m.module, n.as_ptr()).is_null() {
                return err(format!("global {name} already exists"));
            }
            let t = c::LLVMArrayType2(self.lt(&Ty::Int(8)), size);
            let g = c::LLVMAddGlobal(self.m.module, t, n.as_ptr());
            c::LLVMSetInitializer(g, c::LLVMConstNull(t));
            c::LLVMSetAlignment(g, align.max(1));
            c::LLVMSetLinkage(
                g,
                if exported {
                    llvm_sys::LLVMLinkage::LLVMExternalLinkage
                } else {
                    llvm_sys::LLVMLinkage::LLVMInternalLinkage
                },
            );
            g
        };
        if exported {
            self.m.add_exported_global(name, g);
        }
        Ok(self.konst(g, Ty::Ptr))
    }

    fn const_array(&self, ty: PyType, values: Vec<f64>) -> PyResult<Value> {
        self.open()?;
        let t = self.lt(&ty.0);
        let mut vals: Vec<LLVMValueRef> = if ty.0.is_float() {
            // SAFETY: float constants of a float type of this module's context.
            values
                .iter()
                .map(|&v| unsafe { c::LLVMConstReal(t, v) })
                .collect()
        } else if ty.0.is_int() {
            // SAFETY: integer constants of an integer type of this module's context.
            values
                .iter()
                .map(|&v| unsafe { c::LLVMConstInt(t, v as i64 as u64, 1) })
                .collect()
        } else {
            return err(format!("const_array of {}", ty.0));
        };
        // SAFETY: creates a private constant global in this module.
        let g = unsafe {
            let arr = c::LLVMConstArray2(t, vals.as_mut_ptr(), vals.len() as u64);
            let g = c::LLVMAddGlobal(self.m.module, c::LLVMTypeOf(arr), c"table".as_ptr());
            c::LLVMSetInitializer(g, arr);
            c::LLVMSetGlobalConstant(g, 1);
            c::LLVMSetLinkage(g, llvm_sys::LLVMLinkage::LLVMPrivateLinkage);
            c::LLVMSetUnnamedAddress(g, llvm_sys::LLVMUnnamedAddr::LLVMGlobalUnnamedAddr);
            g
        };
        Ok(self.konst(g, Ty::Ptr))
    }

    fn strict_fp(&self, on: bool) -> bool {
        self.strict_fp.replace(on)
    }

    fn add(&self, a: Operand, b: Operand, nsw: bool) -> PyResult<Value> {
        let (a, b) = self.int_pair("add", a, b)?;
        match (self.ci(&a), self.ci(&b)) {
            (Some(0), _) => Ok(b),
            (_, Some(0)) => Ok(a),
            _ => self.int_op(
                if nsw {
                    c::LLVMBuildNSWAdd
                } else {
                    c::LLVMBuildAdd
                },
                &a,
                &b,
            ),
        }
    }

    fn sub(&self, a: Operand, b: Operand, nsw: bool) -> PyResult<Value> {
        let (a, b) = self.int_pair("sub", a, b)?;
        match self.ci(&b) {
            Some(0) => Ok(a),
            _ => self.int_op(
                if nsw {
                    c::LLVMBuildNSWSub
                } else {
                    c::LLVMBuildSub
                },
                &a,
                &b,
            ),
        }
    }

    fn mul(&self, a: Operand, b: Operand, nsw: bool) -> PyResult<Value> {
        let (a, b) = self.int_pair("mul", a, b)?;
        let (ca, cb) = (self.ci(&a), self.ci(&b));
        if ca == Some(0) || cb == Some(1) {
            return Ok(a);
        }
        if cb == Some(0) || ca == Some(1) {
            return Ok(b);
        }
        self.int_op(
            if nsw {
                c::LLVMBuildNSWMul
            } else {
                c::LLVMBuildMul
            },
            &a,
            &b,
        )
    }

    fn sdiv(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("sdiv", a, b)?;
        match self.ci(&b) {
            Some(1) if !a.ty.is_bool() => Ok(a),
            _ => self.int_op(c::LLVMBuildSDiv, &a, &b),
        }
    }

    fn udiv(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("udiv", a, b)?;
        match self.ci(&b) {
            Some(1) => Ok(a),
            _ => self.int_op(c::LLVMBuildUDiv, &a, &b),
        }
    }

    fn srem(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("srem", a, b)?;
        self.int_op(c::LLVMBuildSRem, &a, &b)
    }

    fn urem(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("urem", a, b)?;
        self.int_op(c::LLVMBuildURem, &a, &b)
    }

    fn shl(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("shl", a, b)?;
        match self.ci(&b) {
            Some(0) => Ok(a),
            _ => self.int_op(c::LLVMBuildShl, &a, &b),
        }
    }

    fn lshr(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("lshr", a, b)?;
        match self.ci(&b) {
            Some(0) => Ok(a),
            _ => self.int_op(c::LLVMBuildLShr, &a, &b),
        }
    }

    fn ashr(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("ashr", a, b)?;
        match self.ci(&b) {
            Some(0) => Ok(a),
            _ => self.int_op(c::LLVMBuildAShr, &a, &b),
        }
    }

    fn and_(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("and", a, b)?;
        if self.ci(&a) == Some(0) || self.all_ones(&b) || a.raw == b.raw {
            return Ok(a);
        }
        if self.ci(&b) == Some(0) || self.all_ones(&a) {
            return Ok(b);
        }
        self.int_op(c::LLVMBuildAnd, &a, &b)
    }

    fn or_(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("or", a, b)?;
        if self.ci(&b) == Some(0) || self.all_ones(&a) || a.raw == b.raw {
            return Ok(a);
        }
        if self.ci(&a) == Some(0) || self.all_ones(&b) {
            return Ok(b);
        }
        self.int_op(c::LLVMBuildOr, &a, &b)
    }

    fn xor(&self, a: Operand, b: Operand) -> PyResult<Value> {
        let (a, b) = self.int_pair("xor", a, b)?;
        match (self.ci(&a), self.ci(&b)) {
            (Some(0), _) => Ok(b),
            (_, Some(0)) => Ok(a),
            _ => self.int_op(c::LLVMBuildXor, &a, &b),
        }
    }

    fn smin(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.min_max("smin", ICmp::SLT, a, b)
    }

    fn smax(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.min_max("smax", ICmp::SGT, a, b)
    }

    fn umin(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.min_max("umin", ICmp::ULT, a, b)
    }

    fn umax(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.min_max("umax", ICmp::UGT, a, b)
    }

    fn not_(&self, a: Value) -> PyResult<Value> {
        self.open()?;
        if !a.ty.is_int() {
            return err(format!("not of {}", a.ty));
        }
        // SAFETY: an integer value of this function.
        let r = unsafe { c::LLVMBuildNot(self.b, self.v(&a)?, NONAME) };
        Ok(self.mk(r, a.ty))
    }

    fn neg(&self, a: Value) -> PyResult<Value> {
        self.open()?;
        if !a.ty.is_int() {
            return err(format!("neg of {}", a.ty));
        }
        // SAFETY: an integer value of this function.
        let r = unsafe { c::LLVMBuildNeg(self.b, self.v(&a)?, NONAME) };
        Ok(self.mk(r, a.ty))
    }

    fn fadd(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.float_binop("fadd", c::LLVMBuildFAdd, a, b)
    }

    fn fsub(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.float_binop("fsub", c::LLVMBuildFSub, a, b)
    }

    fn fmul(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.float_binop("fmul", c::LLVMBuildFMul, a, b)
    }

    fn fdiv(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.float_binop("fdiv", c::LLVMBuildFDiv, a, b)
    }

    fn frem(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.float_binop("frem", c::LLVMBuildFRem, a, b)
    }

    fn fneg(&self, a: Value) -> PyResult<Value> {
        self.open()?;
        if !a.ty.is_float_like() {
            return err(format!("fneg of {}", a.ty));
        }
        // SAFETY: a float value of this function.
        let r = unsafe { c::LLVMBuildFNeg(self.b, self.v(&a)?, NONAME) };
        self.fast(r);
        Ok(self.mk(r, a.ty))
    }

    fn icmp(&self, pred: ICmp, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(pred, a, b)
    }

    fn eq(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::EQ, a, b)
    }

    fn ne(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::NE, a, b)
    }

    fn slt(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::SLT, a, b)
    }

    fn sle(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::SLE, a, b)
    }

    fn sgt(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::SGT, a, b)
    }

    fn sge(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::SGE, a, b)
    }

    fn ult(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::ULT, a, b)
    }

    fn ule(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::ULE, a, b)
    }

    fn ugt(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::UGT, a, b)
    }

    fn uge(&self, a: Operand, b: Operand) -> PyResult<Value> {
        self.compare(ICmp::UGE, a, b)
    }

    fn fcmp(&self, pred: FCmp, a: Operand, b: Operand) -> PyResult<Value> {
        self.open()?;
        let (a, b) = self.pair("fcmp", a, b)?;
        self.same_type("fcmp", &a, &b)?;
        if !a.ty.is_float() {
            return err(format!("fcmp of {}", a.ty));
        }
        let p = match pred {
            FCmp::OEQ => RP::LLVMRealOEQ,
            FCmp::ONE => RP::LLVMRealONE,
            FCmp::OLT => RP::LLVMRealOLT,
            FCmp::OLE => RP::LLVMRealOLE,
            FCmp::OGT => RP::LLVMRealOGT,
            FCmp::OGE => RP::LLVMRealOGE,
            FCmp::UEQ => RP::LLVMRealUEQ,
            FCmp::UNE => RP::LLVMRealUNE,
            FCmp::ULT => RP::LLVMRealULT,
            FCmp::ULE => RP::LLVMRealULE,
            FCmp::UGT => RP::LLVMRealUGT,
            FCmp::UGE => RP::LLVMRealUGE,
            FCmp::ORD => RP::LLVMRealORD,
            FCmp::UNO => RP::LLVMRealUNO,
        };
        // SAFETY: two float values of the same type.
        let r = unsafe { c::LLVMBuildFCmp(self.b, p, self.v(&a)?, self.v(&b)?, NONAME) };
        Ok(self.mk(r, Ty::Int(1)))
    }

    fn select(&self, cond: Value, a: Operand, b: Operand) -> PyResult<Value> {
        self.open()?;
        if !cond.ty.is_bool() {
            return err(format!("select condition of type {}", cond.ty));
        }
        let (a, b) = self.pair("select", a, b)?;
        self.pick(&cond, a, b)
    }

    fn trunc(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.int_cast("trunc", c::LLVMBuildTrunc, &v, &to.0, false)
    }

    fn zext(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.int_cast("zext", c::LLVMBuildZExt, &v, &to.0, true)
    }

    fn sext(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.int_cast("sext", c::LLVMBuildSExt, &v, &to.0, true)
    }

    fn fptrunc(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.open()?;
        let bits =
            v.ty.cast_elements(&to.0)
                .map(|(a, b)| (a.float_bits(), b.float_bits()));
        match bits {
            Some((Some(a), Some(b))) if b < a => {
                self.cast("fptrunc", c::LLVMBuildFPTrunc, &v, &to.0)
            }
            _ => err(format!("fptrunc from {} to {}", v.ty, to.0)),
        }
    }

    fn fpext(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.open()?;
        let bits =
            v.ty.cast_elements(&to.0)
                .map(|(a, b)| (a.float_bits(), b.float_bits()));
        match bits {
            Some((Some(a), Some(b))) if b > a => self.cast("fpext", c::LLVMBuildFPExt, &v, &to.0),
            _ => err(format!("fpext from {} to {}", v.ty, to.0)),
        }
    }

    fn fptosi(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.open()?;
        if !v
            .ty
            .cast_elements(&to.0)
            .is_some_and(|(a, b)| a.is_float() && b.is_int())
        {
            return err(format!("fptosi from {} to {}", v.ty, to.0));
        }
        self.cast("fptosi", c::LLVMBuildFPToSI, &v, &to.0)
    }

    fn fptoui(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.open()?;
        if !v
            .ty
            .cast_elements(&to.0)
            .is_some_and(|(a, b)| a.is_float() && b.is_int())
        {
            return err(format!("fptoui from {} to {}", v.ty, to.0));
        }
        self.cast("fptoui", c::LLVMBuildFPToUI, &v, &to.0)
    }

    fn sitofp(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.open()?;
        if !v
            .ty
            .cast_elements(&to.0)
            .is_some_and(|(a, b)| a.is_int() && b.is_float())
        {
            return err(format!("sitofp from {} to {}", v.ty, to.0));
        }
        self.cast("sitofp", c::LLVMBuildSIToFP, &v, &to.0)
    }

    fn uitofp(&self, v: Value, to: PyType) -> PyResult<Value> {
        self.open()?;
        if !v
            .ty
            .cast_elements(&to.0)
            .is_some_and(|(a, b)| a.is_int() && b.is_float())
        {
            return err(format!("uitofp from {} to {}", v.ty, to.0));
        }
        self.cast("uitofp", c::LLVMBuildUIToFP, &v, &to.0)
    }

    fn splat(&self, value: Value, n: u32) -> PyResult<Value> {
        self.open()?;
        if !(value.ty.is_int() || value.ty.is_float()) || n == 0 {
            return err(format!("splat of {} into {n} elements", value.ty));
        }
        let ty = Ty::Vector(Arc::new(value.ty.clone()), n);
        let v = self.v(&value)?;
        // SAFETY: insert the scalar into element 0 of a poison vector of its type, then
        // shuffle element 0 into every element (an all-zero i32 mask).
        let r = unsafe {
            let vt = self.lt(&ty);
            let zero = c::LLVMConstInt(self.lt(&Ty::Int(32)), 0, 0);
            let one = c::LLVMBuildInsertElement(self.b, c::LLVMGetPoison(vt), v, zero, NONAME);
            let mask = c::LLVMConstNull(c::LLVMVectorType(self.lt(&Ty::Int(32)), n));
            c::LLVMBuildShuffleVector(self.b, one, c::LLVMGetPoison(vt), mask, NONAME)
        };
        Ok(self.mk(r, ty))
    }

    /// The element type and length of vector `v`, for `what`.
    fn vector_of(&self, what: &str, v: &Value) -> PyResult<(Ty, u32)> {
        match &v.ty {
            Ty::Vector(e, n) => Ok(((**e).clone(), *n)),
            t => err(format!("{what} of {t}, which isn't a vector")),
        }
    }

    fn lane_index(&self, what: &str, n: u32, index: Operand) -> PyResult<Value> {
        let index = self.lit(what, index, &Ty::Int(32))?;
        if !index.ty.is_int() {
            return err(format!("{what}: an index of type {}", index.ty));
        }
        if let Some(k) = self.ci(&index)
            && !(0..n as i64).contains(&k)
        {
            return err(format!("{what}: element {k} of a vector of {n}"));
        }
        Ok(index)
    }

    fn extract_element(&self, vector: Value, index: Operand) -> PyResult<Value> {
        self.open()?;
        let (elem, n) = self.vector_of("extract_element", &vector)?;
        let index = self.lane_index("extract_element", n, index)?;
        // SAFETY: extracting an element of a vector value.
        let r = unsafe {
            c::LLVMBuildExtractElement(self.b, self.v(&vector)?, self.v(&index)?, NONAME)
        };
        Ok(self.mk(r, elem))
    }

    fn insert_element(&self, vector: Value, value: Operand, index: Operand) -> PyResult<Value> {
        self.open()?;
        let (elem, n) = self.vector_of("insert_element", &vector)?;
        let value = self.lit("insert_element", value, &elem)?;
        if value.ty != elem {
            return err(format!(
                "insert_element of a {} into a vector of {elem}",
                value.ty
            ));
        }
        let index = self.lane_index("insert_element", n, index)?;
        // SAFETY: inserting a value of the element type into a vector value.
        let r = unsafe {
            c::LLVMBuildInsertElement(
                self.b,
                self.v(&vector)?,
                self.v(&value)?,
                self.v(&index)?,
                NONAME,
            )
        };
        Ok(self.mk(r, vector.ty))
    }

    fn shuffle(&self, a: Value, b: Option<Value>, mask: Vec<u32>) -> PyResult<Value> {
        self.open()?;
        let (elem, n) = self.vector_of("shuffle", &a)?;
        if let Some(b) = &b {
            if b.ty != a.ty {
                return err(format!("shuffle of a {} and a {}", a.ty, b.ty));
            }
        }
        let available = if b.is_some() { 2 * n } else { n };
        if mask.is_empty() || mask.iter().any(|&i| i >= available) {
            return err(format!("shuffle mask {mask:?} of {available} elements"));
        }
        let ty = Ty::Vector(Arc::new(elem), mask.len() as u32);
        // SAFETY: a shufflevector of two vectors of one type (the second poison if not
        // given), with a constant i32 mask whose indices are in range.
        let r = unsafe {
            let i32t = self.lt(&Ty::Int(32));
            let mut lanes: Vec<_> = mask
                .iter()
                .map(|&i| c::LLVMConstInt(i32t, i as u64, 0))
                .collect();
            let mask = c::LLVMConstVector(lanes.as_mut_ptr(), lanes.len() as u32);
            let second = match &b {
                Some(b) => self.v(b)?,
                None => c::LLVMGetPoison(self.lt(&a.ty)),
            };
            c::LLVMBuildShuffleVector(self.b, self.v(&a)?, second, mask, NONAME)
        };
        Ok(self.mk(r, ty))
    }

    fn reduce_fadd(&self, vector: Value) -> PyResult<Value> {
        self.open()?;
        let (elem, _) = self.vector_of("reduce_fadd", &vector)?;
        if !elem.is_float() {
            return err(format!("reduce_fadd of a vector of {elem}"));
        }
        let name = "llvm.vector.reduce.fadd";
        // SAFETY: declaring the reduction for this vector type, and calling it with -0.0,
        // the identity of fadd, as the start value.
        let (f, fnty, start) = unsafe {
            let id = c::LLVMLookupIntrinsicID(name.as_ptr() as *const _, name.len());
            let mut tys = [self.lt(&vector.ty)];
            let f = c::LLVMGetIntrinsicDeclaration(self.m.module, id, tys.as_mut_ptr(), 1);
            (
                f,
                c::LLVMGlobalGetValueType(f),
                c::LLVMConstReal(self.lt(&elem), -0.0),
            )
        };
        let mut raw = [start, self.v(&vector)?];
        let r = self.call_raw(fnty, f, &mut raw, &elem).unwrap();
        self.fast(self.raw(&r)?);
        Ok(r)
    }

    fn alias_domain(&self, name: &str) -> PyResult<()> {
        self.open()?;
        let prefix = format!("pt.{}.{name}", self.m.name);
        let d = self.md_string(&prefix);
        let domain = self.md_node(&mut [d]);
        let r = self.md_string(&format!("{prefix}.tbaa"));
        let tbaa_root = self.md_node(&mut [r]);
        *self.alias.borrow_mut() = Some(AliasInfo {
            domain,
            tbaa_root,
            prefix,
            scopes: Default::default(),
            tbaa: Default::default(),
            arrays: Default::default(),
        });
        Ok(())
    }

    fn mark_array(&self, ptr: Value, scope: &str, noalias: Vec<String>) -> PyResult<()> {
        self.open()?;
        let p = self.v(&ptr)?;
        let mut guard = self.alias.borrow_mut();
        let Some(a) = guard.as_mut() else {
            return err("mark_array before alias_domain");
        };
        let s = self.scope(a, scope);
        let mut others: Vec<_> = noalias.iter().map(|n| self.scope(a, n)).collect();
        let scope_list = self.md_value(self.md_node(&mut [s]));
        let noalias_list = self.md_value(self.md_node(&mut others));
        a.arrays.insert(p as usize, (scope_list, noalias_list));
        drop(guard);
        // The claim holds for one call of the function. The declaration tells LLVM
        // where the scope starts, so that copies of the code (the function inlined
        // into a loop, then unrolled) get scopes of their own instead of claiming
        // that one iteration's accesses don't alias another's.
        let name = "llvm.experimental.noalias.scope.decl";
        // SAFETY: declaring the intrinsic (not overloaded) and calling it with the
        // scope list, metadata of the module's context.
        unsafe {
            let id = c::LLVMLookupIntrinsicID(name.as_ptr() as *const _, name.len());
            let f = c::LLVMGetIntrinsicDeclaration(self.m.module, id, std::ptr::null_mut(), 0);
            let mut args = [scope_list];
            c::LLVMBuildCall2(
                self.b,
                c::LLVMGlobalGetValueType(f),
                f,
                args.as_mut_ptr(),
                1,
                NONAME,
            );
        }
        Ok(())
    }

    fn load(&self, ty: PyType, ptr: Value, align: Option<u32>) -> PyResult<Value> {
        self.open()?;
        if ptr.ty != Ty::Ptr || !ty.0.is_first_class() {
            return err(format!("load of {} through {}", ty.0, ptr.ty));
        }
        // SAFETY: a load of a first-class type through a pointer value.
        let p = self.v(&ptr)?;
        let r = unsafe { c::LLVMBuildLoad2(self.b, self.lt(&ty.0), p, NONAME) };
        if let Some(a) = align.or_else(|| element_alignment(&ty.0)) {
            // SAFETY: setting the alignment of the load just built.
            unsafe { c::LLVMSetAlignment(r, a) };
        }
        self.annotate(r, p, &ty.0);
        Ok(self.mk(r, ty.0))
    }

    fn store(&self, value: Value, ptr: Value, align: Option<u32>) -> PyResult<()> {
        self.open()?;
        if ptr.ty != Ty::Ptr {
            return err(format!("store through {}", ptr.ty));
        }
        // SAFETY: a store of a first-class value through a pointer.
        let p = self.v(&ptr)?;
        let r = unsafe { c::LLVMBuildStore(self.b, self.v(&value)?, p) };
        if let Some(a) = align.or_else(|| element_alignment(&value.ty)) {
            // SAFETY: setting the alignment of the store just built.
            unsafe { c::LLVMSetAlignment(r, a) };
        }
        self.annotate(r, p, &value.ty);
        Ok(())
    }

    fn gep(&self, elem: PyType, ptr: Value, index: Operand) -> PyResult<Value> {
        self.open()?;
        let index = self.lit("gep", index, &Ty::Int(64))?;
        if ptr.ty != Ty::Ptr || !index.ty.is_int() || !elem.0.is_first_class() {
            return err(format!("gep of {} with {} index", ptr.ty, index.ty));
        }
        let mut idx = [self.v(&index)?];
        // SAFETY: an inbounds GEP over a first-class element type.
        let base = self.v(&ptr)?;
        let r = unsafe {
            c::LLVMBuildInBoundsGEP2(self.b, self.lt(&elem.0), base, idx.as_mut_ptr(), 1, NONAME)
        };
        self.derive(base, r);
        Ok(self.mk(r, Ty::Ptr))
    }

    fn gep_bytes(&self, ptr: Value, offset: Operand) -> PyResult<Value> {
        self.gep(PyType(Ty::Int(8)), ptr, offset)
    }

    fn field_ptr(&self, ty: PyType, ptr: Value, index: u32) -> PyResult<Value> {
        self.open()?;
        if ptr.ty != Ty::Ptr || !matches!(ty.0, Ty::Struct(_)) || ty.0.member(index).is_none() {
            return err(format!("field {index} of {} through {}", ty.0, ptr.ty));
        }
        // SAFETY: a struct GEP with a valid field index.
        let r =
            unsafe { c::LLVMBuildStructGEP2(self.b, self.lt(&ty.0), self.v(&ptr)?, index, NONAME) };
        Ok(self.mk(r, Ty::Ptr))
    }

    fn alloca(&self, ty: PyType, count: u32) -> PyResult<Value> {
        self.m.check_open()?;
        if !ty.0.is_first_class() || count == 0 {
            return err(format!("alloca of {count} x {}", ty.0));
        }
        // SAFETY: the alloca builder sits before the entry block's terminator.
        let r = unsafe {
            let r = if count == 1 {
                c::LLVMBuildAlloca(self.allocas.get(), self.lt(&ty.0), NONAME)
            } else {
                let n = c::LLVMConstInt(self.lt(&Ty::Int(64)), count as u64, 0);
                c::LLVMBuildArrayAlloca(self.allocas.get(), self.lt(&ty.0), n, NONAME)
            };
            c::LLVMSetAlignment(r, 64);
            r
        };
        Ok(self.mk(r, Ty::Ptr))
    }

    fn extract(&self, agg: Value, index: u32) -> PyResult<Value> {
        self.open()?;
        let t = agg.ty.member(index).cloned().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("no member {index} in {}", agg.ty))
        })?;
        // SAFETY: extracting an existing member.
        let r = unsafe { c::LLVMBuildExtractValue(self.b, self.v(&agg)?, index, NONAME) };
        Ok(self.mk(r, t))
    }

    fn insert(&self, agg: Value, value: Value, index: u32) -> PyResult<Value> {
        self.open()?;
        let t = agg.ty.member(index).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("no member {index} in {}", agg.ty))
        })?;
        if *t != value.ty {
            return err(format!(
                "member {index} of {} has type {t}, got {}",
                agg.ty, value.ty
            ));
        }
        // SAFETY: inserting a value of the member's type.
        let r = unsafe {
            c::LLVMBuildInsertValue(self.b, self.v(&agg)?, self.v(&value)?, index, NONAME)
        };
        Ok(self.mk(r, agg.ty))
    }

    fn aggregate(&self, ty: PyType, members: Vec<Value>) -> PyResult<Value> {
        let n = match &ty.0 {
            Ty::Struct(f) => f.len(),
            Ty::Array(_, n) => *n as usize,
            t => return err(format!("aggregate of {t}")),
        };
        if members.len() != n {
            return err(format!("{} has {n} members, got {}", ty.0, members.len()));
        }
        let mut v = self.undef(ty)?;
        for (k, m) in members.into_iter().enumerate() {
            v = self.insert(v, m, k as u32)?;
        }
        Ok(v)
    }

    fn function_ptr(&self, f: &Function) -> PyResult<Value> {
        self.open()?;
        Ok(self.konst(f.raw.get(self.m, "function")?, Ty::Ptr))
    }

    fn call(&self, f: &Function, args: Vec<Operand>) -> PyResult<Option<Value>> {
        self.open()?;
        let (fraw, fnty) = (
            f.raw.get(self.m, "function")?,
            f.fnty.get(self.m, "function")?,
        );
        if args.len() != f.params.len() {
            return err(format!(
                "{} takes {} arguments, got {}",
                f.name,
                f.params.len(),
                args.len()
            ));
        }
        let args: Vec<Value> = args
            .into_iter()
            .zip(&f.params)
            .map(|(a, t)| self.lit("call", a, t))
            .collect::<PyResult<_>>()?;
        f.signature_matches(&args)?;
        let mut raw: Vec<LLVMValueRef> = args.iter().map(|a| self.v(a)).collect::<PyResult<_>>()?;
        Ok(self.call_raw(fnty, fraw, &mut raw, &f.ret))
    }

    fn call_ptr(&self, f: Value, args: Vec<Value>, ret: Option<PyType>) -> PyResult<Option<Value>> {
        self.open()?;
        if f.ty != Ty::Ptr {
            return err(format!("call through {}", f.ty));
        }
        let ret = ret.map(|t| t.0).unwrap_or(Ty::Void);
        let mut ps: Vec<LLVMTypeRef> = args.iter().map(|a| self.lt(&a.ty)).collect();
        // SAFETY: a function type of first-class parameter types.
        let fnty =
            unsafe { c::LLVMFunctionType(self.lt(&ret), ps.as_mut_ptr(), ps.len() as u32, 0) };
        let mut raw: Vec<LLVMValueRef> = args.iter().map(|a| self.v(a)).collect::<PyResult<_>>()?;
        let fp = self.v(&f)?;
        Ok(self.call_raw(fnty, fp, &mut raw, &ret))
    }

    fn intrinsic(&self, which: Intrinsic, args: Vec<Operand>) -> PyResult<Value> {
        self.open()?;
        let args = self.many(which.name(), args)?;
        if args.len() != which.arity() {
            return err(format!(
                "{} takes {} arguments",
                which.name(),
                which.arity()
            ));
        }
        let t = args[0].ty.clone();
        if !t.is_float_like() || args.iter().any(|a| a.ty != t) {
            return err(format!(
                "{} needs float arguments of one type",
                which.name()
            ));
        }
        let name = which.name();
        // SAFETY: looking up a known intrinsic and declaring it for a float type.
        let (f, fnty) = unsafe {
            let id = c::LLVMLookupIntrinsicID(name.as_ptr() as *const _, name.len());
            let mut tys = [self.lt(&t)];
            let f = c::LLVMGetIntrinsicDeclaration(self.m.module, id, tys.as_mut_ptr(), 1);
            (f, c::LLVMGlobalGetValueType(f))
        };
        let mut raw: Vec<LLVMValueRef> = args.iter().map(|a| self.v(a)).collect::<PyResult<_>>()?;
        let r = self.call_raw(fnty, f, &mut raw, &t).unwrap();
        self.fast(self.raw(&r)?);
        Ok(r)
    }

    fn rng(&self, which: Rng, ctx: Value, args: Vec<Value>) -> PyResult<Option<Value>> {
        self.open()?;
        let (name, params, ret) = which.signature();
        if ctx.ty != Ty::Ptr
            || args.len() != params.len()
            || args.iter().zip(&params).any(|(a, t)| a.ty != *t)
        {
            let want: Vec<String> = params.iter().map(|t| t.to_string()).collect();
            return err(format!("{name}(ctx: ptr, {})", want.join(", ")));
        }
        let mut all = vec![Ty::Ptr];
        all.extend(params);
        let (f, fnty) = self.declare(name, &all, &ret, false);
        let mut raw = vec![self.v(&ctx)?];
        for a in &args {
            raw.push(self.v(a)?);
        }
        Ok(self.call_raw(fnty, f, &mut raw, &ret))
    }

    fn libm(&self, which: Libm, args: Vec<Operand>) -> PyResult<Value> {
        self.open()?;
        let args = self.many(which.c_name(), args)?;
        if args.len() != which.arity() {
            return err(format!(
                "{} takes {} arguments",
                which.c_name(),
                which.arity()
            ));
        }
        let t = args[0].ty.clone();
        if !t.is_float() || args.iter().any(|a| a.ty != t) {
            return err(format!(
                "{} needs float arguments of one type",
                which.c_name()
            ));
        }
        let f32 = t == Ty::F32;
        let name = if f32 {
            format!("{}f", which.c_name())
        } else {
            which.c_name().to_string()
        };
        let params = vec![t.clone(); args.len()];
        let (f, fnty) = self.declare(&name, &params, &t, true);
        let mut raw: Vec<LLVMValueRef> = args.iter().map(|a| self.v(a)).collect::<PyResult<_>>()?;
        let r = self.call_raw(fnty, f, &mut raw, &t).unwrap();
        self.fast(self.raw(&r)?);
        let variants = self.m.target.vector_variants.clone();
        if which.has_vector_variant() && !variants.is_empty() {
            let vparams = "v".repeat(args.len());
            let mut names = Vec::new();
            for (isa, lanes64) in variants {
                let lanes = if f32 { lanes64 * 2 } else { lanes64 };
                let vname = format!("_ZGV{isa}N{lanes}{vparams}_{name}");
                // Which functions libmvec has depends on the glibc version: checked
                // where the code will run. For other targets, the variants are as given.
                if self.m.target.runs_here && !crate::jit::target::has_symbol(&vname) {
                    continue;
                }
                names.push(format!("{vname}({vname})"));
                let n = cstring(&vname);
                // SAFETY: declaring the vector variant in this module (once).
                unsafe {
                    if c::LLVMGetNamedFunction(self.m.module, n.as_ptr()).is_null() {
                        let vt = c::LLVMVectorType(self.lt(&t), lanes);
                        let mut ps = vec![vt; args.len()];
                        let fty = c::LLVMFunctionType(vt, ps.as_mut_ptr(), ps.len() as u32, 0);
                        let vf = c::LLVMAddFunction(self.m.module, n.as_ptr(), fty);
                        self.m.vector_decls.borrow_mut().push(vf);
                    }
                }
            }
            if names.is_empty() {
                return Ok(r);
            }
            let k = "vector-function-abi-variant";
            let v = names.join(",");
            let call = self.raw(&r)?;
            // SAFETY: adding a string attribute to the call just built.
            unsafe {
                let a = c::LLVMCreateStringAttribute(
                    self.m.ctx,
                    k.as_ptr() as *const _,
                    k.len() as u32,
                    v.as_ptr() as *const _,
                    v.len() as u32,
                );
                c::LLVMAddCallSiteAttribute(call, llvm_sys::LLVMAttributeFunctionIndex, a);
            }
        }
        Ok(r)
    }

    fn rust_math(&self, which: RustMath, x: Value) -> PyResult<Value> {
        self.open()?;
        if !x.ty.is_float() {
            return err(format!("rust_math of {}", x.ty));
        }
        let t = x.ty.clone();
        let (f, fnty) = self.declare(
            which.symbol(t == Ty::F32),
            std::slice::from_ref(&t),
            &t,
            true,
        );
        let mut raw = [self.v(&x)?];
        let r = self.call_raw(fnty, f, &mut raw, &t).unwrap();
        self.fast(self.raw(&r)?);
        Ok(r)
    }

    /// Declare (once) a runtime function of the error path: `cold`, so that the
    /// blocks calling it are laid out away from the hot code and don't count for
    /// inlining and unrolling, and `noinline`.
    fn declare_cold(&self, name: &str, params: &[Ty]) -> (LLVMValueRef, LLVMTypeRef) {
        let (f, fnty) = self.declare(name, params, &Ty::Void, false);
        for a in ["cold", "noinline", "nounwind"] {
            add_fn_attr(self.m, f, a);
        }
        (f, fnty)
    }

    fn error_site(
        &self,
        kind: i32,
        flags: u32,
        exception: &str,
        message: &str,
        origin: &str,
    ) -> PyResult<Value> {
        self.open()?;
        let m = self.m;
        let i32t = self.lt(&Ty::Int(32));
        // the lengths of `PtStr` are `usize`
        let size_t = self.lt(&self.size_t());
        let mut fields = vec![
            // SAFETY: integer constants of this module's context.
            unsafe { c::LLVMConstInt(i32t, kind as u64, 0) },
            // SAFETY: as above.
            unsafe { c::LLVMConstInt(i32t, flags as u64, 0) },
        ];
        for text in [exception, message, origin] {
            if text.contains('\0') {
                return err("the strings of an error site can't contain NUL");
            }
            // SAFETY: a private constant global of this module holding the string and
            // its terminator.
            let g = unsafe {
                let init =
                    c::LLVMConstStringInContext2(m.ctx, text.as_ptr() as *const _, text.len(), 0);
                let g = c::LLVMAddGlobal(m.module, c::LLVMTypeOf(init), c"site_str".as_ptr());
                c::LLVMSetInitializer(g, init);
                c::LLVMSetGlobalConstant(g, 1);
                c::LLVMSetLinkage(g, llvm_sys::LLVMLinkage::LLVMPrivateLinkage);
                c::LLVMSetUnnamedAddress(g, llvm_sys::LLVMUnnamedAddr::LLVMGlobalUnnamedAddr);
                g
            };
            fields.push(g);
            // SAFETY: an integer constant of this module's context.
            fields.push(unsafe { c::LLVMConstInt(size_t, text.len() as u64, 0) });
        }
        // SAFETY: a private constant global with the layout of `PtErrorSite`: two i32,
        // then three (pointer, length) pairs.
        let g = unsafe {
            let init =
                c::LLVMConstStructInContext(m.ctx, fields.as_mut_ptr(), fields.len() as u32, 0);
            let g = c::LLVMAddGlobal(m.module, c::LLVMTypeOf(init), c"error_site".as_ptr());
            c::LLVMSetInitializer(g, init);
            c::LLVMSetGlobalConstant(g, 1);
            c::LLVMSetLinkage(g, llvm_sys::LLVMLinkage::LLVMPrivateLinkage);
            g
        };
        Ok(self.konst(g, Ty::Ptr))
    }

    fn rt_fail(&self, ctx: Value, site: Value) -> PyResult<()> {
        self.open()?;
        if ctx.ty != Ty::Ptr || site.ty != Ty::Ptr {
            return err("rt_fail(ctx: ptr, site: ptr)");
        }
        let (f, fnty) =
            self.declare_cold("ptl_rt_fail", &[Ty::Ptr, Ty::Ptr, Ty::Ptr, self.size_t()]);
        // SAFETY: constants of this module's context.
        let (null, zero) = unsafe {
            (
                c::LLVMConstNull(self.lt(&Ty::Ptr)),
                c::LLVMConstInt(self.lt(&self.size_t()), 0, 0),
            )
        };
        let mut raw = [self.v(&ctx)?, self.v(&site)?, null, zero];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_alloc(&self, ctx: Value, nbytes: Operand, owner_slot: Value) -> PyResult<Value> {
        self.open()?;
        let nbytes = self.i64_of("rt_alloc nbytes", nbytes)?;
        if ctx.ty != Ty::Ptr || nbytes.ty != Ty::Int(64) || owner_slot.ty != Ty::Ptr {
            return err("rt_alloc(ctx: ptr, nbytes: i64, owner_slot: ptr)");
        }
        // SAFETY: an integer constant of this module's context.
        let align = self.mk(
            unsafe { c::LLVMConstInt(self.lt(&Ty::Int(64)), 64, 0) },
            Ty::Int(64),
        );
        let (f, fnty) = self.declare(
            "ptl_rt_alloc",
            &[Ty::Ptr, self.size_t(), self.size_t(), Ty::Ptr],
            &Ty::Ptr,
            false,
        );
        let mut raw = [
            self.v(&ctx)?,
            self.size_t_arg(self.v(&nbytes)?),
            self.size_t_arg(self.v(&align)?),
            self.v(&owner_slot)?,
        ];
        Ok(self.call_raw(fnty, f, &mut raw, &Ty::Ptr).unwrap())
    }

    fn rt_alloc_result(
        &self,
        ctx: Value,
        nbytes: Operand,
        flags: Value,
        owner: Value,
    ) -> PyResult<Value> {
        self.open()?;
        let nbytes = self.i64_of("rt_alloc_result nbytes", nbytes)?;
        if ctx.ty != Ty::Ptr
            || nbytes.ty != Ty::Int(64)
            || flags.ty != Ty::Ptr
            || owner.ty != Ty::Ptr
        {
            return err("rt_alloc_result(ctx: ptr, nbytes: i64, flags: ptr, owner: ptr)");
        }
        // SAFETY: an integer constant of this module's context.
        let align = self.mk(
            unsafe { c::LLVMConstInt(self.lt(&Ty::Int(64)), 64, 0) },
            Ty::Int(64),
        );
        let (f, fnty) = self.declare(
            "ptl_rt_alloc_result",
            &[Ty::Ptr, self.size_t(), self.size_t(), Ty::Ptr, Ty::Ptr],
            &Ty::Ptr,
            false,
        );
        // new memory (or null), not reachable through any other pointer
        // SAFETY: an attribute on the declaration just looked up.
        unsafe {
            c::LLVMAddAttributeAtIndex(
                f,
                llvm_sys::LLVMAttributeReturnIndex,
                enum_attr(self.m, "noalias", 0),
            )
        };
        let mut raw = [
            self.v(&ctx)?,
            self.size_t_arg(self.v(&nbytes)?),
            self.size_t_arg(self.v(&align)?),
            self.v(&flags)?,
            self.v(&owner)?,
        ];
        Ok(self.call_raw(fnty, f, &mut raw, &Ty::Ptr).unwrap())
    }

    fn rt_release(&self, ctx: Value, data: Value, owner: Value, flags: Value) -> PyResult<()> {
        self.open()?;
        if ctx.ty != Ty::Ptr || data.ty != Ty::Ptr || owner.ty != Ty::Ptr || flags.ty != Ty::Int(32)
        {
            return err("rt_release(ctx: ptr, data: ptr, owner: ptr, flags: i32)");
        }
        let (f, fnty) = self.declare(
            "ptl_rt_release",
            &[Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Int(32)],
            &Ty::Void,
            false,
        );
        let mut raw = [
            self.v(&ctx)?,
            self.v(&data)?,
            self.v(&owner)?,
            self.v(&flags)?,
        ];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_scratch(&self, ctx: Value, nbytes: Operand, at_entry: bool) -> PyResult<Value> {
        self.open()?;
        let nbytes = self.i64_of("rt_scratch nbytes", nbytes)?;
        if ctx.ty != Ty::Ptr || nbytes.ty != Ty::Int(64) {
            return err("rt_scratch(ctx: ptr, nbytes: i64)");
        }
        // SAFETY: inspecting a value of this module.
        if at_entry && unsafe { c::LLVMIsAConstantInt(self.raw(&nbytes)?) }.is_null() {
            return err("rt_scratch at_entry needs a constant size");
        }
        let (f, fnty) = self.declare("ptl_rt_scratch", &[Ty::Ptr, self.size_t()], &Ty::Ptr, false);
        // Like malloc: new memory of `nbytes` (or null), not reachable through any other
        // pointer, that touches no memory LLVM sees. Its end is `rt_scratch_free`.
        scratch_attrs(self.m, f, ALLOC_UNINITIALIZED, MEM_INACCESSIBLE);
        let a = |kind: &str, value: u64| enum_attr(self.m, kind, value);
        // SAFETY: attributes on the declaration just looked up.
        unsafe {
            c::LLVMAddAttributeAtIndex(f, llvm_sys::LLVMAttributeReturnIndex, a("noalias", 0));
            // allocsize(1): the size is argument 1 (no element count)
            c::LLVMAddAttributeAtIndex(
                f,
                llvm_sys::LLVMAttributeFunctionIndex,
                a("allocsize", (1 << 32) | 0xFFFF_FFFF),
            );
        }
        let mut raw = [self.v(&ctx)?, self.size_t_arg(self.v(&nbytes)?)];
        if !at_entry {
            return Ok(self.call_raw(fnty, f, &mut raw, &Ty::Ptr).unwrap());
        }
        // SAFETY: the alloca builder sits before the entry block's terminator, after
        // the loads of captured values (`v` above) a parallel body starts with.
        let r = unsafe {
            c::LLVMBuildCall2(
                self.allocas.get(),
                fnty,
                f,
                raw.as_mut_ptr(),
                raw.len() as u32,
                NONAME,
            )
        };
        Ok(self.mk(r, Ty::Ptr))
    }

    fn rt_scratch_free(&self, ctx: Value, p: Value) -> PyResult<()> {
        self.open()?;
        if ctx.ty != Ty::Ptr || p.ty != Ty::Ptr {
            return err("rt_scratch_free(ctx: ptr, p: ptr)");
        }
        let (f, fnty) = self.declare("ptl_rt_scratch_free", &[Ty::Ptr, Ty::Ptr], &Ty::Void, false);
        scratch_attrs(self.m, f, 0, MEM_ARG | MEM_INACCESSIBLE);
        let mut raw = [self.v(&ctx)?, self.v(&p)?];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_decref(&self, ctx: Value, buffer: Value) -> PyResult<()> {
        self.open()?;
        if ctx.ty != Ty::Ptr || buffer.ty != Ty::Ptr {
            return err("rt_decref(ctx: ptr, buffer: ptr)");
        }
        let (f, fnty) = self.declare(
            "ptl_rt_buffer_decref",
            &[Ty::Ptr, Ty::Ptr],
            &Ty::Void,
            false,
        );
        let mut raw = [self.v(&ctx)?, self.v(&buffer)?];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_scratch_mark(&self, ctx: Value) -> PyResult<Value> {
        self.open()?;
        if ctx.ty != Ty::Ptr {
            return err("ctx must be a ptr");
        }
        let (f, fnty) = self.declare("ptl_rt_scratch_mark", &[Ty::Ptr], &Ty::Int(64), false);
        let mut raw = [self.v(&ctx)?];
        Ok(self.call_raw(fnty, f, &mut raw, &Ty::Int(64)).unwrap())
    }

    fn rt_scratch_release(&self, ctx: Value, mark: Value) -> PyResult<()> {
        self.open()?;
        if ctx.ty != Ty::Ptr || mark.ty != Ty::Int(64) {
            return err("rt_scratch_release(ctx: ptr, mark: i64)");
        }
        let (f, fnty) = self.declare(
            "ptl_rt_scratch_release",
            &[Ty::Ptr, Ty::Int(64)],
            &Ty::Void,
            false,
        );
        let mut raw = [self.v(&ctx)?, self.v(&mark)?];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_error_frame(&self, ctx: Value, step: i64) -> PyResult<()> {
        self.open()?;
        if ctx.ty != Ty::Ptr {
            return err("ctx must be a ptr");
        }
        let (f, fnty) = self.declare_cold("ptl_rt_error_frame", &[Ty::Ptr, Ty::Int(64)]);
        // SAFETY: an integer constant of this module's context.
        let step = unsafe { c::LLVMConstInt(self.lt(&Ty::Int(64)), step as u64, 1) };
        let mut raw = [self.v(&ctx)?, step];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_error_iteration(
        &self,
        ctx: Value,
        iteration: Operand,
        drop_frames: bool,
    ) -> PyResult<()> {
        self.open()?;
        let iteration = self.i64_of("rt_error_iteration iteration", iteration)?;
        if ctx.ty != Ty::Ptr {
            return err("ctx must be a ptr");
        }
        let (f, fnty) = self.declare_cold(
            "ptl_rt_error_iteration",
            &[Ty::Ptr, Ty::Int(64), Ty::Int(32)],
        );
        // SAFETY: an integer constant of this module's context.
        let drop_frames = unsafe { c::LLVMConstInt(self.lt(&Ty::Int(32)), drop_frames as u64, 0) };
        let mut raw = [self.v(&ctx)?, self.v(&iteration)?, drop_frames];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn rt_clock_ns(&self) -> PyResult<Value> {
        self.open()?;
        let (f, fnty) = self.declare("ptl_rt_clock_ns", &[], &Ty::Int(64), false);
        Ok(self.call_raw(fnty, f, &mut [], &Ty::Int(64)).unwrap())
    }

    fn rt_counter_add(&self, counter: Value, n: Operand) -> PyResult<()> {
        self.open()?;
        let n = self.i64_of("rt_counter_add n", n)?;
        if counter.ty != Ty::Ptr || n.ty != Ty::Int(64) {
            return err("rt_counter_add(counter: ptr, n: i64)");
        }
        let (f, fnty) = self.declare(
            "ptl_rt_counter_add",
            &[Ty::Ptr, Ty::Int(64)],
            &Ty::Void,
            false,
        );
        let mut raw = [self.v(&counter)?, self.v(&n)?];
        self.call_raw(fnty, f, &mut raw, &Ty::Void);
        Ok(())
    }

    fn ret(&self, value: Option<Operand>) -> PyResult<()> {
        self.open()?;
        let ret_ty = self.ret.borrow().clone();
        let value = match value {
            Some(x) if ret_ty != Ty::Void => Some(self.lit("ret", x, &ret_ty)?),
            Some(Operand::Value(v)) => Some(v),
            Some(_) => return err("ret of a literal in a function returning void"),
            None => None,
        };
        match (value, &ret_ty) {
            (None, Ty::Void) => {
                // SAFETY: the function returns void.
                unsafe { c::LLVMBuildRetVoid(self.b) };
            }
            (Some(v), t) if &v.ty == t => {
                // SAFETY: the value has the function's return type.
                unsafe { c::LLVMBuildRet(self.b, self.v(&v)?) };
            }
            (v, t) => {
                return err(format!(
                    "ret of {} in a function returning {t}",
                    v.map_or("nothing".to_string(), |v| v.ty.to_string())
                ));
            }
        }
        Ok(())
    }
}

#[pymethods]
impl Builder {
    /// What the module's code is generated for (`Module.target`): code that depends on
    /// it reads it here, such as the layout of the kernel ABI's array
    /// (`Target.ptarray_offsets`).
    #[getter]
    fn target(&self, py: Python<'_>) -> PyResult<super::PyTarget> {
        self.with(py, |cx| Ok(super::PyTarget(cx.m.target.clone())))
    }

    // ------------------------------------------------------------ constants

    fn const_int(&self, py: Python<'_>, ty: PyType, value: i128) -> PyResult<Value> {
        self.with(py, |cx| cx.const_int(ty, value))
    }

    fn const_float(&self, py: Python<'_>, ty: PyType, value: f64) -> PyResult<Value> {
        self.with(py, |cx| cx.const_float(ty, value))
    }

    /// An i64 constant.
    fn i64(&self, py: Python<'_>, value: i128) -> PyResult<Value> {
        self.with(py, |cx| cx.i64(value))
    }

    /// An i32 constant.
    fn i32(&self, py: Python<'_>, value: i128) -> PyResult<Value> {
        self.with(py, |cx| cx.i32(value))
    }

    /// An i8 constant.
    fn i8(&self, py: Python<'_>, value: i128) -> PyResult<Value> {
        self.with(py, |cx| cx.i8(value))
    }

    /// A double constant.
    fn f64(&self, py: Python<'_>, value: f64) -> PyResult<Value> {
        self.with(py, |cx| cx.f64(value))
    }

    /// A float constant.
    fn f32(&self, py: Python<'_>, value: f64) -> PyResult<Value> {
        self.with(py, |cx| cx.f32(value))
    }

    fn const_bool(&self, py: Python<'_>, value: bool) -> PyResult<Value> {
        self.with(py, |cx| Ok(cx.const_bool(value)))
    }

    /// The null pointer.
    fn null(&self, py: Python<'_>) -> PyResult<Value> {
        self.with(py, |cx| Ok(cx.null()))
    }

    /// The all-zero value of a type (also structs and arrays).
    fn zero(&self, py: Python<'_>, ty: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.zero(ty))
    }

    fn undef(&self, py: Python<'_>, ty: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.undef(ty))
    }

    /// Pointer to a constant NUL-terminated string.
    fn cstr(&self, py: Python<'_>, s: &str) -> PyResult<Value> {
        self.with(py, |cx| cx.cstr(s))
    }

    /// Pointer to a private constant array of `ty` (a float or integer type) holding
    /// `values`.
    fn const_array(&self, py: Python<'_>, ty: PyType, values: Vec<f64>) -> PyResult<Value> {
        self.with(py, |cx| cx.const_array(ty, values))
    }

    /// Pointer to private constant bytes `data`, aligned to `align` bytes: the contents
    /// of an array constant, or a kernel saved to be loaded at run time.
    #[pyo3(signature = (data, align = 1))]
    fn const_bytes(&self, py: Python<'_>, data: &[u8], align: u32) -> PyResult<Value> {
        self.with(py, |cx| cx.const_bytes(data, align))
    }

    /// Pointer to a new global `name` of the module holding a pointer, NULL at first:
    /// an entry of its link table, which its code loads. An `exported` one keeps a
    /// symbol (`Module.symbol(name)`), so that its address can be looked up once the
    /// module is compiled (`CompiledModule.address(name)`) and the entry written from
    /// outside; the others are the module's own.
    #[pyo3(signature = (name, exported = false))]
    fn global_ptr(&self, py: Python<'_>, name: &str, exported: bool) -> PyResult<Value> {
        self.with(py, |cx| cx.global_ptr(name, exported))
    }

    /// Pointer to a new global `name` of the module: `size` writable bytes, zero at
    /// first, aligned to `align` bytes. An `exported` one keeps a symbol, so that its
    /// address can be looked up once the module is compiled
    /// (`CompiledModule.address(name)`) and read from outside, as the program's
    /// profile counters are:
    ///
    ///     cells = b.global_zeros("profile", 8 * n, 8, exported=True)
    #[pyo3(signature = (name, size, align = 8, exported = false))]
    fn global_zeros(
        &self,
        py: Python<'_>,
        name: &str,
        size: u64,
        align: u32,
        exported: bool,
    ) -> PyResult<Value> {
        self.with(py, |cx| cx.global_zeros(name, size, align, exported))
    }

    /// Give float instructions built from now on only `contract` (`on`), or the
    /// module's flags again; returns the previous setting. For code whose accuracy
    /// depends on evaluation order, like split constants.
    fn strict_fp(&self, py: Python<'_>, on: bool) -> PyResult<bool> {
        self.with(py, |cx| Ok(cx.strict_fp(on)))
    }

    // ------------------------------------------------------------ integer arithmetic

    /// `nsw`: the result doesn't overflow as a signed integer (lets LLVM simplify).
    #[pyo3(signature = (a, b, nsw = false))]
    fn add(&self, py: Python<'_>, a: Operand, b: Operand, nsw: bool) -> PyResult<Value> {
        self.with(py, |cx| cx.add(a, b, nsw))
    }

    #[pyo3(signature = (a, b, nsw = false))]
    fn sub(&self, py: Python<'_>, a: Operand, b: Operand, nsw: bool) -> PyResult<Value> {
        self.with(py, |cx| cx.sub(a, b, nsw))
    }

    #[pyo3(signature = (a, b, nsw = false))]
    fn mul(&self, py: Python<'_>, a: Operand, b: Operand, nsw: bool) -> PyResult<Value> {
        self.with(py, |cx| cx.mul(a, b, nsw))
    }

    /// Signed division. Division by zero (or MIN / -1) is undefined: check first.
    fn sdiv(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.sdiv(a, b))
    }

    fn udiv(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.udiv(a, b))
    }

    fn srem(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.srem(a, b))
    }

    fn urem(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.urem(a, b))
    }

    fn shl(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.shl(a, b))
    }

    fn lshr(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.lshr(a, b))
    }

    fn ashr(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.ashr(a, b))
    }

    fn and_(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.and_(a, b))
    }

    fn or_(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.or_(a, b))
    }

    fn xor(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.xor(a, b))
    }

    /// The smaller of two signed integers.
    fn smin(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.smin(a, b))
    }

    /// The larger of two signed integers.
    fn smax(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.smax(a, b))
    }

    /// The smaller of two unsigned integers.
    fn umin(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.umin(a, b))
    }

    /// The larger of two unsigned integers.
    fn umax(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.umax(a, b))
    }

    fn not_(&self, py: Python<'_>, a: Value) -> PyResult<Value> {
        self.with(py, |cx| cx.not_(a))
    }

    fn neg(&self, py: Python<'_>, a: Value) -> PyResult<Value> {
        self.with(py, |cx| cx.neg(a))
    }

    // ------------------------------------------------------------ float arithmetic

    fn fadd(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.fadd(a, b))
    }

    fn fsub(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.fsub(a, b))
    }

    fn fmul(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.fmul(a, b))
    }

    fn fdiv(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.fdiv(a, b))
    }

    fn frem(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.frem(a, b))
    }

    fn fneg(&self, py: Python<'_>, a: Value) -> PyResult<Value> {
        self.with(py, |cx| cx.fneg(a))
    }

    // ------------------------------------------------------------ vectors

    /// A vector of `n` copies of `value` (an integer or float): `b.splat(x, 4)` is
    /// `<x, x, x, x>`, to multiply a vector by a scalar.
    fn splat(&self, py: Python<'_>, value: Value, n: u32) -> PyResult<Value> {
        self.with(py, |cx| cx.splat(value, n))
    }

    /// Element `index` (an i32/i64 value or an int) of `vector`.
    fn extract_element(&self, py: Python<'_>, vector: Value, index: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.extract_element(vector, index))
    }

    /// `vector` with element `index` replaced by `value`.
    fn insert_element(
        &self,
        py: Python<'_>,
        vector: Value,
        value: Operand,
        index: Operand,
    ) -> PyResult<Value> {
        self.with(py, |cx| cx.insert_element(vector, value, index))
    }

    /// LLVM's shufflevector: a vector whose elements are those of `a` (followed by
    /// those of `b`) at the indices in `mask`. For example `b.shuffle(v, [3, 2, 1, 0])`
    /// reverses a vector of 4, to load elements that are a negative stride apart with
    /// one vector load.
    #[pyo3(signature = (a, mask, b=None))]
    fn shuffle(
        &self,
        py: Python<'_>,
        a: Value,
        mask: Vec<u32>,
        b: Option<Value>,
    ) -> PyResult<Value> {
        self.with(py, |cx| cx.shuffle(a, b, mask))
    }

    /// The sum of the elements of a float vector: a horizontal reduction, as a tree
    /// with the module's fast-math flags (else in element order). For example the end
    /// of a dot product accumulated in a vector.
    fn reduce_fadd(&self, py: Python<'_>, vector: Value) -> PyResult<Value> {
        self.with(py, |cx| cx.reduce_fadd(vector))
    }

    // ------------------------------------------------------------ comparisons

    fn icmp(&self, py: Python<'_>, pred: ICmp, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.icmp(pred, a, b))
    }

    /// `a == b` (integers or pointers).
    fn eq(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.eq(a, b))
    }

    /// `a != b` (integers or pointers).
    fn ne(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.ne(a, b))
    }

    /// `a < b`, signed.
    fn slt(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.slt(a, b))
    }

    /// `a <= b`, signed.
    fn sle(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.sle(a, b))
    }

    /// `a > b`, signed.
    fn sgt(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.sgt(a, b))
    }

    /// `a >= b`, signed.
    fn sge(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.sge(a, b))
    }

    /// `a < b`, unsigned.
    fn ult(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.ult(a, b))
    }

    /// `a <= b`, unsigned.
    fn ule(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.ule(a, b))
    }

    /// `a > b`, unsigned.
    fn ugt(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.ugt(a, b))
    }

    /// `a >= b`, unsigned.
    fn uge(&self, py: Python<'_>, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.uge(a, b))
    }

    fn fcmp(&self, py: Python<'_>, pred: FCmp, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.fcmp(pred, a, b))
    }

    /// `a` if `cond` else `b`. A constant condition picks its operand.
    fn select(&self, py: Python<'_>, cond: Value, a: Operand, b: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.select(cond, a, b))
    }

    // ------------------------------------------------------------ casts

    fn trunc(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.trunc(v, to))
    }

    fn zext(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.zext(v, to))
    }

    fn sext(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.sext(v, to))
    }

    fn fptrunc(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.fptrunc(v, to))
    }

    fn fpext(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.fpext(v, to))
    }

    /// Float to signed integer. Out-of-range values give poison: clamp first if needed.
    fn fptosi(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.fptosi(v, to))
    }

    fn fptoui(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.fptoui(v, to))
    }

    fn sitofp(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.sitofp(v, to))
    }

    fn uitofp(&self, py: Python<'_>, v: Value, to: PyType) -> PyResult<Value> {
        self.with(py, |cx| cx.uitofp(v, to))
    }

    // ------------------------------------------------------------ memory

    /// Start alias information for this function: a scope domain and a TBAA root named
    /// after `name` (unique in the module).
    fn alias_domain(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        self.with(py, |cx| cx.alias_domain(name))
    }

    /// `ptr` points into an array in scope `scope` that doesn't overlap the arrays of
    /// scopes `noalias`. Loads and stores through it (and through pointers derived from
    /// it) get scoped-alias and type-based alias metadata. The caller guarantees the
    /// claim (written outputs of a task never overlap its inputs or each other).
    fn mark_array(
        &self,
        py: Python<'_>,
        ptr: Value,
        scope: &str,
        noalias: Vec<String>,
    ) -> PyResult<()> {
        self.with(py, |cx| cx.mark_array(ptr, scope, noalias))
    }

    /// Load a value of type `ty`. `align` in bytes (default: the type's ABI alignment).
    #[pyo3(signature = (ty, ptr, align = None))]
    fn load(&self, py: Python<'_>, ty: PyType, ptr: Value, align: Option<u32>) -> PyResult<Value> {
        self.with(py, |cx| cx.load(ty, ptr, align))
    }

    #[pyo3(signature = (value, ptr, align = None))]
    fn store(&self, py: Python<'_>, value: Value, ptr: Value, align: Option<u32>) -> PyResult<()> {
        self.with(py, |cx| cx.store(value, ptr, align))
    }

    /// Address of element `index` of an array of `elem` starting at `ptr` (inbounds).
    fn gep(&self, py: Python<'_>, elem: PyType, ptr: Value, index: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.gep(elem, ptr, index))
    }

    /// `ptr + offset` bytes (inbounds).
    fn gep_bytes(&self, py: Python<'_>, ptr: Value, offset: Operand) -> PyResult<Value> {
        self.with(py, |cx| cx.gep_bytes(ptr, offset))
    }

    /// Address of field `index` of a struct of type `ty` at `ptr`.
    fn field_ptr(&self, py: Python<'_>, ty: PyType, ptr: Value, index: u32) -> PyResult<Value> {
        self.with(py, |cx| cx.field_ptr(ty, ptr, index))
    }

    /// Stack memory for `count` values of `ty`, in the entry block (64-byte aligned).
    #[pyo3(signature = (ty, count = 1))]
    fn alloca(&self, py: Python<'_>, ty: PyType, count: u32) -> PyResult<Value> {
        self.with(py, |cx| cx.alloca(ty, count))
    }

    // ------------------------------------------------------------ aggregates

    fn extract(&self, py: Python<'_>, agg: Value, index: u32) -> PyResult<Value> {
        self.with(py, |cx| cx.extract(agg, index))
    }

    fn insert(&self, py: Python<'_>, agg: Value, value: Value, index: u32) -> PyResult<Value> {
        self.with(py, |cx| cx.insert(agg, value, index))
    }

    /// A struct or array value from its members.
    fn aggregate(&self, py: Python<'_>, ty: PyType, members: Vec<Value>) -> PyResult<Value> {
        self.with(py, |cx| cx.aggregate(ty, members))
    }

    // ------------------------------------------------------------ calls

    /// The address of the function `f` of this module (one it defines or declares), as
    /// a ptr value: for code that hands a function on, such as a package's entry giving
    /// the runtime its kernel and its release function.
    fn function_ptr(&self, py: Python<'_>, f: PyRef<'_, Function>) -> PyResult<Value> {
        self.with(py, |cx| cx.function_ptr(&f))
    }

    /// Call a function of this module.
    fn call(
        &self,
        py: Python<'_>,
        f: PyRef<'_, Function>,
        args: Vec<Operand>,
    ) -> PyResult<Option<Value>> {
        self.with(py, |cx| cx.call(&f, args))
    }

    /// Call the function at address `f` (a ptr value) with `args`, returning `ret`
    /// (None: void). For functions outside the module (kernels), whose address is only
    /// known at run time (loaded from the link table, not part of the IR).
    #[pyo3(signature = (f, args, ret = None))]
    fn call_ptr(
        &self,
        py: Python<'_>,
        f: Value,
        args: Vec<Value>,
        ret: Option<PyType>,
    ) -> PyResult<Option<Value>> {
        self.with(py, |cx| cx.call_ptr(f, args, ret))
    }

    /// A float intrinsic, overloaded on the operands' type.
    fn intrinsic(&self, py: Python<'_>, which: Intrinsic, args: Vec<Operand>) -> PyResult<Value> {
        self.with(py, |cx| cx.intrinsic(which, args))
    }

    /// Draw from the call context's random state: `b.rng(ir.Rng.Normal, ctx)`,
    /// `b.rng(ir.Rng.Gamma, ctx, [shape])`, ... Returns the value (None for the fills).
    #[pyo3(signature = (which, ctx, args = vec![]))]
    fn rng(
        &self,
        py: Python<'_>,
        which: Rng,
        ctx: Value,
        args: Vec<Value>,
    ) -> PyResult<Option<Value>> {
        self.with(py, |cx| cx.rng(which, ctx, args))
    }

    /// A libm function (`f`-suffixed for float). Advertises libmvec SIMD variants so the
    /// loop vectorizer can use them.
    fn libm(&self, py: Python<'_>, which: Libm, args: Vec<Operand>) -> PyResult<Value> {
        self.with(py, |cx| cx.libm(which, args))
    }

    /// A scalar function precompiled in Rust.
    fn rust_math(&self, py: Python<'_>, which: RustMath, x: Value) -> PyResult<Value> {
        self.with(py, |cx| cx.rust_math(which, x))
    }

    // ------------------------------------------------------------ runtime

    /// A pointer to a constant `PtErrorSite` of the module (`runtime/error.rs`): a
    /// place that can fail, of the error kind `kind` (`ERR_VALUE` etc.) with `flags`
    /// (`PT_RECOVERABLE`), the qualified name of its exception class, its message, and
    /// the node it belongs to. The strings must not contain NUL. Make one per site and
    /// module, and fail at it with `rt_fail`:
    ///
    /// ```python
    /// site = b.error_site(ERR_VALUE, 0, "ValueError", "shapes don't match", "Add")
    /// ```
    #[pyo3(signature = (kind, flags, exception, message, origin))]
    fn error_site(
        &self,
        py: Python<'_>,
        kind: i32,
        flags: u32,
        exception: &str,
        message: &str,
        origin: &str,
    ) -> PyResult<Value> {
        self.with(py, |cx| {
            cx.error_site(kind, flags, exception, message, origin)
        })
    }

    /// Report a failure at the error site `site` on `ctx`; the function should then
    /// return nonzero. The call is cold: the code around it is laid out for not
    /// failing.
    fn rt_fail(&self, py: Python<'_>, ctx: Value, site: Value) -> PyResult<()> {
        self.with(py, |cx| cx.rt_fail(ctx, site))
    }

    /// A new buffer of `nbytes` (i64), 64-byte aligned. Writes the owning reference to
    /// `owner_slot` and returns the data pointer (null on failure, with the error set).
    fn rt_alloc(
        &self,
        py: Python<'_>,
        ctx: Value,
        nbytes: Operand,
        owner_slot: Value,
    ) -> PyResult<Value> {
        self.with(py, |cx| cx.rt_alloc(ctx, nbytes, owner_slot))
    }

    /// The memory of an output of `nbytes` (i64), 64-byte aligned, of the kind the
    /// output's flags at `flags` (an i32) ask for: scratch memory for
    /// `PT_WANT_SCRATCH`, else a new buffer, whose reference goes to `owner`. The flags
    /// then say which (`crate::abi`). Returns the data pointer (null on failure, with
    /// the error set).
    fn rt_alloc_result(
        &self,
        py: Python<'_>,
        ctx: Value,
        nbytes: Operand,
        flags: Value,
        owner: Value,
    ) -> PyResult<Value> {
        self.with(py, |cx| cx.rt_alloc_result(ctx, nbytes, flags, owner))
    }

    /// Free what an output holds, by its `data`, `owner` and `flags` (an i32): the
    /// reference to `owner` for `PT_OWNED`, the scratch memory at `data` for
    /// `PT_SCRATCH`.
    fn rt_release(
        &self,
        py: Python<'_>,
        ctx: Value,
        data: Value,
        owner: Value,
        flags: Value,
    ) -> PyResult<()> {
        self.with(py, |cx| cx.rt_release(ctx, data, owner, flags))
    }

    /// Scratch memory: `nbytes` (i64), 64-byte aligned, valid until `rt_scratch_free`
    /// or the release of an earlier mark. Null on failure, with the error set.
    /// `at_entry`: taken in the entry block of the function (or parallel body) being
    /// built, once per call, wherever this is asked; `nbytes` must be a constant.
    #[pyo3(signature = (ctx, nbytes, at_entry = false))]
    fn rt_scratch(
        &self,
        py: Python<'_>,
        ctx: Value,
        nbytes: Operand,
        at_entry: bool,
    ) -> PyResult<Value> {
        self.with(py, |cx| cx.rt_scratch(ctx, nbytes, at_entry))
    }

    /// Give up the scratch memory `p` (a result of `rt_scratch`; anything else is
    /// ignored). LLVM sees that it may touch `p`'s memory, so nothing that uses `p` moves
    /// past it.
    fn rt_scratch_free(&self, py: Python<'_>, ctx: Value, p: Value) -> PyResult<()> {
        self.with(py, |cx| cx.rt_scratch_free(ctx, p))
    }

    /// Give up a buffer reference (`buffer`: a PtBuffer pointer, may be null).
    fn rt_decref(&self, py: Python<'_>, ctx: Value, buffer: Value) -> PyResult<()> {
        self.with(py, |cx| cx.rt_decref(ctx, buffer))
    }

    /// The error reported on `ctx` passes up through a level of the program, which
    /// failed at its step `step`: record it in the error's path.
    fn rt_error_frame(&self, py: Python<'_>, ctx: Value, step: i64) -> PyResult<()> {
        self.with(py, |cx| cx.rt_error_frame(ctx, step))
    }

    /// The error reported on `ctx` passes out of iteration `iteration` (i64) of a
    /// loop; the next frame takes it. With `drop_frames`, the frames recorded so far
    /// are dropped: they are steps of a graph that isn't one of the user's, such as a
    /// Blockwise's core.
    #[pyo3(signature = (ctx, iteration, drop_frames = false))]
    fn rt_error_iteration(
        &self,
        py: Python<'_>,
        ctx: Value,
        iteration: Operand,
        drop_frames: bool,
    ) -> PyResult<()> {
        self.with(py, |cx| cx.rt_error_iteration(ctx, iteration, drop_frames))
    }

    /// Nanoseconds on a monotonic clock (i64), for profiling.
    fn rt_clock_ns(&self, py: Python<'_>) -> PyResult<Value> {
        self.with(py, |cx| cx.rt_clock_ns())
    }

    /// Add `n` (i64) to the u64 at `counter`, atomically (profiling counters).
    fn rt_counter_add(&self, py: Python<'_>, counter: Value, n: Operand) -> PyResult<()> {
        self.with(py, |cx| cx.rt_counter_add(counter, n))
    }

    /// Mark the scratch position (an i64 token for `rt_scratch_release`).
    fn rt_scratch_mark(&self, py: Python<'_>, ctx: Value) -> PyResult<Value> {
        self.with(py, |cx| cx.rt_scratch_mark(ctx))
    }

    /// Release the scratch handed out since `mark`.
    fn rt_scratch_release(&self, py: Python<'_>, ctx: Value, mark: Value) -> PyResult<()> {
        self.with(py, |cx| cx.rt_scratch_release(ctx, mark))
    }

    // ------------------------------------------------------------ control flow

    /// Return from the function. Ends the current block.
    #[pyo3(signature = (value = None))]
    fn ret(&self, py: Python<'_>, value: Option<Operand>) -> PyResult<()> {
        self.with(py, |cx| cx.ret(value))
    }

    // ------------------------------------------------------------ control flow

    /// The current block has ended (with `ret`).
    #[getter]
    fn terminated(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |cx| Ok(cx.is_terminated()))
    }

    /// `with b.loop(n) as i:` runs the body for i = 0 .. n-1 (i64).
    #[pyo3(name = "loop")]
    fn loop_(slf: Py<Self>, py: Python<'_>, n: Operand) -> PyResult<Loop> {
        let n = slf.get().with(py, |b| {
            b.open()?;
            let n = b.i64_of("loop count", n)?;
            b.v(&n)?;
            Ok(n)
        })?;
        Ok(Loop {
            b: slf,
            n,
            state: None,
        })
    }

    /// `with b.parallel(ctx, n, grain) as r:` a loop over `0..n` split into chunks of
    /// `grain` (i64s) that may run in parallel (the runtime's `parallel_for`). Inside the
    /// block, code goes into an outlined body function, called per chunk with its own
    /// context; `r.start`, `r.end` are the chunk's bounds. Values of the enclosing
    /// function used inside are captured automatically, and `ctx` stands for the
    /// chunk's context there. After the block, `r.result` (i32) is the runtime's result:
    /// nonzero if a chunk failed (the error is set on `ctx`).
    ///
    /// Chunks must not write memory another chunk reads or writes. Captured values must
    /// be scalars or pointers.
    fn parallel(
        slf: Py<Self>,
        py: Python<'_>,
        ctx: Value,
        n: Operand,
        grain: Operand,
    ) -> PyResult<Parallel> {
        let (n, grain) = slf.get().with(py, |b| {
            b.open()?;
            let n = b.i64_of("parallel: n", n)?;
            let grain = b.i64_of("parallel: grain", grain)?;
            for (what, v, t) in [
                ("ctx", &ctx, Ty::Ptr),
                ("n", &n, Ty::Int(64)),
                ("grain", &grain, Ty::Int(64)),
            ] {
                b.v(v)?;
                if v.ty != t {
                    return err(format!("parallel: {what} must be {t}"));
                }
            }
            Ok((n, grain))
        })?;
        Ok(Parallel {
            b: slf,
            ctx,
            n,
            grain,
            parent_block: None,
            start: None,
            end: None,
            result: None,
        })
    }

    /// `with b.if_(cond):` runs the body if `cond` (i1) is true.
    #[pyo3(name = "if_")]
    fn if_(slf: Py<Self>, py: Python<'_>, cond: Value) -> PyResult<If> {
        slf.get().with(py, |b| {
            b.open()?;
            b.v(&cond)?;
            if !cond.ty.is_bool() {
                return err(format!("if condition of type {}", cond.ty));
            }
            Ok(())
        })?;
        Ok(If {
            b: slf,
            cond,
            done: None,
            branch: None,
        })
    }

    /// `with b.else_():` right after a `with b.if_(cond):` block runs the body if `cond`
    /// was false.
    #[pyo3(name = "else_")]
    fn else_(slf: Py<Self>, py: Python<'_>) -> PyResult<Else> {
        let done = slf.get().with(py, |b| {
            b.m.check_open()?;
            let Some((branch, done)) = b.last_if.take() else {
                return err("else_ must directly follow a `with b.if_(...)` block");
            };
            // SAFETY: `done` is a live block of this function, `branch` the conditional
            // branch of the if that ended in it.
            let fresh = unsafe { b.block() == done && c::LLVMGetFirstInstruction(done).is_null() };
            if !fresh {
                return err("else_ must directly follow a `with b.if_(...)` block");
            }
            let other = b.new_block(c"else");
            // SAFETY: successor 1 of a conditional branch is its false target.
            unsafe { c::LLVMSetSuccessor(branch, 1, other) };
            b.position(other);
            Ok(b.h(done))
        })?;
        Ok(Else {
            b: slf,
            done: Some(done),
        })
    }

    /// Loop with carried values: `acc = init; for i in 0..n: acc = body(i, *acc)`;
    /// returns the final values (a list). `body` returns the new values: a sequence of
    /// the init types, or the value itself if there is one.
    ///
    /// With `until=True` the body returns one more value, an i1 stop flag; the loop
    /// ends after the first step that sets it, and the flag is returned last (false
    /// when no step ran).
    #[pyo3(signature = (n, init, body, until=false))]
    fn fold(
        &self,
        py: Python<'_>,
        n: Operand,
        init: Vec<Value>,
        body: Py<PyAny>,
        until: bool,
    ) -> PyResult<Vec<Value>> {
        // the body runs without the module's lock: it builds with this builder
        let (fold, args) = self.with(py, |cx| cx.fold_start(n, &init))?;
        let res = body.call1(py, PyTuple::new(py, args)?);
        self.with(py, |cx| cx.fold_end(py, fold, res, until))
    }

    /// `then()` if `cond` else `else_()`; both return values of the same types (a
    /// sequence, one value, or None for none), which are merged and returned as a list.
    /// For branches without values, `with b.if_(cond): ...` and `with b.else_(): ...`
    /// read better.
    fn if_else(
        &self,
        py: Python<'_>,
        cond: Value,
        then: Py<PyAny>,
        else_: Py<PyAny>,
    ) -> PyResult<Vec<Value>> {
        let (tb, eb, done) = self.with(py, |cx| {
            cx.open()?;
            if !cond.ty.is_bool() {
                return err(format!("if_else condition of type {}", cond.ty));
            }
            let cr = cx.v(&cond)?;
            let tb = cx.new_block(c"then");
            let eb = cx.new_block(c"else");
            let done = cx.new_block(c"endif");
            cx.cond_br(cr, tb, eb);
            Ok((tb, eb, done))
        })?;
        // each branch runs without the module's lock: it builds with this builder
        let arm =
            |bb: LLVMBasicBlockRef, f: &Py<PyAny>| -> PyResult<(Vec<Value>, LLVMBasicBlockRef)> {
                self.with(py, |cx| {
                    cx.position(bb);
                    *cx.depth.borrow_mut() += 1;
                    Ok(())
                })?;
                let r = f.call0(py);
                self.with(py, |cx| {
                    *cx.depth.borrow_mut() -= 1;
                    let vals: Vec<Value> = values_of(py, r?)?;
                    for v in &vals {
                        cx.v(v)?;
                    }
                    if cx.is_terminated() {
                        return err("if_else branches must not end their block");
                    }
                    let end = cx.block();
                    cx.br(done);
                    Ok((vals, end))
                })
            };
        let (tv, tend) = arm(tb, &then)?;
        let (ev, eend) = arm(eb, &else_)?;
        self.with(py, |cx| {
            let tys: Vec<Ty> = tv.iter().map(|v| v.ty.clone()).collect();
            cx.check_values("else branch result", &ev, &tys)?;
            cx.position(done);
            tv.iter()
                .zip(&ev)
                .map(|(a, b)| {
                    let phi = cx.phi(&a.ty, &[(cx.raw(a)?, tend), (cx.raw(b)?, eend)]);
                    Ok(cx.mk(phi, a.ty.clone()))
                })
                .collect()
        })
    }
}

/// A `fold` between building its header and its latch (while its body runs).
struct Fold {
    nr: LLVMValueRef,
    one: LLVMValueRef,
    tys: Vec<Ty>,
    init_raw: Vec<LLVMValueRef>,
    pre: LLVMBasicBlockRef,
    header: LLVMBasicBlockRef,
    exit: LLVMBasicBlockRef,
    iphi: LLVMValueRef,
    phis: Vec<LLVMValueRef>,
}

impl Cx<'_> {
    /// `fold` up to its body: the loop header with its phis, and the body's arguments.
    fn fold_start(&self, n: Operand, init: &[Value]) -> PyResult<(Fold, Vec<Value>)> {
        self.open()?;
        let n = self.i64_of("fold count", n)?;
        let nr = self.v(&n)?;
        let tys: Vec<Ty> = init.iter().map(|v| v.ty.clone()).collect();
        let init_raw: Vec<LLVMValueRef> =
            init.iter().map(|v| self.v(v)).collect::<PyResult<_>>()?;
        let pre = self.block();
        let header = self.new_block(c"fold");
        let exit = self.new_block(c"fold.exit");
        let i64t = Ty::Int(64);
        // SAFETY: integer constants and a compare of i64 values.
        let (zero, one, nz) = unsafe {
            let zero = c::LLVMConstInt(self.lt(&i64t), 0, 0);
            let one = c::LLVMConstInt(self.lt(&i64t), 1, 0);
            (
                zero,
                one,
                c::LLVMBuildICmp(self.b, IP::LLVMIntSGT, nr, zero, NONAME),
            )
        };
        self.cond_br(nz, header, exit);
        self.position(header);
        let iphi = self.phi(&i64t, &[(zero, pre)]);
        let phis: Vec<LLVMValueRef> = tys
            .iter()
            .zip(&init_raw)
            .map(|(t, &v)| self.phi(t, &[(v, pre)]))
            .collect();
        let mut args = vec![self.mk(iphi, i64t)];
        for (p, t) in phis.iter().zip(&tys) {
            args.push(self.mk(*p, t.clone()));
        }
        *self.depth.borrow_mut() += 1;
        let fold = Fold {
            nr,
            one,
            tys,
            init_raw,
            pre,
            header,
            exit,
            iphi,
            phis,
        };
        Ok((fold, args))
    }

    /// `fold` after its body returned `res`: the latch, and the loop's results.
    fn fold_end(
        &self,
        py: Python<'_>,
        f: Fold,
        res: PyResult<Py<PyAny>>,
        until: bool,
    ) -> PyResult<Vec<Value>> {
        *self.depth.borrow_mut() -= 1;
        let mut new: Vec<Value> = values_of(py, res?)?;
        let stop = if until {
            match new.pop() {
                Some(flag) if flag.ty.is_bool() => Some(self.v(&flag)?),
                Some(flag) => return err(format!("fold stop flag of type {}", flag.ty)),
                None => return err("fold body with until must return the stop flag last"),
            }
        } else {
            None
        };
        self.check_values("fold body result", &new, &f.tys)?;
        if self.is_terminated() {
            return err("fold body must not end its block");
        }
        let new_raw: Vec<LLVMValueRef> =
            new.iter().map(|v| self.raw(v)).collect::<PyResult<_>>()?;
        let latch = self.block();
        // SAFETY: i64 arithmetic and compares in the open latch block.
        let (next, more) = unsafe {
            let next = c::LLVMBuildNSWAdd(self.b, f.iphi, f.one, NONAME);
            let mut more = c::LLVMBuildICmp(self.b, IP::LLVMIntSLT, next, f.nr, NONAME);
            if let Some(s) = stop {
                more = c::LLVMBuildAnd(self.b, more, c::LLVMBuildNot(self.b, s, NONAME), NONAME);
            }
            (next, more)
        };
        self.cond_br(more, f.header, f.exit);
        // SAFETY: completing the phis with the latch's values.
        unsafe {
            let (mut nv, mut lb) = (next, latch);
            c::LLVMAddIncoming(f.iphi, &mut nv, &mut lb, 1);
            for (p, &v) in f.phis.iter().zip(&new_raw) {
                let (mut vv, mut lb) = (v, latch);
                c::LLVMAddIncoming(*p, &mut vv, &mut lb, 1);
            }
        }
        self.position(f.exit);
        let mut out = Vec::new();
        for ((t, &iv), &v) in f.tys.iter().zip(&f.init_raw).zip(&new_raw) {
            out.push(self.mk(self.phi(t, &[(iv, f.pre), (v, latch)]), t.clone()));
        }
        if let Some(s) = stop {
            let bt = Ty::Int(1);
            // SAFETY: an i1 constant.
            let no = unsafe { c::LLVMConstInt(self.lt(&bt), 0, 0) };
            out.push(self.mk(self.phi(&bt, &[(no, f.pre), (s, latch)]), bt));
        }
        Ok(out)
    }
}

/// `with b.loop(n) as i:`
#[pyclass(module = "pytensor_llvm.ir")]
pub struct Loop {
    b: Py<Builder>,
    n: Value,
    /// (phi of i, header block, exit block) once entered
    state: Option<Handle<(LLVMValueRef, LLVMBasicBlockRef, LLVMBasicBlockRef)>>,
}

#[pymethods]
impl Loop {
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<Value> {
        if self.state.is_some() {
            return err("a loop can be entered once");
        }
        let n = &self.n;
        let (i, state) = self.b.get().with(py, |b| {
            b.open()?;
            let pre = b.block();
            let header = b.new_block(c"loop");
            let exit = b.new_block(c"loop.exit");
            let nr = b.v(n)?;
            // SAFETY: i64 constant and compare in the open block.
            let (zero, nz) = unsafe {
                let zero = c::LLVMConstInt(b.lt(&Ty::Int(64)), 0, 0);
                (
                    zero,
                    c::LLVMBuildICmp(b.b, IP::LLVMIntSGT, nr, zero, NONAME),
                )
            };
            b.cond_br(nz, header, exit);
            b.position(header);
            let iphi = b.phi(&Ty::Int(64), &[(zero, pre)]);
            *b.depth.borrow_mut() += 1;
            Ok((b.mk(iphi, Ty::Int(64)), b.h((iphi, header, exit))))
        })?;
        self.state = Some(state);
        Ok(i)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: Option<Py<PyAny>>,
        _v: Option<Py<PyAny>>,
        _tb: Option<Py<PyAny>>,
    ) -> PyResult<bool> {
        let state = self.state.take();
        let n = &self.n;
        self.b.get().with(py, |b| {
            *b.depth.borrow_mut() -= 1;
            let Some(state) = state else {
                return Ok(false);
            };
            if exc_type.is_some() {
                return Ok(false); // propagate; the module is abandoned
            }
            let (iphi, header, exit) = state.get(b.m, "loop")?;
            if !b.is_terminated() {
                let latch = b.block();
                let nr = b.v(n)?;
                // SAFETY: i64 arithmetic and compare in the open latch block; completing
                // the phi with the latch's value.
                unsafe {
                    let one = c::LLVMConstInt(b.lt(&Ty::Int(64)), 1, 0);
                    let next = c::LLVMBuildNSWAdd(b.b, iphi, one, NONAME);
                    let more = c::LLVMBuildICmp(b.b, IP::LLVMIntSLT, next, nr, NONAME);
                    b.cond_br(more, header, exit);
                    let (mut nv, mut lb) = (next, latch);
                    c::LLVMAddIncoming(iphi, &mut nv, &mut lb, 1);
                }
            }
            b.position(exit);
            Ok(false)
        })
    }
}

/// `with b.parallel(ctx, n, grain) as r:`
#[pyclass(module = "pytensor_llvm.ir")]
pub struct Parallel {
    b: Py<Builder>,
    ctx: Value,
    n: Value,
    grain: Value,
    /// where the parent's code continues after the region
    parent_block: Option<Handle<LLVMBasicBlockRef>>,
    start: Option<Value>,
    end: Option<Value>,
    result: Option<Value>,
}

#[pymethods]
impl Parallel {
    fn __enter__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        {
            let mut me = slf.borrow_mut(py);
            if me.start.is_some() || me.result.is_some() {
                return err("a parallel region can be entered once");
            }
            let (parent_block, start, end) = me.b.get().with(py, |b| {
                let ctx_raw = b.v(&me.ctx)?;
                let parent_block = b.h(b.block());
                let m = b.m;
                // SAFETY: a new internal function i32(ptr ctx, ptr captures, i64 start, i64
                // end) in this module, with its entry and body blocks like
                // `BuilderState::new`; the builder is then positioned in it (the parent's
                // position is saved).
                let (body, body_allocas, params) = unsafe {
                    let (i32t, ptr, i64t) =
                        (b.lt(&Ty::Int(32)), b.lt(&Ty::Ptr), b.lt(&Ty::Int(64)));
                    let mut ps = [ptr, ptr, i64t, i64t];
                    let fnty = c::LLVMFunctionType(i32t, ps.as_mut_ptr(), 4, 0);
                    let parent_name =
                        std::ffi::CStr::from_ptr(c::LLVMGetValueName2(b.func.get(), &mut 0))
                            .to_string_lossy()
                            .into_owned();
                    let name = cstring(&format!("{parent_name}.par"));
                    let f = c::LLVMAddFunction(m.module, name.as_ptr(), fnty);
                    c::LLVMSetLinkage(f, llvm_sys::LLVMLinkage::LLVMInternalLinkage);
                    add_fn_attr(m, f, "noinline");
                    let entry = c::LLVMAppendBasicBlockInContext(m.ctx, f, c"entry".as_ptr());
                    let blk = c::LLVMAppendBasicBlockInContext(m.ctx, f, c"body".as_ptr());
                    let tmp = c::LLVMCreateBuilderInContext(m.ctx);
                    c::LLVMPositionBuilderAtEnd(tmp, entry);
                    let br = c::LLVMBuildBr(tmp, blk);
                    c::LLVMPositionBuilderBefore(tmp, br);
                    let params: Vec<LLVMValueRef> = (0..4).map(|k| c::LLVMGetParam(f, k)).collect();
                    c::LLVMPositionBuilderAtEnd(b.b, blk);
                    (f, tmp, params)
                };
                let region = Region {
                    parent_func: b.func.get(),
                    parent_allocas: b.allocas.get(),
                    parent_ret: b.ret.borrow().clone(),
                    body,
                    body_allocas,
                    captures_param: params[1],
                    map: std::collections::HashMap::from([(ctx_raw as usize, params[0])]),
                    captures: vec![],
                };
                b.regions.borrow_mut().push(region);
                if let Some(d) = &m.debug {
                    // SAFETY: the name of a function of this module, copied.
                    let name = unsafe {
                        std::ffi::CStr::from_ptr(c::LLVMGetValueName2(body, &mut 0))
                            .to_string_lossy()
                            .into_owned()
                    };
                    let parent = d.name_of(b.func.get()).unwrap_or_default();
                    d.add_function(body, &format!("parallel body of {parent}"), &name);
                }
                b.func.set(body);
                b.allocas.set(body_allocas);
                *b.ret.borrow_mut() = Ty::Int(32);
                b.update_location();
                *b.depth.borrow_mut() += 1;
                Ok((
                    parent_block,
                    b.mk(params[2], Ty::Int(64)),
                    b.mk(params[3], Ty::Int(64)),
                ))
            })?;
            me.parent_block = Some(parent_block);
            me.start = Some(start);
            me.end = Some(end);
        }
        Ok(slf)
    }

    #[getter]
    fn start(&self) -> PyResult<Value> {
        self.start
            .clone()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("enter the region first"))
    }

    #[getter]
    fn end(&self) -> PyResult<Value> {
        self.end
            .clone()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("enter the region first"))
    }

    /// The runtime's result (i32, 0 on success), after the block.
    #[getter]
    fn result(&self) -> PyResult<Value> {
        self.result
            .clone()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("leave the region first"))
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: Option<Py<PyAny>>,
        _v: Option<Py<PyAny>>,
        _tb: Option<Py<PyAny>>,
    ) -> PyResult<bool> {
        let parent_block = self.parent_block.take().expect("saved at entry");
        let (ctx, n, grain) = (&self.ctx, &self.n, &self.grain);
        let result = self.b.get().with(py, |b| {
            *b.depth.borrow_mut() -= 1;
            // the body ends with success unless it already returned
            if exc_type.is_none() && !b.is_terminated() {
                // SAFETY: i32 0 in the body's open block.
                unsafe { c::LLVMBuildRet(b.b, c::LLVMConstInt(b.lt(&Ty::Int(32)), 0, 0)) };
            }
            let region = b.regions.borrow_mut().pop().expect("an open region");
            // SAFETY: the body's alloca builder isn't used any more.
            unsafe { c::LLVMDisposeBuilder(region.body_allocas) };
            b.func.set(region.parent_func);
            b.allocas.set(region.parent_allocas);
            *b.ret.borrow_mut() = region.parent_ret;
            b.position(parent_block.get(b.m, "block")?);
            b.update_location();
            if exc_type.is_some() {
                return Ok(None);
            }
            // in the parent: the captures (one 8-byte slot per capture), then the runtime
            // call
            let k = region.captures.len().max(1);
            // SAFETY: an array alloca in the parent's entry, stores of the captured parent
            // values into their slots, and the call of the runtime's parallel_for with the
            // body's address, all in the parent's open block.
            let rc = unsafe {
                let i8t = c::LLVMInt8TypeInContext(b.m.ctx);
                let i64t = b.lt(&Ty::Int(64));
                let cnt = c::LLVMConstInt(i64t, k as u64, 0);
                let captures = c::LLVMBuildArrayAlloca(b.allocas.get(), i64t, cnt, NONAME);
                c::LLVMSetAlignment(captures, 64);
                for (slot, (raw, _ty)) in region.captures.iter().enumerate() {
                    let mut off = c::LLVMConstInt(i64t, 8 * slot as u64, 0);
                    let p = c::LLVMBuildInBoundsGEP2(b.b, i8t, captures, &mut off, 1, NONAME);
                    c::LLVMBuildStore(b.b, *raw, p);
                }
                let (f, fnty) = b.declare(
                    "ptl_rt_parallel_for",
                    &[Ty::Ptr, Ty::Int(64), Ty::Int(64), Ty::Ptr, Ty::Ptr],
                    &Ty::Int(32),
                    false,
                );
                let mut args = [b.v(ctx)?, b.v(n)?, b.v(grain)?, region.body, captures];
                c::LLVMBuildCall2(b.b, fnty, f, args.as_mut_ptr(), 5, NONAME)
            };
            Ok(Some(b.mk(rc, Ty::Int(32))))
        })?;
        if result.is_some() {
            self.result = result;
        }
        Ok(false)
    }
}

/// `with b.if_(cond):`
#[pyclass(module = "pytensor_llvm.ir")]
pub struct If {
    b: Py<Builder>,
    cond: Value,
    done: Option<Handle<LLVMBasicBlockRef>>,
    /// the conditional branch into the body
    branch: Option<Handle<LLVMValueRef>>,
}

/// `with b.else_():`
#[pyclass(module = "pytensor_llvm.ir")]
pub struct Else {
    b: Py<Builder>,
    done: Option<Handle<LLVMBasicBlockRef>>,
}

#[pymethods]
impl Else {
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.done.is_none() {
            return err("an else can be entered once");
        }
        self.b.get().with(py, |b| {
            *b.depth.borrow_mut() += 1;
            Ok(())
        })
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: Option<Py<PyAny>>,
        _v: Option<Py<PyAny>>,
        _tb: Option<Py<PyAny>>,
    ) -> PyResult<bool> {
        let done = self.done.take();
        self.b.get().with(py, |b| {
            *b.depth.borrow_mut() -= 1;
            let Some(done) = done else {
                return Ok(false);
            };
            if exc_type.is_some() {
                return Ok(false);
            }
            let done = done.get(b.m, "block")?;
            b.br(done);
            b.position(done);
            Ok(false)
        })
    }
}

#[pymethods]
impl If {
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.done.is_some() {
            return err("an if can be entered once");
        }
        let cond = &self.cond;
        let (branch, done) = self.b.get().with(py, |b| {
            b.open()?;
            let then = b.new_block(c"then");
            let done = b.new_block(c"endif");
            // SAFETY: `cond` is an i1 of this function; the blocks belong to it.
            let branch = unsafe { c::LLVMBuildCondBr(b.b, b.v(cond)?, then, done) };
            b.position(then);
            *b.depth.borrow_mut() += 1;
            Ok((b.h(branch), b.h(done)))
        })?;
        self.branch = Some(branch);
        self.done = Some(done);
        Ok(())
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: Option<Py<PyAny>>,
        _v: Option<Py<PyAny>>,
        _tb: Option<Py<PyAny>>,
    ) -> PyResult<bool> {
        let (done, branch) = (self.done.take(), self.branch.take());
        self.b.get().with(py, |b| {
            *b.depth.borrow_mut() -= 1;
            let Some(done) = done else {
                return Ok(false);
            };
            if exc_type.is_some() {
                return Ok(false);
            }
            let done = done.get(b.m, "block")?;
            b.br(done);
            b.position(done);
            let branch = branch.map(|h| h.get(b.m, "branch")).transpose()?;
            b.last_if.set(branch.map(|br| (br, done)));
            Ok(false)
        })
    }
}

/// `memory(...)` locations (LLVM's `IRMemLocation`, 2 bits each: read | write)
const MEM_ARG: u64 = 0b11;
const MEM_INACCESSIBLE: u64 = 0b11 << 2;
/// `allockind("alloc,uninitialized")` (LLVM's `AllocFnKind`)
const ALLOC_UNINITIALIZED: u64 = 1 | 8;

/// The alignment loads and stores of a vector get by default: their element's. LLVM's
/// default would be the whole vector's, which elements of an array don't have.
fn element_alignment(ty: &Ty) -> Option<u32> {
    match ty {
        Ty::Vector(elem, _) => Some(match &**elem {
            Ty::Int(bits) => bits.div_ceil(8).max(1),
            Ty::F32 => 4,
            _ => 8,
        }),
        _ => None,
    }
}

fn enum_attr(m: &ModuleState, kind: &str, value: u64) -> llvm_sys::prelude::LLVMAttributeRef {
    // SAFETY: enum attribute kinds are looked up by name in the module's context.
    unsafe {
        let k = c::LLVMGetEnumAttributeKindForName(kind.as_ptr() as *const _, kind.len());
        c::LLVMCreateEnumAttribute(m.ctx, k, value)
    }
}

/// The attributes of the scratch functions (once per declaration): they don't unwind,
/// return, and touch only `memory` (and `allockind`, if not 0).
fn scratch_attrs(m: &ModuleState, f: LLVMValueRef, allockind: u64, memory: u64) {
    let mut attrs = vec![
        enum_attr(m, "nounwind", 0),
        enum_attr(m, "willreturn", 0),
        enum_attr(m, "memory", memory),
    ];
    if allockind != 0 {
        attrs.push(enum_attr(m, "allockind", allockind));
    }
    for a in attrs {
        // SAFETY: a function attribute on a declaration of `m`.
        unsafe { c::LLVMAddAttributeAtIndex(f, llvm_sys::LLVMAttributeFunctionIndex, a) };
    }
}
