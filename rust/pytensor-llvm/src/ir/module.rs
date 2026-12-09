//! Modules, functions and values; compiling a module.
//!
//! Thread safety: all LLVM state of a module (its context, the caches, its builders) is
//! in one `ModuleState` behind the module's mutex. The Python objects (`Module`,
//! `Function`, `Value`, `Builder`, ...) are plain data: an `Arc` of the module and
//! `Handle`s, raw LLVM handles that can only be read with the module's state locked.

use super::builder::{Builder, BuilderState};
use super::ty::{PyType, Ty};
use crate::jit::target::{Target, init_llvm};
use llvm_sys::LLVMLinkage;
use llvm_sys::analysis::{LLVMVerifierFailureAction, LLVMVerifyModule};
use llvm_sys::core as c;
use llvm_sys::prelude::{LLVMContextRef, LLVMModuleRef, LLVMTypeRef, LLVMValueRef};
use llvm_sys::target::LLVMSetModuleDataLayout;
use llvm_sys::target_machine as tm;
use llvm_sys::transforms::pass_builder as pb;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

pub fn err<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(PyValueError::new_err(msg.into()))
}

pub fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "?")).unwrap()
}

/// A raw LLVM handle (value, type, block, ...) of the module `module`.
///
/// Handles are what the Python objects hold. The raw handle can only be read with
/// `get`, which takes the module's (locked) state and checks that it is the right one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Handle<T> {
    raw: T,
    module: u64,
}

// SAFETY: a handle is an identifier. Its raw handle reaches LLVM only through `get`,
// which needs its module's state, i.e. the module's lock held: LLVM objects of a module
// are only touched by one thread at a time.
unsafe impl<T> Send for Handle<T> {}
// SAFETY: as for `Send`.
unsafe impl<T> Sync for Handle<T> {}

impl<T: Copy> Handle<T> {
    /// The raw handle; `what` names it in the error for a handle of another module.
    pub fn get(&self, st: &ModuleState, what: &str) -> PyResult<T> {
        if self.module != st.id {
            return err(format!("{what} from a different module"));
        }
        Ok(self.raw)
    }
}

/// A module: its LLVM state behind a lock.
pub struct Shared {
    state: Mutex<ModuleState>,
}

impl Shared {
    /// The module's state, locked. Waiting for the lock detaches from Python, so a
    /// thread holding it while it runs Python code can't deadlock with this one.
    pub fn lock(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, ModuleState>> {
        self.state
            .lock_py_attached(py)
            .map_err(|_| PyRuntimeError::new_err("an earlier panic left the module broken"))
    }
}

/// An LLVM context and module, and everything built in it.
pub struct ModuleState {
    /// `Shared::id`: identifies the module's handles
    pub id: u64,
    /// what its symbols start with (`symbol`), if they don't come from `id`
    prefix: Option<String>,
    pub ctx: LLVMContextRef,
    pub module: LLVMModuleRef,
    pub name: String,
    pub fastmath: bool,
    /// what code is generated for (`Target`)
    pub target: Arc<Target>,
    /// set once compiled: no more building
    pub finished: Cell<bool>,
    /// libmvec declarations that must survive until the vectorizer ran
    pub vector_decls: RefCell<Vec<LLVMValueRef>>,
    types: RefCell<HashMap<Ty, LLVMTypeRef>>,
    /// debug information, if asked for (`debug.rs`)
    pub debug: Option<super::debug::DebugInfo>,
    functions: RefCell<Vec<(String, LLVMValueRef, bool)>>,
    /// the exported globals (`Builder.global_ptr`), by name
    globals: RefCell<Vec<(String, LLVMValueRef)>>,
    /// a readable name for the generated code in perf maps (not part of the IR, so not
    /// of the module's key)
    label: RefCell<Option<String>>,
    /// the builders of the module's functions (`Builder` holds the index)
    pub builders: RefCell<Vec<BuilderState>>,
}

// SAFETY: the state owns its LLVM context and everything in it, and LLVM contexts aren't
// tied to a thread: the state may move to another thread (it is only reached through the
// module's mutex, so one thread uses it at a time).
unsafe impl Send for ModuleState {}

impl ModuleState {
    pub fn llvm_type(&self, t: &Ty) -> LLVMTypeRef {
        if let Some(&r) = self.types.borrow().get(t) {
            return r;
        }
        let r = t.to_llvm(self.ctx);
        self.types.borrow_mut().insert(t.clone(), r);
        r
    }

    pub fn add_exported_global(&self, name: &str, g: LLVMValueRef) {
        self.globals.borrow_mut().push((name.to_string(), g));
    }

    /// The symbol of the exported function or global `name` once compiled
    /// (`Module.symbol`): `pt_<prefix>_<name>` with a prefix, the same in every process,
    /// else `pt<id>_<name>`, unique in the process. Either way unique in its package.
    pub fn symbol(&self, name: &str) -> String {
        match &self.prefix {
            Some(prefix) => format!("pt_{prefix}_{name}"),
            None => format!("pt{}_{name}", self.id),
        }
    }

    pub fn check_open(&self) -> PyResult<()> {
        if self.finished.get() {
            return err(format!("module {} was already compiled", self.name));
        }
        Ok(())
    }

    /// A handle of this module.
    pub fn handle<T>(&self, raw: T) -> Handle<T> {
        Handle {
            raw,
            module: self.id,
        }
    }
}

impl Drop for ModuleState {
    fn drop(&mut self) {
        // the builders, then the DIBuilder, refer to the module
        self.builders.get_mut().clear();
        drop(self.debug.take());
        // SAFETY: we own the module and its context; nothing refers to them anymore
        // (the Python objects hold an `Arc` of `Shared`, which owns this).
        unsafe {
            c::LLVMDisposeModule(self.module);
            c::LLVMContextDispose(self.ctx);
        }
    }
}

/// A value in a module: a constant, a function parameter, or an instruction result.
#[pyclass(module = "pytensor_llvm.ir", frozen, from_py_object)]
#[derive(Clone)]
pub struct Value {
    pub m: Arc<Shared>,
    pub raw: Handle<LLVMValueRef>,
    pub ty: Ty,
    /// the function this value lives in (None: constants and globals)
    pub func: Option<Handle<LLVMValueRef>>,
}

impl Value {
    /// The value if this is an integer constant (booleans: 0 or 1).
    pub fn const_int_value(&self, st: &ModuleState) -> PyResult<Option<i64>> {
        let raw = self.raw.get(st, "value")?;
        // SAFETY: `raw` is a live value of this (locked) module.
        unsafe {
            if self.ty.is_int() && !c::LLVMIsAConstantInt(raw).is_null() {
                if self.ty.is_bool() {
                    return Ok(Some(c::LLVMConstIntGetZExtValue(raw) as i64));
                }
                return Ok(Some(c::LLVMConstIntGetSExtValue(raw)));
            }
        }
        Ok(None)
    }

    /// `f(state, raw value)` with the module locked.
    fn with<R>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&ModuleState, LLVMValueRef) -> R,
    ) -> PyResult<R> {
        let st = self.m.lock(py)?;
        let raw = self.raw.get(&st, "value")?;
        Ok(f(&st, raw))
    }
}

#[pymethods]
impl Value {
    #[getter]
    fn r#type(&self) -> PyType {
        PyType(self.ty.clone())
    }

    /// The value if this is an integer constant.
    #[getter]
    fn const_int(&self, py: Python<'_>) -> PyResult<Option<i64>> {
        self.const_int_value(&*self.m.lock(py)?)
    }

    /// Name the value in the IR text (`%name` instead of `%7`), for reading dumps.
    /// Returns the value. Constants have no names.
    fn named(slf: Py<Self>, py: Python<'_>, name: &str) -> PyResult<Py<Self>> {
        slf.get().with(py, |_, raw| {
            // SAFETY: `raw` is a live value of the locked module; LLVM copies the name.
            unsafe {
                if c::LLVMIsConstant(raw) == 0 {
                    c::LLVMSetValueName2(raw, name.as_ptr() as *const _, name.len());
                }
            }
        })?;
        Ok(slf)
    }

    /// The value if this is a float constant.
    #[getter]
    fn const_float(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        let is_float = self.ty.is_float();
        // SAFETY: `raw` is a live value of the locked module.
        self.with(py, |_, raw| unsafe {
            if is_float && !c::LLVMIsAConstantFP(raw).is_null() {
                let mut lost = 0;
                return Some(c::LLVMConstRealGetDouble(raw, &mut lost));
            }
            None
        })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        // SAFETY: `raw` is a live value of the locked module; the message is freed.
        self.with(py, |_, raw| unsafe {
            let s = c::LLVMPrintValueToString(raw);
            let r = CStr::from_ptr(s).to_string_lossy().trim().to_string();
            c::LLVMDisposeMessage(s);
            format!("<ir.Value {r}>")
        })
    }
}

#[pyclass(module = "pytensor_llvm.ir", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Inline {
    Default,
    Always,
    Never,
}

/// A function of a module.
#[pyclass(module = "pytensor_llvm.ir", frozen)]
pub struct Function {
    pub m: Arc<Shared>,
    pub raw: Handle<LLVMValueRef>,
    pub fnty: Handle<LLVMTypeRef>,
    pub name: String,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub exported: bool,
    has_builder: AtomicBool,
}

#[pymethods]
impl Function {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn params(&self, py: Python<'_>) -> PyResult<Vec<Value>> {
        let st = self.m.lock(py)?;
        let f = self.raw.get(&st, "function")?;
        Ok((0..self.params.len())
            .map(|k| Value {
                m: self.m.clone(),
                // SAFETY: `f` is a function of the locked module with this many
                // parameters.
                raw: st.handle(unsafe { c::LLVMGetParam(f, k as u32) }),
                ty: self.params[k].clone(),
                func: Some(self.raw),
            })
            .collect())
    }

    #[getter]
    fn ret(&self) -> PyType {
        PyType(self.ret.clone())
    }

    /// A builder for the body. A function has one.
    fn builder(&self, py: Python<'_>) -> PyResult<Builder> {
        let st = self.m.lock(py)?;
        st.check_open()?;
        let f = self.raw.get(&st, "function")?;
        if self.has_builder.swap(true, Ordering::Relaxed) {
            return err(format!("function {} already has a builder", self.name));
        }
        let state = BuilderState::new(&st, f, self.ret.clone());
        let mut builders = st.builders.borrow_mut();
        builders.push(state);
        Ok(Builder::new(self.m.clone(), builders.len() - 1))
    }
}

impl Function {
    pub fn signature_matches(&self, args: &[Value]) -> PyResult<()> {
        if args.len() != self.params.len() {
            return err(format!(
                "{} takes {} arguments, got {}",
                self.name,
                self.params.len(),
                args.len()
            ));
        }
        for (k, (a, t)) in args.iter().zip(&self.params).enumerate() {
            if &a.ty != t {
                return err(format!(
                    "argument {k} of {}: expected {t}, got {}",
                    self.name, a.ty
                ));
            }
        }
        Ok(())
    }
}

/// An LLVM module under construction.
#[pyclass(module = "pytensor_llvm.ir", frozen)]
pub struct Module {
    pub m: Arc<Shared>,
}

#[pymethods]
impl Module {
    /// `debug_info`: give every instruction a debug location, the Python code that
    /// emitted it (see `debug.rs`); functions are named by their `debug_name`.
    /// `target`: what code is generated for (`Target`), default the host.
    /// `symbol_prefix`: what its symbols are named from (`symbol`), letters, digits and
    /// underscores; default a process-wide id. A module stored in the disk cache needs
    /// symbols that are the same in every process, so it is named from its key.
    #[new]
    #[pyo3(signature = (name, fastmath = true, debug_info = false, target = None, symbol_prefix = None))]
    fn new(
        name: &str,
        fastmath: bool,
        debug_info: bool,
        target: Option<PyRef<'_, super::PyTarget>>,
        symbol_prefix: Option<String>,
    ) -> PyResult<Self> {
        static IDS: AtomicU64 = AtomicU64::new(0);
        init_llvm();
        if let Some(prefix) = &symbol_prefix
            && (prefix.is_empty()
                || !prefix
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_'))
        {
            return err(format!("invalid symbol prefix {prefix:?}"));
        }
        let target = match target {
            Some(t) => t.0.clone(),
            None => Target::host().clone(),
        };
        // The IR assumes 8-byte pointers so far (link table entries, `PtArray` fields).
        if target.pointer_bits != 64 {
            return err(format!(
                "{}: only targets with 64-bit pointers are supported",
                target.triple
            ));
        }
        // SAFETY: creating a fresh context and a module in it.
        let (ctx, module) = unsafe {
            let ctx = c::LLVMContextCreate();
            let n = cstring(name);
            (ctx, c::LLVMModuleCreateWithNameInContext(n.as_ptr(), ctx))
        };
        let id = IDS.fetch_add(1, Ordering::Relaxed);
        let state = ModuleState {
            id,
            prefix: symbol_prefix,
            ctx,
            module,
            name: name.to_string(),
            fastmath,
            target,
            finished: Cell::new(false),
            vector_decls: RefCell::new(vec![]),
            types: RefCell::new(HashMap::new()),
            debug: debug_info.then(|| super::debug::DebugInfo::new(ctx, module, name)),
            functions: RefCell::new(vec![]),
            globals: RefCell::new(vec![]),
            label: RefCell::new(None),
            builders: RefCell::new(vec![]),
        };
        Ok(Module {
            m: Arc::new(Shared {
                state: Mutex::new(state),
            }),
        })
    }

    /// What the module's code is generated for.
    #[getter]
    fn target(&self, py: Python<'_>) -> PyResult<super::PyTarget> {
        Ok(super::PyTarget(self.m.lock(py)?.target.clone()))
    }

    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.m.lock(py)?.name.clone())
    }

    /// The symbol the exported function or global `name` has once the module is
    /// compiled, for code of other modules of its package to call or read by name
    /// (`external`).
    fn symbol(&self, py: Python<'_>, name: &str) -> PyResult<String> {
        Ok(self.m.lock(py)?.symbol(name))
    }

    /// A function defined outside the module, under the symbol `name`, with `params`
    /// and `ret`: one of another module of the package (`symbol`) or of the runtime
    /// (e.g. `ptl_kernel_dot_float64`). Calls of it are resolved when the package is
    /// linked. Declared once; it has no body.
    fn external(
        &self,
        py: Python<'_>,
        name: &str,
        params: Vec<PyType>,
        ret: PyType,
    ) -> PyResult<Function> {
        let st = self.m.lock(py)?;
        st.check_open()?;
        let params: Vec<Ty> = params.into_iter().map(|t| t.0).collect();
        let ret = ret.0;
        let n = cstring(name);
        // SAFETY: looking up / declaring a function of this module, with types of its
        // context.
        let (raw, fnty) = unsafe {
            let mut ps: Vec<LLVMTypeRef> = params.iter().map(|t| st.llvm_type(t)).collect();
            let fnty = c::LLVMFunctionType(st.llvm_type(&ret), ps.as_mut_ptr(), ps.len() as u32, 0);
            let existing = c::LLVMGetNamedFunction(st.module, n.as_ptr());
            if existing.is_null() {
                (c::LLVMAddFunction(st.module, n.as_ptr(), fnty), fnty)
            } else if c::LLVMGlobalGetValueType(existing) != fnty
                || c::LLVMCountBasicBlocks(existing) != 0
            {
                return err(format!("{name} is declared otherwise in this module"));
            } else {
                (existing, fnty)
            }
        };
        Ok(Function {
            m: self.m.clone(),
            raw: st.handle(raw),
            fnty: st.handle(fnty),
            name: name.to_string(),
            params,
            ret,
            exported: false,
            has_builder: AtomicBool::new(true),
        })
    }

    /// Readable name of the code in perf maps (default: the module name).
    #[getter]
    fn get_label(&self, py: Python<'_>) -> PyResult<String> {
        Ok(label_of(&*self.m.lock(py)?))
    }

    #[setter]
    fn set_label(&self, py: Python<'_>, label: String) -> PyResult<()> {
        *self.m.lock(py)?.label.borrow_mut() = Some(label);
        Ok(())
    }

    /// Add a function. `exported` functions keep a symbol after compilation (their
    /// address can be looked up); the others are internal. `debug_name`: what the
    /// function is called in debug information (default: `name`).
    #[pyo3(signature = (name, params, ret, exported = false, inline = Inline::Default, debug_name = None))]
    fn function(
        &self,
        py: Python<'_>,
        name: &str,
        params: Vec<PyType>,
        ret: PyType,
        exported: bool,
        inline: Inline,
        debug_name: Option<&str>,
    ) -> PyResult<Function> {
        let st = self.m.lock(py)?;
        st.check_open()?;
        if st.functions.borrow().iter().any(|(n, _, _)| n == name) {
            return err(format!("function {name} already exists"));
        }
        if name.is_empty()
            || !name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        {
            return err(format!("bad function name {name:?}"));
        }
        let params: Vec<Ty> = params.into_iter().map(|t| t.0).collect();
        if let Some(p) = params.iter().find(|t| !t.is_first_class()) {
            return err(format!("parameter of type {p}"));
        }
        let ret = ret.0;
        // SAFETY: the types belong to this module's context; the function is added to
        // this module.
        let (raw, fnty) = unsafe {
            let mut ps: Vec<LLVMTypeRef> = params.iter().map(|t| st.llvm_type(t)).collect();
            let fnty = c::LLVMFunctionType(st.llvm_type(&ret), ps.as_mut_ptr(), ps.len() as u32, 0);
            let n = cstring(name);
            let f = c::LLVMAddFunction(st.module, n.as_ptr(), fnty);
            c::LLVMSetLinkage(
                f,
                if exported {
                    LLVMLinkage::LLVMExternalLinkage
                } else {
                    LLVMLinkage::LLVMInternalLinkage
                },
            );
            match inline {
                Inline::Always => add_fn_attr(&st, f, "alwaysinline"),
                Inline::Never => add_fn_attr(&st, f, "noinline"),
                Inline::Default => {}
            }
            (f, fnty)
        };
        if let Some(d) = &st.debug {
            d.add_function(raw, debug_name.unwrap_or(name), name);
        }
        st.functions
            .borrow_mut()
            .push((name.to_string(), raw, exported));
        Ok(Function {
            m: self.m.clone(),
            raw: st.handle(raw),
            fnty: st.handle(fnty),
            name: name.to_string(),
            params,
            ret,
            exported,
            has_builder: AtomicBool::new(false),
        })
    }

    /// The module as LLVM IR text.
    fn ir(&self, py: Python<'_>) -> PyResult<String> {
        Ok(print_module(self.m.lock(py)?.module))
    }

    /// Check the module; raises with LLVM's message if it is invalid.
    fn verify(&self, py: Python<'_>) -> PyResult<()> {
        verify(&*self.m.lock(py)?)
    }

    /// Verify, optimize, generate machine code and link it into the JIT, as a package of
    /// its own. Afterwards the module can't change. Its target must run in this process (`Target.runs_here`).
    #[pyo3(signature = (opt_level = 3))]
    fn compile(&self, py: Python<'_>, opt_level: u32) -> PyResult<CompiledModule> {
        let mut r = compile_modules(py, &[Unit::Module(self)], opt_level, false)?;
        Ok(r.remove(0))
    }
}

fn label_of(st: &ModuleState) -> String {
    st.label.borrow().clone().unwrap_or_else(|| st.name.clone())
}

impl Module {
    /// Finish the module for compilation: verify, give exported functions and globals
    /// their symbols (`ModuleState::symbol`). `for_jit`: it is to run in this process,
    /// so its target must run here (an exported module's needn't).
    fn prepare(&self, py: Python<'_>, for_jit: bool) -> PyResult<Prepared> {
        let st = self.m.lock(py)?;
        st.check_open()?;
        for (name, f, _) in st.functions.borrow().iter() {
            // SAFETY: `f` is a function of this module.
            if unsafe { c::LLVMCountBasicBlocks(*f) } == 0 {
                return err(format!("function {name} has no body"));
            }
        }
        finish_vector_decls(&st);
        if crate::jit::perf::enabled() {
            for (_, f, _) in st.functions.borrow().iter() {
                add_fn_string_attr(&st, *f, "frame-pointer", "all");
            }
        }
        verify(&st)?;
        st.finished.set(true);
        let text = print_module(st.module);
        let exported: Vec<(String, LLVMValueRef)> = st
            .functions
            .borrow()
            .iter()
            .filter(|(_, _, e)| *e)
            .map(|(n, f, _)| (n.clone(), *f))
            .collect();
        if exported.is_empty() {
            return err(format!("module {} exports no function", st.name));
        }
        let mut symbols = Vec::new();
        for (name, f) in exported.iter().chain(st.globals.borrow().iter()) {
            let sym = st.symbol(name);
            let s = cstring(&sym);
            // SAFETY: renaming a function or global of this (now immutable) module.
            unsafe { c::LLVMSetValueName2(*f, s.as_ptr(), sym.len()) };
            symbols.push((name.clone(), sym));
        }
        if for_jit && !st.target.runs_here {
            return err(format!(
                "module {} is generated for {} ({}), which can't run in this process",
                st.name, st.target.triple, st.target.cpu
            ));
        }
        Ok(Prepared {
            symbols,
            name: label_of(&st),
            ir: IrText::Text(text),
            target: st.target.clone(),
        })
    }
}

struct Prepared {
    symbols: Vec<(String, String)>,
    name: String,
    /// the IR before optimization
    ir: IrText,
    target: Arc<Target>,
}

/// The IR of a compiled module, before optimization: the text of a module compiled
/// here, or read when first asked for, for an object file (`ObjectFile`).
enum IrText {
    Text(String),
    Lazy {
        read: Py<PyAny>,
        text: std::sync::OnceLock<String>,
    },
}

impl IrText {
    fn get(&self, py: Python<'_>) -> PyResult<&str> {
        match self {
            IrText::Text(text) => Ok(text),
            IrText::Lazy { read, text } => {
                if let Some(t) = text.get() {
                    return Ok(t);
                }
                let read: String = read.call0(py)?.extract(py)?;
                Ok(text.get_or_init(|| read))
            }
        }
    }
}

/// A module compiled before, as an object file: for example one the disk cache
/// (`pytensor/link/llvm/cache.py`) stored in an earlier process. `compile_many` links
/// it with the modules it compiles, without LLVM.
///
/// `symbols`: (name, symbol) of its exported functions and globals, as the module had
/// them (`CompiledModule.symbols`), a function first. `label`: what it is called in
/// perf maps. `ir`: a function returning its IR before optimization, called when
/// something asks for it (`CompiledModule.ir`). `target`: what it was compiled for,
/// default the host.
#[pyclass(module = "pytensor_llvm.ir", frozen)]
pub struct ObjectFile {
    data: Vec<u8>,
    symbols: Vec<(String, String)>,
    label: String,
    ir: Py<PyAny>,
    target: Arc<Target>,
}

#[pymethods]
impl ObjectFile {
    #[new]
    #[pyo3(signature = (data, symbols, label, ir, target = None))]
    fn new(
        data: &[u8],
        symbols: Vec<(String, String)>,
        label: String,
        ir: Py<PyAny>,
        target: Option<PyRef<'_, super::PyTarget>>,
    ) -> PyResult<Self> {
        let target = match target {
            Some(t) => t.0.clone(),
            None => Target::host().clone(),
        };
        if symbols.is_empty() {
            return err(format!("object file {label} has no symbols"));
        }
        if !target.runs_here {
            return err(format!(
                "object file {label} is compiled for {} ({}), which can't run in this process",
                target.triple, target.cpu
            ));
        }
        Ok(ObjectFile {
            data: data.to_vec(),
            symbols,
            label,
            ir,
            target,
        })
    }
}

impl ObjectFile {
    fn prepare(&self, py: Python<'_>) -> Prepared {
        Prepared {
            symbols: self.symbols.clone(),
            name: self.label.clone(),
            ir: IrText::Lazy {
                read: self.ir.clone_ref(py),
                text: std::sync::OnceLock::new(),
            },
            target: self.target.clone(),
        }
    }
}

/// What `compile_modules` links: a module to compile, or an object file compiled before.
pub enum Unit<'a> {
    Module(&'a Module),
    Object(&'a ObjectFile),
}

/// The exported function that sets a module up once it is linked, if it has one:
/// `int32 setup(char *error, int64 error_len)`, 0 if it succeeded, else 1 with a
/// message in `error`. Generated code loads the configs of the Rust kernels it calls
/// there.
pub const SETUP: &str = "setup";
/// The exported function that undoes `SETUP` before the module's code goes, if it has
/// one: `void release()`. It must also undo a `SETUP` that failed part way.
pub const RELEASE: &str = "release";

/// Compile several modules and link them with object files compiled before: the
/// modules prepared one by one, optimized and code-generated in parallel (without the
/// GIL), everything linked together as one package (`jit::Jit::link`) and set up
/// (`SETUP`). `keep_objects`: the compiled modules keep the object files generated for
/// them (`CompiledModule.take_object`).
pub fn compile_modules(
    py: Python<'_>,
    units: &[Unit<'_>],
    opt_level: u32,
    keep_objects: bool,
) -> PyResult<Vec<CompiledModule>> {
    use rayon::prelude::*;
    use std::borrow::Cow;
    let t0 = std::time::Instant::now();
    let prepared: Vec<Prepared> = units
        .iter()
        .map(|u| match u {
            Unit::Module(m) => m.prepare(py, true),
            Unit::Object(o) => Ok(o.prepare(py)),
        })
        .collect::<PyResult<_>>()?;
    // the workers lock the modules they compile (plainly: they don't run Python code)
    let jobs: Vec<&Shared> = units
        .iter()
        .filter_map(|u| match u {
            Unit::Module(m) => Some(&*m.m),
            Unit::Object(_) => None,
        })
        .collect();
    let results: Vec<Result<(Vec<u8>, f64), String>> = py.detach(move || {
        jobs.into_par_iter()
            .map(|m| {
                let t = std::time::Instant::now();
                let r = match m.state.lock() {
                    Ok(st) => codegen(st.module, &st.target, opt_level),
                    Err(_) => Err("an earlier panic left the module broken".to_string()),
                };
                r.map(|obj| (obj, t.elapsed().as_secs_f64()))
            })
            .collect()
    });
    let mut compiled = results.into_iter();
    let mut objects: Vec<(Cow<'_, [u8]>, f64)> = Vec::with_capacity(prepared.len());
    for u in units {
        objects.push(match u {
            Unit::Module(_) => {
                let (obj, s) = compiled.next().unwrap().map_err(PyRuntimeError::new_err)?;
                (Cow::Owned(obj), s)
            }
            Unit::Object(o) => (Cow::Borrowed(&o.data[..]), 0.0),
        });
    }
    let symbols: Vec<&str> = prepared
        .iter()
        .flat_map(|p| p.symbols.iter().map(|(_, sym)| sym.as_str()))
        .collect();
    let (mut package, mut addresses) = {
        let linked: Vec<crate::jit::Object<'_>> = prepared
            .iter()
            .zip(&objects)
            .map(|(p, (obj, _))| crate::jit::Object {
                bytes: obj,
                symbol: &p.symbols[0].1,
                label: &p.name,
            })
            .collect();
        let mut j = crate::jit::jit().lock().unwrap_or_else(|e| e.into_inner());
        j.link(&linked, &symbols).map_err(PyRuntimeError::new_err)?
    };
    let addresses: Vec<HashMap<String, usize>> = prepared
        .iter()
        .map(|p| {
            p.symbols
                .iter()
                .map(|(name, sym)| (name.clone(), addresses.remove(sym).unwrap()))
                .collect()
        })
        .collect();
    // Set the modules up (`SETUP`), and have the package undo it before its code goes
    // (`RELEASE`). A module whose setup fails is undone with the others when the
    // package is dropped.
    for (p, a) in prepared.iter().zip(&addresses) {
        if let Some(&release) = a.get(RELEASE) {
            // SAFETY: the module's exported `RELEASE`, a `void()` function.
            unsafe { package.add_release(std::mem::transmute::<usize, extern "C" fn()>(release)) };
        }
        if let Some(&setup) = a.get(SETUP) {
            let mut error = [0u8; 512];
            // SAFETY: the module's exported `SETUP`, an `i32(char*, i64)` function,
            // given a buffer of that many bytes.
            let rc = unsafe {
                let setup: extern "C" fn(*mut u8, i64) -> i32 = std::mem::transmute(setup);
                setup(error.as_mut_ptr(), error.len() as i64)
            };
            if rc != 0 {
                let end = error.iter().position(|&c| c == 0).unwrap_or(error.len());
                return Err(PyRuntimeError::new_err(format!(
                    "setting up module {} failed: {}",
                    p.name,
                    String::from_utf8_lossy(&error[..end])
                )));
            }
        }
    }
    let package = Arc::new(package);
    let total_s = t0.elapsed().as_secs_f64();
    let mut out = Vec::with_capacity(prepared.len());
    for ((p, (obj, compile_s)), addresses) in prepared.into_iter().zip(objects).zip(addresses) {
        let object = match obj {
            Cow::Owned(obj) if keep_objects => Some(obj),
            _ => None,
        };
        out.push(CompiledModule {
            addresses,
            symbols: p.symbols,
            compile_s,
            total_s,
            ir: p.ir,
            target: p.target,
            opt_level,
            object: Mutex::new(object),
            _package: package.clone(),
        });
    }
    Ok(out)
}

/// Compile several modules in parallel, and link them as one package with object files
/// compiled before (`ObjectFile`); see `Module.compile`. Returns a compiled module per
/// item of `units`, in order. `keep_objects`: keep the object file generated for each
/// module, for `CompiledModule.take_object`.
#[pyfunction]
#[pyo3(signature = (units, opt_level = 3, keep_objects = false))]
pub fn compile_many(
    py: Python<'_>,
    units: Vec<Bound<'_, PyAny>>,
    opt_level: u32,
    keep_objects: bool,
) -> PyResult<Vec<CompiledModule>> {
    enum Held<'py> {
        Module(PyRef<'py, Module>),
        Object(PyRef<'py, ObjectFile>),
    }
    let held: Vec<Held<'_>> = units
        .iter()
        .map(|u| {
            if let Ok(m) = u.cast::<Module>() {
                Ok(Held::Module(m.borrow()))
            } else if let Ok(o) = u.cast::<ObjectFile>() {
                Ok(Held::Object(o.borrow()))
            } else {
                err("compile_many takes modules and object files")
            }
        })
        .collect::<PyResult<_>>()?;
    let refs: Vec<Unit<'_>> = held
        .iter()
        .map(|h| match h {
            Held::Module(m) => Unit::Module(m),
            Held::Object(o) => Unit::Object(o),
        })
        .collect();
    compile_modules(py, &refs, opt_level, keep_objects)
}

/// Link `modules`, all generated for one target, into one object file for it: an
/// exported package, which a program linked with the runtime crate calls without
/// Python or the JIT. The modules are linked into one LLVM module, so code is inlined
/// across them; everything but `exports` becomes internal, then the module is optimized
/// at `opt_level` and compiled once. `exports`: (symbol, name) of what stays visible, by
/// the symbol it has in its module (`Module.symbol`), under `name`, e.g. a package's
/// entry function. Afterwards the modules can't change.
#[pyfunction]
#[pyo3(signature = (modules, exports, opt_level = 3))]
pub fn export_object<'py>(
    py: Python<'py>,
    modules: Vec<PyRef<'py, Module>>,
    exports: Vec<(String, String)>,
    opt_level: u32,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    use llvm_sys::bit_reader::LLVMParseBitcodeInContext2;
    use llvm_sys::bit_writer::LLVMWriteBitcodeToMemoryBuffer;
    use llvm_sys::linker::LLVMLinkModules2;

    let Some(first) = modules.first() else {
        return err("export_object needs a module");
    };
    let (target, first_name) = {
        let st = first.m.lock(py)?;
        (st.target.clone(), st.name.clone())
    };
    for m in &modules {
        m.prepare(py, false)?;
        let st = m.m.lock(py)?;
        if *st.target != *target {
            return err(format!(
                "module {} is generated for another target than {first_name}",
                st.name
            ));
        }
    }
    let renames: HashMap<&str, &str> = exports
        .iter()
        .map(|(sym, name)| (sym.as_str(), name.as_str()))
        .collect();
    /// The linked module and its context, disposed when it goes.
    struct Linked(LLVMContextRef, LLVMModuleRef);
    impl Drop for Linked {
        fn drop(&mut self) {
            // SAFETY: the module and context `export_object` made, used by nothing else.
            unsafe {
                if !self.1.is_null() {
                    c::LLVMDisposeModule(self.1);
                }
                c::LLVMContextDispose(self.0);
            }
        }
    }
    // SAFETY: a new context, owned by `linked`.
    let mut linked = Linked(unsafe { c::LLVMContextCreate() }, std::ptr::null_mut());
    for m in &modules {
        let st = m.m.lock(py)?;
        // SAFETY: the module is finished; its bitcode is read into our context, and the
        // buffer is freed. Linking consumes the module read.
        unsafe {
            let buf = LLVMWriteBitcodeToMemoryBuffer(st.module);
            let mut read = std::ptr::null_mut();
            let bad = LLVMParseBitcodeInContext2(linked.0, buf, &mut read);
            c::LLVMDisposeMemoryBuffer(buf);
            if bad != 0 {
                return err(format!(
                    "module {}: its bitcode can't be read back",
                    st.name
                ));
            }
            if linked.1.is_null() {
                linked.1 = read;
            } else if LLVMLinkModules2(linked.1, read) != 0 {
                return err(format!(
                    "module {} can't be linked with the others",
                    st.name
                ));
            }
        }
    }
    let mut missing: Vec<&str> = renames.keys().copied().collect();
    // SAFETY: the functions and globals of our module, renamed or made internal.
    unsafe {
        let mut values = vec![];
        let mut f = c::LLVMGetFirstFunction(linked.1);
        while !f.is_null() {
            values.push(f);
            f = c::LLVMGetNextFunction(f);
        }
        let mut g = c::LLVMGetFirstGlobal(linked.1);
        while !g.is_null() {
            values.push(g);
            g = c::LLVMGetNextGlobal(g);
        }
        for v in values {
            if c::LLVMIsDeclaration(v) != 0 {
                continue;
            }
            let mut len = 0;
            let name = c::LLVMGetValueName2(v, &mut len);
            let name = std::str::from_utf8(std::slice::from_raw_parts(name as *const u8, len))
                .unwrap_or("");
            if let Some(&new) = renames.get(name) {
                missing.retain(|&m| m != name);
                let n = cstring(new);
                c::LLVMSetValueName2(v, n.as_ptr(), new.len());
                c::LLVMSetLinkage(v, LLVMLinkage::LLVMExternalLinkage);
            } else if c::LLVMGetLinkage(v) != LLVMLinkage::LLVMPrivateLinkage {
                c::LLVMSetLinkage(v, LLVMLinkage::LLVMInternalLinkage);
            }
        }
    }
    if !missing.is_empty() {
        return err(format!("no definition of {} to export", missing.join(", ")));
    }
    let object = codegen(linked.1, &target, opt_level).map_err(PyRuntimeError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &object))
}

/// A compiled module: addresses of its exported functions.
///
/// It shares the code of its package in the JIT with the modules compiled with it: when
/// the last of them goes, the code is removed (`jit::Package`). Whatever may call into
/// the code must keep one of them, e.g. a program's function does through its
/// keepalive.
#[pyclass(module = "pytensor_llvm.ir", frozen)]
pub struct CompiledModule {
    addresses: HashMap<String, usize>,
    symbols: Vec<(String, String)>,
    compile_s: f64,
    total_s: f64,
    ir: IrText,
    target: Arc<Target>,
    opt_level: u32,
    /// the object file generated for it, if kept (`take_object`)
    object: Mutex<Option<Vec<u8>>>,
    _package: Arc<crate::jit::Package>,
}

#[pymethods]
impl CompiledModule {
    fn address(&self, name: &str) -> PyResult<usize> {
        self.addresses
            .get(name)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("no exported function {name}")))
    }

    /// The module's LLVM IR as it was compiled, before optimization.
    #[getter]
    fn ir(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.ir.get(py)?.to_string())
    }

    /// (name, symbol) of its exported functions and globals, a function first: what an
    /// `ObjectFile` of it needs.
    #[getter]
    fn symbols(&self) -> Vec<(String, String)> {
        self.symbols.clone()
    }

    /// The object file generated for it, once: None if it wasn't kept
    /// (`compile_many(..., keep_objects=True)`), was taken already, or the module came
    /// from an object file.
    fn take_object<'py>(&self, py: Python<'py>) -> Option<Bound<'py, pyo3::types::PyBytes>> {
        let object = self
            .object
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;
        Some(pyo3::types::PyBytes::new(py, &object))
    }

    /// The IR after the optimization pipeline the module was compiled with (or
    /// `opt_level`), computed on demand from `ir`. Exported functions keep their plain
    /// names here (compiled, they get a unique symbol).
    ///
    /// `remarks`: start with LLVM's optimization remarks (of every pass: what the loop
    /// vectorizer did or why it didn't, what was inlined, unrolled...), as comments.
    /// Each names the instruction of `ir` it is about (e.g. the branch into a loop).
    #[pyo3(signature = (opt_level = None, remarks = false))]
    fn optimized_ir(
        &self,
        py: Python<'_>,
        opt_level: Option<u32>,
        remarks: bool,
    ) -> PyResult<String> {
        let level = opt_level.unwrap_or(self.opt_level);
        let ir = self.ir.get(py)?;
        py.detach(|| optimized_text(ir, &self.target, level, remarks))
            .map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn compile_s(&self) -> f64 {
        self.compile_s
    }

    #[getter]
    fn total_s(&self) -> f64 {
        self.total_s
    }
}

// ------------------------------------------------------------------ helpers

pub fn add_fn_attr(m: &ModuleState, f: LLVMValueRef, name: &str) {
    // SAFETY: `f` is a function of `m`; enum attribute kinds are looked up by name.
    unsafe {
        let kind = c::LLVMGetEnumAttributeKindForName(name.as_ptr() as *const _, name.len());
        let a = c::LLVMCreateEnumAttribute(m.ctx, kind, 0);
        c::LLVMAddAttributeAtIndex(f, llvm_sys::LLVMAttributeFunctionIndex, a);
    }
}

pub fn add_fn_string_attr(m: &ModuleState, f: LLVMValueRef, k: &str, v: &str) {
    // SAFETY: as above; the attribute copies the strings.
    unsafe {
        let a = c::LLVMCreateStringAttribute(
            m.ctx,
            k.as_ptr() as *const _,
            k.len() as u32,
            v.as_ptr() as *const _,
            v.len() as u32,
        );
        c::LLVMAddAttributeAtIndex(f, llvm_sys::LLVMAttributeFunctionIndex, a);
    }
}

fn print_module(m: LLVMModuleRef) -> String {
    // SAFETY: printing a live module; the message is freed.
    unsafe {
        let s = c::LLVMPrintModuleToString(m);
        let r = CStr::from_ptr(s).to_string_lossy().into_owned();
        c::LLVMDisposeMessage(s);
        r
    }
}

fn verify(m: &ModuleState) -> PyResult<()> {
    if let Some(d) = &m.debug {
        d.finalize(m);
    }
    // SAFETY: verifying a live module; the message is freed.
    unsafe {
        let mut msg = std::ptr::null_mut();
        let bad = LLVMVerifyModule(
            m.module,
            LLVMVerifierFailureAction::LLVMReturnStatusAction,
            &mut msg,
        );
        let text = if msg.is_null() {
            String::new()
        } else {
            CStr::from_ptr(msg).to_string_lossy().into_owned()
        };
        if !msg.is_null() {
            c::LLVMDisposeMessage(msg);
        }
        if bad != 0 {
            return err(format!("invalid IR in module {}: {text}", m.name));
        }
    }
    Ok(())
}

/// Keep libmvec declarations alive until the loop vectorizer has seen them.
fn finish_vector_decls(m: &ModuleState) {
    let decls = m.vector_decls.borrow();
    if decls.is_empty() {
        return;
    }
    // SAFETY: building a global in this module from its own function declarations.
    unsafe {
        let p = m.llvm_type(&Ty::Ptr);
        let mut vals = decls.clone();
        let arr = c::LLVMConstArray2(p, vals.as_mut_ptr(), vals.len() as u64);
        let name = cstring("llvm.compiler.used");
        let g = c::LLVMAddGlobal(m.module, c::LLVMTypeOf(arr), name.as_ptr());
        c::LLVMSetLinkage(g, LLVMLinkage::LLVMAppendingLinkage);
        let sec = cstring("llvm.metadata");
        c::LLVMSetSection(g, sec.as_ptr());
        c::LLVMSetInitializer(g, arr);
    }
}

/// Compilations hold this shared. Collecting optimization remarks holds it alone: that
/// switches on LLVM's process-wide `-pass-remarks*` options, and a compilation running
/// meanwhile would print its remarks to stderr.
static REMARKS: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Set LLVM's `-pass-remarks`, `-pass-remarks-missed` and `-pass-remarks-analysis` to
/// `pattern` (passes whose remarks are produced).
fn set_remark_passes(pattern: &str) {
    let args: Vec<CString> = [
        "pytensor-llvm",
        "-pass-remarks",
        "-pass-remarks-missed",
        "-pass-remarks-analysis",
    ]
    .iter()
    .enumerate()
    .map(|(k, a)| {
        cstring(&if k == 0 {
            a.to_string()
        } else {
            format!("{a}={pattern}")
        })
    })
    .collect();
    let ptrs: Vec<*const std::ffi::c_char> = args.iter().map(|a| a.as_ptr()).collect();
    // SAFETY: NUL-terminated arguments that outlive the call.
    unsafe {
        llvm_sys::support::LLVMParseCommandLineOptions(
            ptrs.len() as i32,
            ptrs.as_ptr(),
            c"".as_ptr(),
        )
    };
}

/// Diagnostic handler of the context remarks are collected in: `out` is a `Vec<String>`.
extern "C" fn collect_diagnostic(
    d: llvm_sys::prelude::LLVMDiagnosticInfoRef,
    out: *mut std::ffi::c_void,
) {
    // SAFETY: `out` is the vector `optimized_text` set up for this context; the
    // description is freed.
    unsafe {
        let s = c::LLVMGetDiagInfoDescription(d);
        (*(out as *mut Vec<String>)).push(CStr::from_ptr(s).to_string_lossy().trim().to_string());
        c::LLVMDisposeMessage(s);
    }
}

/// "@function %block: instruction" for every instruction of `m`, in the order the
/// `debugify` pass numbers them (its line numbers, from 1).
///
/// # Safety
/// `m` is a live module used only by this thread.
unsafe fn instruction_lines(m: LLVMModuleRef) -> Vec<String> {
    let name = |v: LLVMValueRef| {
        let mut n = 0;
        // SAFETY: names of values of `m`, copied.
        String::from_utf8_lossy(unsafe {
            std::slice::from_raw_parts(c::LLVMGetValueName2(v, &mut n) as *const u8, n)
        })
        .into_owned()
    };
    let mut lines = Vec::new();
    // SAFETY: walking the functions, blocks and instructions of `m`; printed values are
    // freed.
    unsafe {
        let mut f = c::LLVMGetFirstFunction(m);
        while !f.is_null() {
            let mut bb = c::LLVMGetFirstBasicBlock(f);
            while !bb.is_null() {
                let block = name(c::LLVMBasicBlockAsValue(bb));
                let mut i = c::LLVMGetFirstInstruction(bb);
                while !i.is_null() {
                    let s = c::LLVMPrintValueToString(i);
                    let text = CStr::from_ptr(s).to_string_lossy().trim().to_string();
                    c::LLVMDisposeMessage(s);
                    let text: String = text
                        .split(", !dbg")
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(80)
                        .collect();
                    let loc = llvm_sys::debuginfo::LLVMInstructionGetDebugLoc(i);
                    let at = if loc.is_null() {
                        String::new()
                    } else {
                        let ctx = c::LLVMGetModuleContext(m);
                        format!("\n;     at {}", super::debug::describe(ctx, loc))
                    };
                    lines.push(format!("@{} %{block}: {text}{at}", name(f)));
                    i = c::LLVMGetNextInstruction(i);
                }
                bb = c::LLVMGetNextBasicBlock(bb);
            }
            f = c::LLVMGetNextFunction(f);
        }
    }
    lines
}

/// A remark ("ir:<line>:<col>: <message>", the line from `debugify`) with the
/// instruction it is about.
fn located(remark: &str, lines: &[String]) -> String {
    let mut parts = remark.splitn(4, ':');
    if let (Some("ir"), Some(line), Some(_col), Some(msg)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
        && let Some(at) = line
            .parse::<usize>()
            .ok()
            .and_then(|l| lines.get(l.wrapping_sub(1)))
    {
        return format!("{at}\n;     {}", msg.trim());
    }
    remark.to_string()
}

/// Set the target of `m` and run the optimization pipeline of `opt_level` on it.
fn optimize(m: LLVMModuleRef, tmr: tm::LLVMTargetMachineRef, opt_level: u32) -> Result<(), String> {
    run_pipeline(m, tmr, opt_level, false)
}

/// `optimize`, after `debugify` (which gives every instruction a line number: its
/// position in the module) if `debugify`.
fn run_pipeline(
    m: LLVMModuleRef,
    tmr: tm::LLVMTargetMachineRef,
    opt_level: u32,
    debugify: bool,
) -> Result<(), String> {
    // SAFETY: `m` is a module used only by this thread; `tmr` is a live target machine;
    // messages are freed.
    unsafe {
        let triple = tm::LLVMGetTargetMachineTriple(tmr);
        c::LLVMSetTarget(m, triple);
        c::LLVMDisposeMessage(triple);
        let dl = tm::LLVMCreateTargetDataLayout(tmr);
        LLVMSetModuleDataLayout(m, dl);
        llvm_sys::target::LLVMDisposeTargetData(dl);

        let opts = pb::LLVMCreatePassBuilderOptions();
        pb::LLVMPassBuilderOptionsSetLoopVectorization(opts, 1);
        pb::LLVMPassBuilderOptionsSetSLPVectorization(opts, 1);
        pb::LLVMPassBuilderOptionsSetLoopInterleaving(opts, 1);
        pb::LLVMPassBuilderOptionsSetLoopUnrolling(opts, 1);
        let passes = format!("default<O{}>", opt_level.min(3));
        let passes = cstring(&if debugify {
            format!("debugify,{passes}")
        } else {
            passes
        });
        let e = pb::LLVMRunPasses(m, passes.as_ptr(), tmr, opts);
        pb::LLVMDisposePassBuilderOptions(opts);
        if !e.is_null() {
            let msg = llvm_sys::error::LLVMGetErrorMessage(e);
            let s = CStr::from_ptr(msg).to_string_lossy().into_owned();
            llvm_sys::error::LLVMDisposeErrorMessage(msg);
            return Err(format!("optimization failed: {s}"));
        }
    }
    Ok(())
}

/// The IR of a module as the compiler sees it after optimization: `ir` (as printed
/// before compiling) parsed into a fresh context and run through the same pipeline.
/// With `remarks`, LLVM's optimization remarks first, as comments (see `optimized_ir`).
fn optimized_text(
    ir: &str,
    target: &Target,
    opt_level: u32,
    remarks: bool,
) -> Result<String, String> {
    let machine = target.machine(opt_level)?;
    let tmr = machine.as_mut_ptr();
    let mut text = String::new();
    if remarks {
        text.push_str("; optimization remarks, each after the instruction of the IR before\n");
        text.push_str("; optimization it is about\n");
        for remark in with_module(ir, |ctx, m| collect_remarks(ctx, m, tmr, opt_level))? {
            text.push_str(&format!("; {remark}\n"));
        }
        text.push('\n');
    }
    with_module(ir, |_, m| {
        let _shared = REMARKS.read().unwrap_or_else(|e| e.into_inner());
        optimize(m, tmr, opt_level).map(|()| text + &print_module(m))
    })
}

/// `f(ctx, module)` with `ir` parsed into a fresh context, disposed after.
fn with_module<T>(
    ir: &str,
    f: impl FnOnce(LLVMContextRef, LLVMModuleRef) -> Result<T, String>,
) -> Result<T, String> {
    let text = cstring(ir);
    let name = cstring("ir");
    // SAFETY: a private context, module and memory buffer, disposed on every path;
    // parsing doesn't take the buffer, and messages are freed.
    unsafe {
        let ctx = c::LLVMContextCreate();
        let buf = c::LLVMCreateMemoryBufferWithMemoryRangeCopy(
            text.as_ptr(),
            text.as_bytes().len(),
            name.as_ptr(),
        );
        let mut module = std::ptr::null_mut();
        let mut msg = std::ptr::null_mut();
        let failed = llvm_sys::ir_reader::LLVMParseIRInContext2(ctx, buf, &mut module, &mut msg);
        c::LLVMDisposeMemoryBuffer(buf);
        if failed != 0 {
            let s = CStr::from_ptr(msg).to_string_lossy().into_owned();
            c::LLVMDisposeMessage(msg);
            c::LLVMContextDispose(ctx);
            return Err(format!("can't parse the IR: {s}"));
        }
        let r = f(ctx, module);
        c::LLVMDisposeModule(module);
        c::LLVMContextDispose(ctx);
        r
    }
}

/// The optimization remarks of running the pipeline on `m` (in `ctx`, used for nothing
/// else), each with the instruction it is about.
fn collect_remarks(
    ctx: LLVMContextRef,
    m: LLVMModuleRef,
    tmr: tm::LLVMTargetMachineRef,
    opt_level: u32,
) -> Result<Vec<String>, String> {
    // SAFETY: `m` is a live module of `ctx`, both only used here. (`debugify` only
    // numbers the instructions of a module without debug information.)
    let lines = unsafe {
        let lines = instruction_lines(m);
        llvm_sys::debuginfo::LLVMStripModuleDebugInfo(m);
        lines
    };
    let mut collected: Vec<String> = Vec::new();
    // SAFETY: `collected` outlives the pipeline run, the only use of the handler.
    unsafe {
        c::LLVMContextSetDiagnosticHandler(
            ctx,
            Some(collect_diagnostic),
            &mut collected as *mut Vec<String> as *mut std::ffi::c_void,
        )
    };
    {
        let _alone = REMARKS.write().unwrap_or_else(|e| e.into_inner());
        set_remark_passes(".*");
        let r = run_pipeline(m, tmr, opt_level, true);
        // a pattern nothing matches: off again
        set_remark_passes("a^");
        r?;
    }
    Ok(collected.iter().map(|r| located(r, &lines)).collect())
}

/// With `PYTENSOR_LLVM_DUMP_IR=<directory>`, write the optimized IR of `m` there, as
/// `<n>-<module name>.opt.ll`: `n` counts the modules the process compiled, as module
/// names repeat (every compiled unit is `node_OpFromGraph`).
///
/// # Safety
/// `m` is a live module only this thread uses.
unsafe fn dump_ir(m: LLVMModuleRef) {
    static DUMPED: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = std::env::var_os("PYTENSOR_LLVM_DUMP_IR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    // SAFETY: the module's identifier, copied before the module changes.
    let name: String = unsafe { CStr::from_ptr(c::LLVMGetModuleIdentifier(m, &mut 0)) }
        .to_string_lossy()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let n = DUMPED.fetch_add(1, Ordering::Relaxed);
    let _ = std::fs::write(dir.join(format!("{n:04}-{name}.opt.ll")), print_module(m));
}

/// Optimize a module and generate an object file.
fn codegen(m: LLVMModuleRef, target: &Target, opt_level: u32) -> Result<Vec<u8>, String> {
    let _shared = REMARKS.read().unwrap_or_else(|e| e.into_inner());
    let machine = target.machine(opt_level)?;
    let tmr = machine.as_mut_ptr();
    optimize(m, tmr, opt_level)?;
    // SAFETY: `m` is a finished module used only by this thread; `tmr` is a live target
    // machine; buffers and messages are freed.
    unsafe {
        dump_ir(m);
        let mut msg = std::ptr::null_mut();
        let mut buf = std::ptr::null_mut();
        let bad = tm::LLVMTargetMachineEmitToMemoryBuffer(
            tmr,
            m,
            tm::LLVMCodeGenFileType::LLVMObjectFile,
            &mut msg,
            &mut buf,
        );
        if bad != 0 {
            let s = CStr::from_ptr(msg).to_string_lossy().into_owned();
            c::LLVMDisposeMessage(msg);
            return Err(format!("code generation failed: {s}"));
        }
        let start = c::LLVMGetBufferStart(buf) as *const u8;
        let len = c::LLVMGetBufferSize(buf);
        let obj = std::slice::from_raw_parts(start, len).to_vec();
        c::LLVMDisposeMemoryBuffer(buf);
        Ok(obj)
    }
}
