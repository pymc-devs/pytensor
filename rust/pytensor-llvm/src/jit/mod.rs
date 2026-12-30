//! Process-wide ORC LLJIT instance.
//!
//! We never hand LLVM IR to the JIT. Kernels are compiled to relocatable object files
//! (in parallel, one LLVM context per kernel) and only the finished objects are linked
//! here.
//!
//! The objects compiled together are linked as one package (`Jit::link`), into a
//! JITDylib of their own: their symbols are visible to each other and to nothing else,
//! as when a static library is linked into a binary. So two packages may hold the same
//! code under the same names, and a symbol only has to be unique within its package.
//! Every package sees the runtime's functions and the process's symbols.
//!
//! The package owns its code (`Package`): dropping it runs the modules' `release`
//! functions and removes the code and symbols from the JIT. The compiled modules of the
//! package share it (`ir::CompiledModule`), and everything that may call into the code
//! keeps one of them alive (a program's function), so the code goes exactly when
//! nothing can call it any more.

pub mod perf;
pub mod target;

use crate::runtime::math;
use llvm_sys::error::*;
use llvm_sys::orc2::lljit::*;
use llvm_sys::orc2::*;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub struct Jit {
    jit: LLVMOrcLLJITRef,
    es: LLVMOrcExecutionSessionRef,
    /// the global prefix of linker-level names ('_' on macOS, else none)
    prefix: std::ffi::c_char,
    /// how many JITDylibs were created (they are named by it)
    n_dylibs: usize,
}

// The LLJIT is internally synchronized; we additionally guard it with a Mutex.
// SAFETY: the LLJIT is internally synchronized; we additionally only use it behind
// the Mutex in `jit()`.
unsafe impl Send for Jit {}

/// A JITDylib of a package, or an empty one for the next package (`FREE`).
struct Dylib(LLVMOrcJITDylibRef);

// SAFETY: a JITDylib is only used through ORC, which synchronizes it (its execution
// session's lock).
unsafe impl Send for Dylib {}

/// The JITDylibs of dropped packages, emptied. ORC's C API can't remove a JITDylib, so
/// the next packages reuse them (with the runtime's symbols they were given).
static FREE: Mutex<Vec<Dylib>> = Mutex::new(Vec::new());

/// SAFETY: `err` is a live LLVMErrorRef; this consumes it.
unsafe fn err_to_string(err: LLVMErrorRef) -> String {
    // SAFETY: the function's contract; the message is disposed once.
    unsafe {
        let msg = LLVMGetErrorMessage(err);
        let s = CStr::from_ptr(msg).to_string_lossy().into_owned();
        LLVMDisposeErrorMessage(msg);
        s
    }
}

fn check(err: LLVMErrorRef, what: &str) -> Result<(), String> {
    if err.is_null() {
        Ok(())
    } else {
        // SAFETY: a non-null error returned by an LLVM call, consumed here.
        Err(format!("{what}: {}", unsafe { err_to_string(err) }))
    }
}

/// The process-wide JIT all generated code is linked into.
pub fn jit() -> &'static Mutex<Jit> {
    static JIT: OnceLock<Mutex<Jit>> = OnceLock::new();
    JIT.get_or_init(|| Mutex::new(Jit::new().expect("failed to create LLJIT")))
}

/// An object file to link (`Jit::link`).
pub struct Object<'a> {
    pub bytes: &'a [u8],
    /// one of its symbols (to name it for perf, and its buffer)
    pub symbol: &'a str,
    /// what it is called in perf maps
    pub label: &'a str,
}

impl Jit {
    fn new() -> Result<Self, String> {
        crate::jit::target::init_llvm();
        // SAFETY: LLVM C API calls on handles created right here; every error is
        // checked before a handle is used.
        unsafe {
            let builder = LLVMOrcCreateLLJITBuilder();
            let mut jit: LLVMOrcLLJITRef = std::ptr::null_mut();
            check(LLVMOrcCreateLLJIT(&mut jit, builder), "create LLJIT")?;
            Ok(Jit {
                jit,
                es: LLVMOrcLLJITGetExecutionSession(jit),
                prefix: LLVMOrcLLJITGetGlobalPrefix(jit),
                n_dylibs: 0,
            })
        }
    }

    /// The linker-level name of `name`: with the global prefix, as in the objects'
    /// symbol tables, interned. The caller releases it.
    fn intern(&self, name: &str) -> LLVMOrcSymbolStringPoolEntryRef {
        let mut mangled = Vec::with_capacity(name.len() + 1);
        if self.prefix != 0 {
            mangled.push(self.prefix as u8);
        }
        mangled.extend_from_slice(name.as_bytes());
        let c = CString::new(mangled).unwrap();
        // SAFETY: interning a string in the live session.
        unsafe { LLVMOrcExecutionSessionIntern(self.es, c.as_ptr()) }
    }

    /// An empty JITDylib for a package, which sees the runtime's functions and the
    /// process's symbols: one of a dropped package, else a new one.
    fn dylib(&mut self) -> Result<Dylib, String> {
        if let Some(jd) = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(jd);
        }
        let name = CString::new(format!("package{}", self.n_dylibs)).unwrap();
        self.n_dylibs += 1;
        // SAFETY: LLVM C API calls on the live session and the JITDylib created here;
        // every error is checked.
        unsafe {
            let mut jd: LLVMOrcJITDylibRef = std::ptr::null_mut();
            check(
                LLVMOrcExecutionSessionCreateJITDylib(self.es, &mut jd, name.as_ptr()),
                "create JITDylib",
            )?;

            // libm etc. from the host process
            let mut process: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
            check(
                LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess(
                    &mut process,
                    self.prefix,
                    None,
                    std::ptr::null_mut(),
                ),
                "process symbol generator",
            )?;
            LLVMOrcJITDylibAddGenerator(jd, process);

            // glibc's vector math library, for loops the vectorizer turned into _ZGV* calls
            if cfg!(target_os = "linux") {
                let path = CString::new("libmvec.so.1").unwrap();
                let mut mvec: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
                let err = LLVMOrcCreateDynamicLibrarySearchGeneratorForPath(
                    &mut mvec,
                    path.as_ptr(),
                    self.prefix,
                    None,
                    std::ptr::null_mut(),
                );
                if err.is_null() {
                    LLVMOrcJITDylibAddGenerator(jd, mvec);
                } else {
                    let _ = err_to_string(err);
                }
            }

            // MSVC codegen references `_fltused` from every object that uses floating
            // point. The CRT defines it statically, so no DLL exports it.
            #[cfg(windows)]
            let platform_symbols = {
                static FLTUSED: i32 = 0;
                vec![("_fltused", &FLTUSED as *const i32 as usize)]
            };
            #[cfg(not(windows))]
            let platform_symbols = vec![];

            // precompiled Rust scalar functions, the runtime's functions and its kernels
            let mut pairs: Vec<LLVMOrcCSymbolMapPair> = math::scalar_symbols()
                .into_iter()
                .chain(crate::runtime::runtime().functions.symbols())
                .chain(platform_symbols)
                .map(|(name, addr)| (name.to_string(), addr))
                .chain(crate::kernels::exports::symbols())
                .map(|(name, addr)| LLVMOrcCSymbolMapPair {
                    Name: self.intern(&name),
                    Sym: LLVMJITEvaluatedSymbol {
                        Address: addr as u64,
                        Flags: LLVMJITSymbolFlags {
                            GenericFlags:
                                (LLVMJITSymbolGenericFlags::LLVMJITSymbolGenericFlagsExported as u8)
                                    | (LLVMJITSymbolGenericFlags::LLVMJITSymbolGenericFlagsCallable
                                        as u8),
                            TargetFlags: 0,
                        },
                    },
                })
                .collect();
            let mu = LLVMOrcAbsoluteSymbols(pairs.as_mut_ptr(), pairs.len());
            check(LLVMOrcJITDylibDefine(jd, mu), "define Rust symbols")?;
            Ok(Dylib(jd))
        }
    }

    /// Link `objects` as one package, into a JITDylib of their own, and look up
    /// `symbols` there (each defined by one of them). Returns the package, which keeps
    /// the code in the JIT until it is dropped, and the symbols' addresses.
    pub fn link(
        &mut self,
        objects: &[Object<'_>],
        symbols: &[&str],
    ) -> Result<(Package, HashMap<String, usize>), String> {
        let jd = self.dylib()?;
        // SAFETY: the tracker of the package's JITDylib; the object bytes are copied
        // into LLVM-owned buffers the JIT takes.
        let package = unsafe {
            Package {
                rt: LLVMOrcJITDylibCreateResourceTracker(jd.0),
                jd: Some(jd),
                releases: Vec::new(),
            }
        };
        for obj in objects {
            let name = CString::new(obj.symbol).unwrap();
            // SAFETY: as above.
            unsafe {
                let buf = llvm_sys::core::LLVMCreateMemoryBufferWithMemoryRangeCopy(
                    obj.bytes.as_ptr() as *const _,
                    obj.bytes.len(),
                    name.as_ptr(),
                );
                check(
                    LLVMOrcLLJITAddObjectFileWithRT(self.jit, package.rt, buf),
                    "add object",
                )?;
            }
        }
        let jd = package.jd.as_ref().unwrap().0;
        let addresses = self.lookup(jd, symbols)?;
        for obj in objects {
            perf::register_object(obj.bytes, obj.symbol, addresses[obj.symbol], obj.label);
        }
        Ok((package, addresses))
    }

    /// Look up `names` in `jd` only, which links the objects defining them.
    fn lookup(
        &self,
        jd: LLVMOrcJITDylibRef,
        names: &[&str],
    ) -> Result<HashMap<String, usize>, String> {
        type Found = Option<Result<Vec<(usize, u64)>, String>>;
        extern "C" fn done(
            err: LLVMErrorRef,
            result: LLVMOrcCSymbolMapPairs,
            n: usize,
            ctx: *mut std::ffi::c_void,
        ) {
            // SAFETY: `ctx` is the reference `lookup` made for this call; `result`
            // holds `n` pairs unless there is an error, which is consumed here.
            unsafe {
                let slot = Arc::from_raw(ctx as *const (Mutex<Found>, Condvar));
                let found = if err.is_null() {
                    Ok(std::slice::from_raw_parts(result, n)
                        .iter()
                        .map(|p| (p.Name as usize, p.Sym.Address))
                        .collect())
                } else {
                    Err(format!("lookup: {}", err_to_string(err)))
                };
                *slot.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(found);
                slot.1.notify_one();
            }
        }

        let interned: Vec<_> = names.iter().map(|n| self.intern(n)).collect();
        let mut set: Vec<LLVMOrcCLookupSetElement> = interned
            .iter()
            .map(|&name| LLVMOrcCLookupSetElement {
                Name: name,
                LookupFlags: LLVMOrcSymbolLookupFlags::LLVMOrcSymbolLookupFlagsRequiredSymbol,
            })
            .collect();
        let mut order = [LLVMOrcCJITDylibSearchOrderElement {
            JD: jd,
            JDLookupFlags:
                LLVMOrcJITDylibLookupFlags::LLVMOrcJITDylibLookupFlagsMatchExportedSymbolsOnly,
        }];
        let slot: Arc<(Mutex<Found>, Condvar)> = Arc::new((Mutex::new(None), Condvar::new()));
        // SAFETY: the lookup copies the search order and the names; `done` is called
        // once, with its own reference to `slot`.
        unsafe {
            LLVMOrcExecutionSessionLookup(
                self.es,
                LLVMOrcLookupKind::LLVMOrcLookupKindStatic,
                order.as_mut_ptr(),
                order.len(),
                set.as_mut_ptr(),
                set.len(),
                done,
                Arc::into_raw(slot.clone()) as *mut _,
            );
        }
        let mut found = slot.0.lock().unwrap_or_else(|e| e.into_inner());
        while found.is_none() {
            found = slot.1.wait(found).unwrap_or_else(|e| e.into_inner());
        }
        let addresses: HashMap<usize, u64> = found.take().unwrap()?.into_iter().collect();
        let out = names
            .iter()
            .zip(&interned)
            .map(|(name, &s)| (name.to_string(), addresses[&(s as usize)] as usize))
            .collect();
        for s in interned {
            // SAFETY: releasing the references `intern` returned.
            unsafe { LLVMOrcReleaseSymbolStringPoolEntry(s) };
        }
        Ok(out)
    }
}

/// The code of a package linked into the JIT (`Jit::link`). Dropping it removes the
/// code and symbols from the JIT, so it must outlive every call into that code.
pub struct Package {
    rt: LLVMOrcResourceTrackerRef,
    /// its JITDylib, given back to `FREE` when it is dropped
    jd: Option<Dylib>,
    /// functions of the package to call before its code goes (`add_release`)
    releases: Vec<extern "C" fn()>,
}

impl Package {
    /// Call `release`, a function of the package, when the package is dropped, before
    /// its code is removed (`ir::module::RELEASE`).
    ///
    /// # Safety
    /// `release` is a function of this package that may be called once, from any
    /// thread, when nothing else runs the package's code.
    pub unsafe fn add_release(&mut self, release: extern "C" fn()) {
        self.releases.push(release);
    }
}

// SAFETY: a resource tracker is only used to remove its resources and to release it,
// which ORC synchronizes itself (its execution session's lock).
unsafe impl Send for Package {}
// SAFETY: as for `Send`: shared, a package is never used at all.
unsafe impl Sync for Package {}

impl Drop for Package {
    fn drop(&mut self) {
        for release in self.releases.drain(..) {
            release();
        }
        // Not under the `jit()` mutex: ORC synchronizes the removal itself, and a
        // package may be dropped while that mutex is held (when linking fails part way).
        // SAFETY: the tracker of this package, removed and released once.
        let removed = unsafe {
            let err = LLVMOrcResourceTrackerRemove(self.rt);
            let removed = err.is_null();
            if !removed {
                // Leaving the code in the JIT is safe; there is no one to report to.
                LLVMConsumeError(err);
            }
            LLVMOrcReleaseResourceTracker(self.rt);
            removed
        };
        // A JITDylib whose code is still in it can't hold the next package's.
        if removed && let Some(jd) = self.jd.take() {
            FREE.lock().unwrap_or_else(|e| e.into_inner()).push(jd);
        }
    }
}
