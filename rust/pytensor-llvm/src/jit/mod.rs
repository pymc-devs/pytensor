//! Process-wide ORC LLJIT instance.
//!
//! We never hand LLVM IR to the JIT. Kernels are compiled to relocatable object files
//! (in parallel, one LLVM context per kernel) and only the finished objects are linked
//! here.
//!
//! Each linked object has a resource tracker of its own, held by its `Code`. Dropping
//! the `Code` removes the object's machine code and symbols from the JIT. The compiled
//! module owns its `Code` (`ir::CompiledModule`), and everything that may call into the
//! code keeps that module alive (a program's function, the link tables of the modules
//! calling it), so the code goes exactly when nothing can call it any more.

pub mod perf;
pub mod target;

use crate::runtime::math;
use llvm_sys::error::*;
use llvm_sys::orc2::lljit::*;
use llvm_sys::orc2::*;
use std::ffi::{CStr, CString};
use std::sync::Mutex;

pub struct Jit {
    jit: LLVMOrcLLJITRef,
    jd: LLVMOrcJITDylibRef,
}

// The LLJIT is internally synchronized; we additionally guard it with a Mutex.
// SAFETY: the LLJIT is internally synchronized; we additionally only use it behind
// the Mutex in `jit()`.
unsafe impl Send for Jit {}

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

/// The process-wide JIT (it lives in the runtime, `crate::runtime::runtime()`).
pub fn jit() -> &'static Mutex<Jit> {
    crate::runtime::runtime().jit()
}

impl Jit {
    pub(crate) fn new() -> Result<Self, String> {
        crate::jit::target::init_llvm();
        // SAFETY: LLVM C API calls on handles created right here; every error is
        // checked before a handle is used.
        unsafe {
            let builder = LLVMOrcCreateLLJITBuilder();
            let mut jit: LLVMOrcLLJITRef = std::ptr::null_mut();
            check(LLVMOrcCreateLLJIT(&mut jit, builder), "create LLJIT")?;
            let jd = LLVMOrcLLJITGetMainJITDylib(jit);
            let prefix = LLVMOrcLLJITGetGlobalPrefix(jit);

            // libm etc. from the host process
            let mut gen1: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
            check(
                LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess(
                    &mut gen1,
                    prefix,
                    None,
                    std::ptr::null_mut(),
                ),
                "process symbol generator",
            )?;
            LLVMOrcJITDylibAddGenerator(jd, gen1);

            // glibc's vector math library, for loops the vectorizer turned into _ZGV* calls
            if cfg!(target_os = "linux") {
                let path = CString::new("libmvec.so.1").unwrap();
                let mut gen2: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
                let err = LLVMOrcCreateDynamicLibrarySearchGeneratorForPath(
                    &mut gen2,
                    path.as_ptr(),
                    prefix,
                    None,
                    std::ptr::null_mut(),
                );
                if err.is_null() {
                    LLVMOrcJITDylibAddGenerator(jd, gen2);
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

            // precompiled Rust scalar functions. Definitions take linker-level names:
            // with the global prefix ('_' on macOS), as in the objects' symbol tables.
            let es = LLVMOrcLLJITGetExecutionSession(jit);
            let mut pairs: Vec<LLVMOrcCSymbolMapPair> = math::scalar_symbols()
                .into_iter()
                .chain(crate::runtime::runtime().functions.symbols())
                .chain(platform_symbols)
                .map(|(name, addr)| {
                    let mut mangled = Vec::with_capacity(name.len() + 1);
                    if prefix != 0 {
                        mangled.push(prefix as u8);
                    }
                    mangled.extend_from_slice(name.as_bytes());
                    let c = CString::new(mangled).unwrap();
                    LLVMOrcCSymbolMapPair {
                        Name: LLVMOrcExecutionSessionIntern(es, c.as_ptr()),
                        Sym: LLVMJITEvaluatedSymbol {
                            Address: addr as u64,
                            Flags: LLVMJITSymbolFlags {
                                GenericFlags: (LLVMJITSymbolGenericFlags::LLVMJITSymbolGenericFlagsExported as u8)
                                    | (LLVMJITSymbolGenericFlags::LLVMJITSymbolGenericFlagsCallable as u8),
                                TargetFlags: 0,
                            },
                        },
                    }
                })
                .collect();
            let mu = LLVMOrcAbsoluteSymbols(pairs.as_mut_ptr(), pairs.len());
            check(LLVMOrcJITDylibDefine(jd, mu), "define Rust symbols")?;

            Ok(Jit { jit, jd })
        }
    }

    /// Address of a symbol of an object added earlier.
    pub fn lookup(&mut self, name: &str) -> Result<usize, String> {
        let n = CString::new(name).map_err(|e| e.to_string())?;
        let mut addr: LLVMOrcExecutorAddress = 0;
        // SAFETY: looking up a symbol in the live JIT.
        unsafe {
            check(
                LLVMOrcLLJITLookup(self.jit, &mut addr, n.as_ptr()),
                "lookup",
            )?
        };
        Ok(addr as usize)
    }

    /// Link an object file. Returns its `Code`, which keeps the object in the JIT until
    /// it is dropped. `name` is a symbol of the object, looked up to link it now.
    pub fn add_object(&mut self, name: &str, obj: &[u8], label: &str) -> Result<Code, String> {
        // SAFETY: `self.jit`/`self.jd` are the live LLJIT handles (we hold &mut via the
        // Mutex); the object bytes are copied into an LLVM-owned buffer the JIT takes.
        unsafe {
            let code = Code(LLVMOrcJITDylibCreateResourceTracker(self.jd));
            let bufname = CString::new(name).unwrap();
            let buf = llvm_sys::core::LLVMCreateMemoryBufferWithMemoryRangeCopy(
                obj.as_ptr() as *const _,
                obj.len(),
                bufname.as_ptr(),
            );
            check(
                LLVMOrcLLJITAddObjectFileWithRT(self.jit, code.0, buf),
                "add object",
            )?;
            let mut addr: LLVMOrcExecutorAddress = 0;
            check(
                LLVMOrcLLJITLookup(self.jit, &mut addr, bufname.as_ptr()),
                "lookup",
            )?;
            crate::jit::perf::register_object(obj, name, addr as usize, label);
            Ok(code)
        }
    }
}

/// The code of an object linked into the JIT (`Jit::add_object`): its resource tracker.
/// Dropping it removes the object's code and symbols from the JIT, so it must outlive
/// every call into that code.
pub struct Code(LLVMOrcResourceTrackerRef);

// SAFETY: a resource tracker is only used to remove its resources and to release it,
// which ORC synchronizes itself (its execution session's lock).
unsafe impl Send for Code {}
unsafe impl Sync for Code {}

impl Drop for Code {
    fn drop(&mut self) {
        // Not under the `jit()` mutex: ORC synchronizes the removal itself, and a `Code`
        // may be dropped while that mutex is held (when linking fails part way).
        // SAFETY: the tracker of this `Code`, removed and released once.
        unsafe {
            let err = LLVMOrcResourceTrackerRemove(self.0);
            if !err.is_null() {
                // Leaving the code in the JIT is safe; there is no one to report to.
                LLVMConsumeError(err);
            }
            LLVMOrcReleaseResourceTracker(self.0);
        }
    }
}
