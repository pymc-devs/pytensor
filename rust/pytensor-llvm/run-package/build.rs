//! Links the exported package `model` whose object file `PTL_PACKAGE_OBJECT` names
//! (`pytensor/link/llvm/export.py`).
//!
//! It is linked as a library of this crate, which the linker sees before the runtime's
//! code, so that the runtime functions the package calls are found there. WebAssembly's
//! linker (lld) finds symbols whatever the order, and takes the object as it is.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=PTL_PACKAGE_OBJECT");
    let Ok(object) = std::env::var("PTL_PACKAGE_OBJECT") else {
        return;
    };
    println!("cargo:rerun-if-changed={object}");
    if std::env::var("CARGO_CFG_TARGET_FAMILY").is_ok_and(|f| f.split(',').any(|f| f == "wasm")) {
        println!("cargo:rustc-link-arg={object}");
        return;
    }
    let object = Path::new(&object);
    let directory = object.parent().expect("the object's directory");
    let file = object.file_name().expect("the object's file name");
    println!("cargo:rustc-link-search=native={}", directory.display());
    println!(
        "cargo:rustc-link-lib=static:+verbatim={}",
        file.to_string_lossy()
    );
}
