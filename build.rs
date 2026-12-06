//! For GPU builds (`vulkan` / `cuda` features) transcribe.cpp is a shared
//! library plus loadable compute-backend modules (per-ISA CPU variants,
//! Vulkan, CUDA). Copy them next to our executable so `target/<profile>/` is
//! a self-contained distributable folder, and on Linux make the binary look
//! in its own directory for them.

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let shared = env::var_os("CARGO_FEATURE_VULKAN").is_some() || env::var_os("CARGO_FEATURE_CUDA").is_some();
    if !shared {
        return;
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
    let Some(profile_dir) = profile_dir() else { return };
    for key in ["DEP_TRANSCRIBE_CPP_RUNTIME_DIR", "DEP_TRANSCRIBE_CPP_MODULE_DIR"] {
        println!("cargo:rerun-if-env-changed={key}");
        let Some(dir) = env::var_os(key) else { continue };
        copy_libs(Path::new(&dir), &profile_dir);
    }
}

/// `<target>/<profile>` from OUT_DIR (`<profile>/build/<pkg>[-/]<hash>/out`).
fn profile_dir() -> Option<PathBuf> {
    let out = PathBuf::from(env::var_os("OUT_DIR")?);
    out.ancestors()
        .skip(1)
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(Path::parent)
        .map(Path::to_path_buf)
}

fn copy_libs(from: &Path, to: &Path) {
    let Ok(entries) = std::fs::read_dir(from) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let is_lib = name.ends_with(".dll") || name.ends_with(".dylib") || name.contains(".so");
        if p.is_file() && is_lib {
            if let Err(err) = std::fs::copy(&p, to.join(name)) {
                println!("cargo:warning=copying {}: {err}", p.display());
            }
        }
    }
}
