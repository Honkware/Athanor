use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const CANDIDATE_CUDA_ARCHES: &[&str] = &[
    "80", "86", "89", "90a", "100a", "120a", "121a",
];
const FALLBACK_CUDA_ARCHES: &[&str] = &["80", "89", "90a", "120a"];

fn find_nvcc() -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("NVCC") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = env::var_os(var) {
            let candidate = Path::new(&root).join("bin").join("nvcc");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let standard = Path::new("/usr/local/cuda/bin/nvcc");
    if standard.is_file() {
        return Some(standard.to_path_buf());
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join("nvcc");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn resolve_cuda_arches(nvcc: &Path) -> Vec<String> {
    if let Ok(explicit) = env::var("ATHANOR_CUDA_ARCHES") {
        let parsed: Vec<String> = explicit
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    if let Ok(out) = Command::new(nvcc).arg("--list-gpu-code").output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let supported: Vec<&str> = text.lines().map(str::trim).collect();
        let filtered: Vec<String> = CANDIDATE_CUDA_ARCHES
            .iter()
            .filter(|arch| supported.contains(&format!("sm_{arch}").as_str()))
            .map(|s| (*s).to_string())
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
    }
    FALLBACK_CUDA_ARCHES.iter().map(|s| (*s).to_string()).collect()
}

fn find_cudart_lib_dir(nvcc: &Path) -> Option<PathBuf> {
    let bin_dir = nvcc.parent()?;
    let cuda_root = bin_dir.parent()?;
    for sub in ["lib64", "lib", "targets/x86_64-linux/lib", "targets/sbsa-linux/lib"] {
        let dir = cuda_root.join(sub);
        if dir.join("libcudart_static.a").is_file() {
            return Some(dir);
        }
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_cuda_pack)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda/athanor_pack.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ATHANOR_CUDA_ARCHES");

    if env::var_os("CARGO_FEATURE_CUDA_STATIC").is_none() {
        return;
    }

    let Some(nvcc) = find_nvcc() else {
        eprintln!(
            "error: cuda-static feature enabled, but nvcc was not found via NVCC, CUDA_HOME, CUDA_PATH, or PATH"
        );
        std::process::exit(1);
    };

    let arches = resolve_cuda_arches(&nvcc);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = out_dir.join("libathanor_pack.a");
    let cu_src = Path::new("cuda/athanor_pack.cu");

    let mut cmd = Command::new(&nvcc);
    cmd.arg("-std=c++20")
        .arg("-O3")
        .arg("--threads")
        .arg("0")
        .arg("-Xcompiler")
        .arg("-fPIC")
        .arg("-lib");

    for arch in &arches {
        cmd.arg(format!("-gencode=arch=compute_{arch},code=sm_{arch}"));
    }

    cmd.arg(cu_src).arg("-o").arg(&lib_path);

    let status = match cmd.status() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to spawn {}: {e}", nvcc.display());
            std::process::exit(1);
        }
    };
    if !status.success() {
        eprintln!("error: nvcc failed compiling {} with status {status}", cu_src.display());
        std::process::exit(1);
    }

    println!("cargo:rustc-cfg=has_cuda_pack");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=athanor_pack");

    if let Some(lib_dir) = find_cudart_lib_dir(&nvcc) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=static=cudart_static");
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=rt");
    }
}
