use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA_REPLAY").is_none() {
        return;
    }

    println!("cargo:rerun-if-changed=cuda/replay.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    let nvcc = env::var_os("NVCC").unwrap_or_else(|| "nvcc".into());
    let found = Command::new("which").arg(&nvcc).output().expect("locate nvcc");
    assert!(found.status.success(), "add nvcc to PATH or set NVCC");
    let nvcc = PathBuf::from(String::from_utf8(found.stdout).unwrap().trim())
        .canonicalize().expect("resolve nvcc path");
    let toolkit = nvcc.parent().and_then(|p| p.parent()).expect("locate CUDA toolkit");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_80".into());
    let status = Command::new(nvcc.as_path())
        .args(["--lib", "-O3", "--fmad=false", "--std=c++17", "-Xcompiler=-fPIC"])
        .arg(format!("-arch={arch}"))
        .args(["cuda/replay.cu", "-o"])
        .arg(output.join("libtvcache_cuda_replay.a"))
        .status().expect("run nvcc");
    assert!(status.success(), "CUDA replay compilation failed");
    println!("cargo:rustc-link-search=native={}", output.display());
    println!("cargo:rustc-link-search=native={}", toolkit.join("lib64").display());
    println!("cargo:rustc-link-lib=static=tvcache_cuda_replay");
    println!("cargo:rustc-link-lib=static=cudart_static");
    for library in ["stdc++", "dl", "pthread", "rt"] {
        println!("cargo:rustc-link-lib={library}");
    }
}
