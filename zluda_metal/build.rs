use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let clang = env::var("ZLUDA_METAL_CLANG").unwrap_or_else(|_| "clang++".to_string());
    let llvm_config =
        env::var("ZLUDA_SYSTEM_LLVM_CONFIG").unwrap_or_else(|_| "llvm-config".to_string());
    println!("cargo:rerun-if-env-changed=ZLUDA_METAL_CLANG");
    println!("cargo:rerun-if-env-changed=ZLUDA_SYSTEM_LLVM_CONFIG");

    // 1. The Metal flavour of the PTX helper library, compiled with upstream clang
    let impl_src = "../ptx/lib/zluda_ptx_metal_impl.cpp";
    println!("cargo:rerun-if-changed={impl_src}");
    println!("cargo:rerun-if-changed=../ptx/lib/metal_impl");
    let impl_bc = out.join("zluda_ptx_metal_impl.bc");
    let impl_args = [
        "-std=c++17",
        "--target=amdgcn-amd-amdhsa",
        "-nogpulib",
        "-O2",
        "-ffreestanding",
        "-fno-exceptions",
        "-fno-rtti",
        // PTX memory is untyped: no type-based alias metadata from the helpers' C++ types
        "-fno-strict-aliasing",
        "-emit-llvm",
        "-c",
        impl_src,
        "-o",
    ];
    // (it takes minutes: the build script also reruns for the other C++ sources, so an unchanged library is reused)
    let stamp = out.join("zluda_ptx_metal_impl.stamp");
    let key = sources_key(&[impl_src, "../ptx/lib/metal_impl"], &[&clang, &impl_args.join(" ")]);
    if !impl_bc.exists() || std::fs::read_to_string(&stamp).ok().as_deref() != Some(key.as_str()) {
        let status = Command::new(&clang)
            .args(impl_args)
            .arg(&impl_bc)
            .status()
            .expect("failed to run clang to build zluda_ptx_metal_impl.bc");
        assert!(status.success(), "clang failed on {impl_src}");
        std::fs::write(&stamp, &key).unwrap();
    }

    // 2. AIR lowering + metallib container (C++, LLVM)
    let cxxflags = Command::new(&llvm_config)
        .arg("--cxxflags")
        .output()
        .expect("llvm-config --cxxflags failed");
    let cxxflags = String::from_utf8(cxxflags.stdout).unwrap();
    let mut cc = llvm_cpp_build(&clang, &cxxflags);
    for f in ["cpp/air_lower.cpp", "cpp/metallib.cpp"] {
        cc.file(f);
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=cpp/air_lower.h");
    println!("cargo:rerun-if-changed=cpp/metallib.h");
    println!("cargo:rerun-if-changed=cpp/sha256.h");
    cc.compile("zluda_metal_compiler");

    // 3. metal-cpp runtime backend (+ the Linux test shim when not on Apple)
    let metal_cpp = find_metal_cpp();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let apple = target_os == "macos" || target_os == "ios";
    let mut backend = cc::Build::new();
    backend
        .cpp(true)
        .compiler(&clang)
        .flag("-std=c++17")
        .flag("-fblocks")
        .flag("-Wno-unused-parameter")
        .flag("-Wno-ignored-attributes");
    if !apple {
        // (before metal-cpp: the shim's objc / Foundation headers stand in for the system's)
        backend.include("linux_shim/include").files([
            "linux_shim/objc_runtime.cpp",
            "linux_shim/foundation.cpp",
            "linux_shim/swmetal.cpp",
        ]);
        println!("cargo:rerun-if-changed=linux_shim");
    }
    backend.include(&metal_cpp).file("cpp/metal_backend.cpp");
    println!("cargo:rerun-if-changed=cpp/metal_backend.cpp");
    println!("cargo:rerun-if-changed=cpp/metal_backend.h");
    backend.compile("zluda_metal_backend");
    if apple {
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=objc");
    } else {
        // software device executor (uses LLVM's ORC JIT)
        let mut exec = llvm_cpp_build(&clang, &cxxflags);
        exec.include("linux_shim/include")
            .file("linux_shim/sw_exec.cpp");
        exec.compile("zluda_metal_swexec");
    }

    // 4. the libraries' device code (src/blas.rs, fft.rs, sparse.rs, rand.rs, solver.rs, dnn.rs): each directory's
    //    gen_kernels.py (and gen_extra.py) MLIR, compiled by the LLVM fork's MLIR (GPU -> AIR -> AGX object). Without
    //    mlir-opt (ZLUDA_MLIR_OPT, or a sibling llvm-project build) the checked-in object its build.sh wrote is used.
    println!("cargo:rerun-if-env-changed=ZLUDA_MLIR_OPT");
    for lib in ["blas", "fft", "sparse", "rand", "solver", "dnn"] {
        build_mlir_kernels(&out, lib);
    }
}

/// A key for the contents of these files (directories: their files, in name order) and settings
fn sources_key(paths: &[&str], settings: &[&str]) -> String {
    use std::hash::{Hash, Hasher};
    fn add(p: &std::path::Path, h: &mut impl Hasher) {
        if p.is_dir() {
            let mut entries: Vec<_> = std::fs::read_dir(p).unwrap().map(|e| e.unwrap().path()).collect();
            entries.sort();
            entries.iter().for_each(|e| add(e, h));
        } else {
            p.hash(h);
            std::fs::read(p).unwrap().hash(h);
        }
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    paths.iter().for_each(|p| add(std::path::Path::new(p), &mut h));
    settings.hash(&mut h);
    format!("{:016x}", h.finish())
}

/// a C++ build with LLVM's flags (our own -std, and exceptions)
fn llvm_cpp_build(clang: &str, cxxflags: &str) -> cc::Build {
    let mut cc = cc::Build::new();
    cc.cpp(true).compiler(clang);
    for flag in cxxflags.split_whitespace() {
        if !flag.starts_with("-std=") && flag != "-fno-exceptions" {
            cc.flag(flag);
        }
    }
    cc.flag("-std=c++17")
        .flag("-fexceptions")
        .flag("-Wno-unused-parameter");
    cc
}

fn build_mlir_kernels(out: &std::path::Path, dir: &str) {
    let obj = format!("zluda_{dir}.agx.o");
    for f in ["gen_kernels.py", "gen_extra.py", "build.sh", &obj] {
        let f = format!("{dir}/{f}");
        // (a missing file would rerun the build script every time)
        if std::path::Path::new(&f).exists() {
            println!("cargo:rerun-if-changed={f}");
        }
    }
    let dst = out.join(&obj);
    let mlir_opt = env::var("ZLUDA_MLIR_OPT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../../llvm-project/build/bin/mlir-opt"));
    if mlir_opt.exists() {
        let status = Command::new("sh")
            .arg(format!("{dir}/build.sh"))
            .arg(&dst)
            .env("MLIR_OPT", &mlir_opt)
            .status()
            .unwrap_or_else(|_| panic!("failed to run {dir}/build.sh"));
        if status.success() {
            return;
        }
        println!("cargo:warning={dir}/build.sh failed: using the checked-in {dir}/{obj}");
    }
    std::fs::copy(format!("{dir}/{obj}"), &dst).unwrap_or_else(|_| panic!("{dir}/{obj}"));
}

fn find_metal_cpp() -> PathBuf {
    println!("cargo:rerun-if-env-changed=METAL_CPP_DIR");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let candidates = [
        env::var("METAL_CPP_DIR").ok().map(PathBuf::from),
        Some(manifest.join("../ext/metal-cpp")),
        Some(manifest.join("../../metal-cpp")),
    ];
    for c in candidates.into_iter().flatten() {
        if c.join("Metal/Metal.hpp").exists() {
            return c;
        }
    }
    panic!(
        "metal-cpp not found: set METAL_CPP_DIR to a checkout of metal-cpp \
         (https://developer.apple.com/metal/cpp/)"
    );
}
