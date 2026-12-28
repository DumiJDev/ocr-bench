fn main() {
    let ort = std::env::var("ORT_DIR").unwrap_or_else(|_| "../vendor/ort".into());
    println!("cargo:rerun-if-env-changed=ORT_DIR");
    println!("cargo:rustc-link-search=native={ort}/lib");
    println!("cargo:rustc-link-lib=dylib=onnxruntime");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/ort");
}
