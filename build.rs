fn main() {
    #[cfg(feature = "coreml")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let schema = "src/execution/coreml_program/wire.proto";
        println!("cargo:rerun-if-changed={schema}");
        protobuf_codegen::Codegen::new()
            .pure()
            .include("src/execution/coreml_program")
            .input(schema)
            .cargo_out_dir("coreml_program")
            .run_from_script();
        if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
            let native = "src/execution/direct_ane/native";
            println!("cargo:rerun-if-changed={native}");
            println!("cargo:rustc-link-lib=framework=Foundation");
            cc::Build::new()
                .cpp(true)
                .flag("-fobjc-arc")
                .file(format!("{native}/ane_e5rt_dispatch.mm"))
                .compile("onnx_ane_dispatch");
        }
    }
}
