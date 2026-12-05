//! Rewrite a provider-exported Core ML partition for benchmark qualification.

#[cfg(all(feature = "coreml", target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use clap::Parser;
    use onnx_protobuf::{ModelProto, attribute_proto::AttributeType};
    use protobuf::Message;
    use std::{collections::BTreeMap, io::Write, path::PathBuf};

    #[derive(Parser)]
    struct Args {
        /// Unmodified provider-exported model file.
        source: PathBuf,
        /// Prepared ONNX graph that registered the scaled normalization sites.
        prepared: PathBuf,
        /// Path to write the derived model file.
        output: PathBuf,
        #[arg(long)]
        input_scale: f32,
        /// Compile the package containing the derived model with the system Core ML framework.
        #[arg(long, requires = "compiled")]
        package: Option<PathBuf>,
        /// Write the compiled model to this unused directory path.
        #[arg(long, requires = "package")]
        compiled: Option<PathBuf>,
    }

    let args = Args::parse();
    ensure!(
        args.source != args.output && args.prepared != args.output,
        "output must use its own path"
    );
    let prepared = ModelProto::parse_from_bytes(&std::fs::read(&args.prepared)?)?;
    let mut epsilons = BTreeMap::new();
    for node in &prepared
        .graph
        .as_ref()
        .context("prepared ONNX graph missing")?
        .node
    {
        if node.op_type != "InstanceNormalization"
            || !(node.domain.is_empty() || node.domain == "ai.onnx")
        {
            continue;
        }
        let [output] = node.output.as_slice() else {
            anyhow::bail!("invalid normalization output")
        };
        let scaled = node
            .attribute
            .iter()
            .find(|attribute| {
                attribute.name == "epsilon"
                    && attribute.type_.enum_value().ok() == Some(AttributeType::FLOAT)
            })
            .context("scaled epsilon is missing")?
            .f;
        let prior = epsilons.insert(
            output.clone(),
            scaled / (args.input_scale * args.input_scale),
        );
        ensure!(prior.is_none(), "duplicate normalization output {output}");
    }
    let (artifact, report) = mesh_onnx::execution::coreml_program::lower(
        &std::fs::read(args.source)?,
        &epsilons,
        args.input_scale,
    )?;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)?
        .write_all(&artifact)?;
    if let (Some(package), Some(compiled)) = (&args.package, &args.compiled) {
        ensure!(
            args.output
                .canonicalize()?
                .starts_with(package.canonicalize()?),
            "derived model must be inside the package"
        );
        mesh_onnx::execution::coreml_program::compile_package(package, compiled)?;
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(not(all(feature = "coreml", target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("this example requires macOS and the coreml feature");
}
