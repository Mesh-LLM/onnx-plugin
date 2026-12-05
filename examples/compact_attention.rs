//! Prepare a guarded ONNX provider candidate for a captured input signature.

#[cfg(all(feature = "coreml", target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use clap::Parser;
    use serde::Deserialize;
    use std::{collections::BTreeMap, io::Write, path::PathBuf};

    #[derive(Parser)]
    struct Args {
        /// Prepared ONNX graph with the backend's existing mixed precision policy.
        source: PathBuf,
        /// Native benchmark receipt containing the prepared integer tensor inputs.
        inputs: PathBuf,
        /// An unused path for the guarded ONNX graph.
        output: PathBuf,
    }

    #[derive(Deserialize)]
    struct Tensor {
        name: String,
        dtype: String,
        shape: Vec<i64>,
        data: Vec<i64>,
    }

    #[derive(Deserialize)]
    struct Receipt {
        prepared_inputs: Vec<Tensor>,
    }

    let args = Args::parse();
    let receipt: Receipt = serde_json::from_slice(&std::fs::read(args.inputs)?)?;
    let mut shapes = BTreeMap::new();
    let mut values = BTreeMap::new();
    for tensor in receipt.prepared_inputs {
        ensure!(
            tensor.dtype == "int64",
            "expected int64 input {}",
            tensor.name
        );
        ensure!(
            shapes.insert(tensor.name.clone(), tensor.shape).is_none(),
            "duplicate input {}",
            tensor.name
        );
        values.insert(tensor.name, tensor.data);
    }
    let candidate = mesh_onnx::execution::compact_attention::prepare(
        &std::fs::read(args.source)?,
        &shapes,
        &values,
    )?
    .context("graph and captured inputs are ineligible for compact attention")?;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(args.output)?
        .write_all(&candidate.onnx)?;
    println!("{}", serde_json::to_string(&candidate.manifest)?);
    Ok(())
}

#[cfg(not(all(feature = "coreml", target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("this example requires macOS and the coreml feature");
}
