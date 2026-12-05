//! Inspect the shared model-derived temporal specialization.

#[cfg(all(feature = "coreml", target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use clap::Parser;
    use mesh_onnx::execution::temporal_attention::{PositionalSums, prepare, prepare_for_ane};
    use std::{
        fs,
        io::{BufWriter, Write},
        path::PathBuf,
    };

    #[derive(Parser)]
    struct Args {
        source: PathBuf,
        width: usize,
        output: PathBuf,
        /// Lift temporal convolution to a singleton spatial axis for ANE.
        #[arg(long)]
        native_convolutions: bool,
        /// Full feature tensor as little-endian float32.
        #[arg(long, requires = "prepared_dir")]
        features: Option<PathBuf>,
        /// New directory for the private encoder inputs.
        #[arg(long, requires = "features")]
        prepared_dir: Option<PathBuf>,
        /// Prepare the inputs without saving a derived graph.
        #[arg(long, requires = "features")]
        inputs_only: bool,
    }
    let args = Args::parse();
    let source = fs::read(args.source)?;
    let lower = if args.native_convolutions {
        prepare_for_ane
    } else {
        prepare
    };
    let candidate =
        lower(&source, args.width)?.context("source graph is ineligible at this retained width")?;
    if let (Some(features), Some(output)) = (args.features, args.prepared_dir) {
        let bytes = fs::read(features)?;
        ensure!(
            bytes.len().is_multiple_of(4),
            "invalid feature tensor bytes"
        );
        let values: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let sums = PositionalSums::from_onnx(&source, &candidate.manifest)?;
        let inputs = sums
            .prepare(&candidate.manifest, &values)
            .context("feature tensor lacks enough uniform padding for this width")?;
        fs::create_dir(&output)?;
        for (name, data) in [
            ("features.f32", inputs.features),
            ("positions.f32", inputs.positions),
            ("log_multiplicity.f32", inputs.log_multiplicity),
        ] {
            let mut writer = BufWriter::new(fs::File::create(output.join(name))?);
            for value in data {
                writer.write_all(&value.to_le_bytes())?;
            }
            writer.flush()?;
        }
        fs::write(output.join("active.txt"), inputs.active_rows.to_string())?;
    }
    if !args.inputs_only {
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(args.output)?
            .write_all(&candidate.onnx)?;
    }
    println!("{}", serde_json::to_string(&candidate.manifest)?);
    Ok(())
}

#[cfg(not(all(feature = "coreml", target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("this example requires macOS and the coreml feature");
}
