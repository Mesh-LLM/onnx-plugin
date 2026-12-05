//! Replay trusted native program ports emitted by the ANE experiment.

#[cfg(all(feature = "coreml", target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, Result, ensure};
    use mesh_onnx::execution::direct_ane::{Backend, Port, Program};
    use std::{
        fs,
        path::{Path, PathBuf},
        time::Instant,
    };

    struct Receipt {
        name: String,
        values: Vec<u16>,
    }

    fn receipts(root: &Path, file: &str) -> Result<Vec<Receipt>> {
        fs::read_to_string(root.join(file))?
            .lines()
            .map(|line| {
                let fields: Vec<_> = line.split('\t').collect();
                let [name, count, file] = fields.as_slice() else {
                    anyhow::bail!("invalid compiler port receipt");
                };
                let count = count.parse::<usize>()?;
                let bytes = fs::read(root.join(file))?;
                ensure!(
                    count.checked_mul(2) == Some(bytes.len()),
                    "FP16 port receipt has the wrong size"
                );
                let values = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_le_bytes)
                    .collect();
                Ok(Receipt {
                    name: (*name).into(),
                    values,
                })
            })
            .collect()
    }

    struct Stage {
        program: Program,
        inputs: Vec<Receipt>,
        outputs: Vec<Receipt>,
    }

    impl Stage {
        fn load(root: &Path, backend: &Backend) -> Result<Self> {
            let inputs = receipts(root, "inputs.tsv")?;
            let outputs = receipts(root, "outputs.tsv")?;
            let mil = PathBuf::from(fs::read_to_string(root.join("mil.txt"))?.trim());
            let ports = |items: &[Receipt]| {
                items
                    .iter()
                    .map(|item| Port::new(&item.name, item.values.len()))
                    .collect::<Result<_>>()
            };
            // SAFETY: this executable takes a trusted fixture emitted by the
            // native bridge exporter from the same compiled program and ports.
            let program = unsafe {
                backend.compile(
                    &mil,
                    &root.join("plugin-native-cache"),
                    ports(&inputs)?,
                    ports(&outputs)?,
                )
            }?;
            Ok(Self {
                program,
                inputs,
                outputs,
            })
        }
    }

    fn check_outputs(values: &[Vec<u16>], expected: &[Receipt]) -> Result<()> {
        for (actual, receipt) in values.iter().zip(expected) {
            ensure!(
                *actual == receipt.values,
                "FP16 output differs at {}",
                receipt.name
            );
        }
        Ok(())
    }

    let root = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .context("expected a trusted native bridge fixture directory")?;
    let library = fs::read_to_string(root.join("dylib.txt"))?;
    // SAFETY: the developer supplies a fixture from the pinned native shim
    // and its own exported ABI, including the library path.
    let backend = unsafe { Backend::load(Path::new(library.trim())) }?;
    let mut encoder = Stage::load(&root.join("encoder"), &backend)?;
    let mut prompt = Stage::load(&root.join("prompt"), &backend)?;
    let name = fs::read_to_string(root.join("prompt/linked-input.txt"))?;
    let link = prompt
        .inputs
        .iter()
        .position(|input| input.name == name.trim())
        .context("prompt signature has no encoder input")?;
    let inputs: Vec<_> = encoder
        .inputs
        .iter()
        .map(|item| item.values.as_slice())
        .collect();
    let mut samples = Vec::new();
    for round in 0..28 {
        let start = Instant::now();
        let encoded = encoder.program.run(&inputs)?;
        let [hidden] = encoded else {
            anyhow::bail!("encoder does not have a single output")
        };
        let mut prompt_inputs: Vec<_> = prompt
            .inputs
            .iter()
            .map(|item| item.values.as_slice())
            .collect();
        prompt_inputs[link] = hidden;
        let predicted = prompt.program.run(&prompt_inputs)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        check_outputs(encoded, &encoder.outputs)?;
        check_outputs(predicted, &prompt.outputs)?;
        if round >= 4 {
            samples.push(elapsed);
        }
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{}",
        serde_json::json!({
            "encoder_ports": encoder.outputs.len(), "prompt_ports": prompt.outputs.len(),
            "exact_runs": 28, "warm_runs": samples.len(), "median_ms": (samples[11] + samples[12]) / 2.0
        })
    );
    Ok(())
}

#[cfg(not(all(feature = "coreml", target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("this example requires macOS and the coreml feature");
}
