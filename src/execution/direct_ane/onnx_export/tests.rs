use std::{collections::BTreeMap, path::PathBuf, time::Instant};

use half::f16;
use serde::Deserialize;

use crate::execution::temporal_attention::{self, PositionalSums};

use super::*;

#[derive(Deserialize)]
struct Fixture {
    source: PathBuf,
    library: PathBuf,
    widths: BTreeMap<usize, Vec<Request>>,
}

#[derive(Deserialize)]
struct Request {
    case: String,
    features: PathBuf,
    reference: PathBuf,
    active: usize,
}

#[test]
#[ignore = "requires the native ANE shim and a trusted original-encoder replay fixture"]
fn rust_exports_native_encoder_from_original_onnx() -> Result<()> {
    let path =
        std::env::var_os("ONNX_NATIVE_ENCODER_FIXTURE").context("missing fixture directory")?;
    let path = PathBuf::from(path).canonicalize()?;
    let fixture: Fixture = serde_json::from_slice(&fs::read(path.join("fixture.json"))?)?;
    ensure!(!fixture.widths.is_empty(), "missing encoder replay widths");
    let source = fs::read(&fixture.source)?;
    // SAFETY: The developer-provided fixture points to the pinned, trusted
    // native shim that implements the dispatch ABI.
    let backend = unsafe { Backend::load(&fixture.library) }?;
    let scratch = tempfile::tempdir_in(&path)?;
    for (width, requests) in &fixture.widths {
        ensure!(!requests.is_empty(), "missing replay inputs for this width");
        let candidate = temporal_attention::prepare_for_ane(&source, *width)?
            .context("original encoder is ineligible")?;
        let manifest = candidate.manifest;
        let positions = PositionalSums::from_onnx(&source, &manifest)?;
        let timer = Instant::now();
        let mut program = backend
            .compile_onnx_fp16(
                &candidate.onnx,
                scratch.path(),
                &scratch.path().join("native"),
            )
            .with_context(|| format!("compile encoder at width {width}"))?;
        let compile_ms = timer.elapsed().as_secs_f64() * 1000.0;
        let ordered_names = program
            .input_names()
            .map(|name| name.to_str().map(str::to_owned))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut maximum_difference = 0f32;
        let mut unequal = 0;
        for request in requests {
            let bytes = fs::read(path.join(&request.features))?;
            let (features, extra) = bytes.as_chunks::<4>();
            ensure!(extra.is_empty(), "invalid encoder fixture feature tensor");
            let features: Vec<_> = features.iter().copied().map(f32::from_le_bytes).collect();
            let prepared = positions
                .prepare(&manifest, &features)
                .context("prepare encoder input")?;
            assert_eq!(prepared.active_rows, request.active, "{}", request.case);
            let inputs = ordered_names
                .iter()
                .map(|name| {
                    let tensor = if name == &manifest.feature_input {
                        &prepared.features
                    } else if name == manifest.position_input {
                        &prepared.positions
                    } else if name == manifest.multiplicity_input {
                        &prepared.log_multiplicity
                    } else {
                        anyhow::bail!("unmapped encoder input {name}");
                    };
                    Ok(tensor
                        .iter()
                        .map(|&v| f16::from_f32(v).to_bits())
                        .collect::<Vec<_>>())
                })
                .collect::<Result<Vec<_>>>()?;
            let bindings: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
            let [output] = program.run(&bindings)? else {
                anyhow::bail!("expected one encoder output")
            };
            let reference = fs::read(path.join(&request.reference))?;
            ensure!(
                reference.len() == output.len() * 2,
                "encoder output size differs"
            );
            if !output
                .iter()
                .zip(reference.as_chunks::<2>().0)
                .all(|(&got, &expected)| got == u16::from_le_bytes(expected))
            {
                unequal += 1;
                let max = output
                    .iter()
                    .zip(reference.as_chunks::<2>().0)
                    .map(|(&got, &expected)| {
                        (f16::from_bits(got).to_f32() - f16::from_le_bytes(expected).to_f32()).abs()
                    })
                    .fold(0.0, f32::max);
                maximum_difference = maximum_difference.max(max);
            }
        }
        println!(
            "width={width} cases={} equal={} max_abs_difference={maximum_difference} compile_ms={compile_ms}",
            requests.len(),
            requests.len() - unequal
        );
        assert_eq!(unequal, 0, "native encoder outputs differ at width {width}");
    }
    assert_eq!(fs::read(&fixture.source)?, source);
    Ok(())
}
