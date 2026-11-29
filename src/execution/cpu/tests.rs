//! Native tests for the wrapper's default MaxEfficiency policy plus explicit CPU.
//! Every runnable variant is timed before checking its output or provider profile.

use std::{io::Write, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use onnx_protobuf::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto,
    TypeProto, ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use protobuf::{Message, MessageField};

use crate::execution::{Device, GraphOptions, SessionOptions};

fn value(name: &str, kind: i32, count: i64) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: kind,
                shape: MessageField::some(TensorShapeProto {
                    dim: vec![Dimension {
                        value: Some(dimension::Value::DimValue(count)),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        op_type: op.into(),
        input: inputs.iter().map(|name| (*name).into()).collect(),
        output: vec![output.into()],
        ..Default::default()
    }
}

fn model(graph: GraphProto) -> ModelProto {
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            version: 17,
            ..Default::default()
        }],
        graph: MessageField::some(graph),
        ..Default::default()
    }
}

fn float_model(expanded: bool, count: usize) -> ModelProto {
    let mut graph = GraphProto {
        input: vec![value("values", 1, count as i64)],
        output: vec![
            value("activation", 1, count as i64),
            value("echo", 1, count as i64),
        ],
        ..Default::default()
    };
    graph.node = if expanded {
        graph.initializer = [("three", 3.0), ("zero", 0.0), ("six", 6.0)]
            .into_iter()
            .map(|(name, number)| TensorProto {
                name: name.into(),
                data_type: 1,
                float_data: vec![number],
                ..Default::default()
            })
            .collect();
        vec![
            node("Add", &["values", "three"], "added"),
            node("Clip", &["added", "zero", "six"], "clipped"),
            node("Div", &["clipped", "six"], "gate"),
            node("Mul", &["values", "gate"], "activation"),
        ]
    } else {
        vec![node("HardSwish", &["values"], "activation")]
    };
    graph.node.push(node("Identity", &["values"], "echo"));
    model(graph)
}

fn profile_is_cpu(path: &Path, expected_runs: usize) -> Result<()> {
    let raw = std::fs::read(path)?;
    // Test-only opt-in: retain exact raw bytes before parsing or assertions.
    // Copying is outside every measured Run interval and never changes runtime policy.
    if let Some(root) = std::env::var_os("ONNX_CPU_POLICY_TEST_ARTIFACTS") {
        let directory = std::path::PathBuf::from(root).join(
            path.parent()
                .and_then(Path::file_name)
                .context("profile parent has no name")?,
        );
        std::fs::create_dir_all(&directory)?;
        let destination = directory.join(path.file_name().context("profile has no filename")?);
        let mut output = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(destination)?;
        output.write_all(&raw)?;
        output.sync_all()?;
    }
    let events: serde_json::Value = serde_json::from_slice(&raw)?;
    let events = events.as_array().context("profile is not an event array")?;
    let kernels = events
        .iter()
        .filter(|event| {
            event["cat"] == "Node"
                && event["name"]
                    .as_str()
                    .is_some_and(|name| name.ends_with("_kernel_time"))
        })
        .collect::<Vec<_>>();
    ensure!(!kernels.is_empty(), "no provider-bearing kernel events");
    ensure!(
        kernels
            .iter()
            .all(|event| event["args"]["provider"] == "CPUExecutionProvider"),
        "non-CPU or missing kernel provider: {kernels:?}"
    );
    ensure!(
        events
            .iter()
            .filter(|event| event["name"] == "model_run")
            .count()
            == expected_runs,
        "profile model_run count differs from attempted calls"
    );
    eprintln!(
        "strict_cpu_profile={}",
        serde_json::json!({
        "provider":"CPUExecutionProvider","kernel_events":kernels.len(),"model_runs":expected_runs,
        "runtime_build_info":ort::info(),
        "scope":"ORT provider attribution only; physical hardware UNPROVEN"})
    );
    Ok(())
}

#[test]
fn wrapper_default_policy_cannot_round_fp32_echo_or_assign_coreml() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let input = vec![
        -f32::MAX,
        -100.,
        -3.0001,
        -3.,
        -2.9999,
        -1.5,
        -0.,
        0.,
        1.5,
        2.9999,
        3.,
        3.0001,
        100.,
        f32::MAX,
    ];
    let mut snapshots = Vec::new();
    let mut failures = Vec::new();
    for (label, expanded) in [("original", false), ("expanded", true)] {
        // SessionBuilder::new in pinned rc12 first installs MaxEfficiency.
        // The helper must append CPU after that, rather than merely name CPU.
        let built = (|| -> Result<Session> {
            Ok(super::cpu_session_builder()?
                .with_intra_threads(1)
                .map_err(ort::Error::<()>::from)?
                .with_optimization_level(GraphOptimizationLevel::Disable)
                .map_err(ort::Error::<()>::from)?
                .with_profiling(temp.path().join(label))
                .map_err(ort::Error::<()>::from)?
                .commit_from_memory(&float_model(expanded, input.len()).write_to_bytes()?)?)
        })();
        let mut session = match built {
            Ok(session) => session,
            Err(error) => {
                failures.push(format!("{label} timing=NOT RUN build error: {error}"));
                continue;
            }
        };
        for index in 0..7 {
            let feed = Tensor::from_array(([input.len()], input.clone()))?;
            let start = Instant::now();
            let observed = (|| -> Result<(Vec<f32>, Vec<f32>)> {
                let output = session.run(ort::inputs!["values" => feed])?;
                Ok((
                    output["activation"].try_extract_tensor::<f32>()?.1.to_vec(),
                    output["echo"].try_extract_tensor::<f32>()?.1.to_vec(),
                ))
            })();
            eprintln!(
                "strict_cpu_timing={}",
                serde_json::json!({"variant":label,"index":index,
                "phase":if index < 2 {"warmup"} else {"timed"},"host_ns":start.elapsed().as_nanos(),
                "runtime_error":observed.as_ref().err().map(ToString::to_string)})
            );
            if std::env::var_os("ONNX_CPU_POLICY_TEST_ARTIFACTS").is_some() {
                eprintln!(
                    "strict_cpu_output={}",
                    serde_json::json!({"variant":label,"index":index,"dtype":"float32",
                    "activation_bits":observed.as_ref().ok().map(|(values, _)| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                    "echo_bits":observed.as_ref().ok().map(|(_, values)| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                    "runtime_error":observed.as_ref().err().map(ToString::to_string)})
                );
            }
            snapshots.push((label, observed));
        }
        match session.end_profiling() {
            Ok(path) => {
                if let Err(error) = profile_is_cpu(Path::new(&path), 7) {
                    failures.push(format!("{label} profile: {error}"));
                }
            }
            Err(error) => failures.push(format!("{label} end profiling: {error}")),
        }
    }
    // Quality never filters either variant's native timing attempts.
    for (label, snapshot) in snapshots {
        let (activation, echo) = match snapshot {
            Ok(output) => output,
            Err(error) => {
                failures.push(format!("{label} run error: {error}"));
                continue;
            }
        };
        if echo.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            != input.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        {
            failures.push(format!("{label} FP32 echo bits changed: {echo:?}"));
        }
        if activation.len() != input.len()
            || activation.iter().zip(&input).any(|(&actual, &x)| {
                let expected = x * ((x + 3.0).clamp(0.0, 6.0) / 6.0);
                !actual.is_finite()
                    || (actual - expected).abs() > 0.000002 * expected.abs().max(1.0)
            })
        {
            failures.push(format!("{label} FP32 activation differs: {activation:?}"));
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn nonnumeric_original_graph_and_ane_ineligible_route_use_cpu_provider() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let original = model(GraphProto {
        input: vec![value("flags", 9, 4)],
        output: vec![value("inverted", 9, 4)],
        node: vec![node("Not", &["flags"], "inverted")],
        ..Default::default()
    });
    let path = temp.path().join("original.onnx");
    std::fs::write(&path, original.write_to_bytes()?)?;
    let bytes_before = std::fs::read(&path)?;
    let input = vec![true, false, true, false];
    let mut failures = Vec::new();
    let mut observed = Vec::new();
    for (label, device) in [
        ("cpu-request", Device::Cpu),
        ("ane-ineligible", Device::Ane),
    ] {
        let options = SessionOptions {
            device,
            diagnostics: Some(temp.path().join(label)),
            ..SessionOptions::cpu(1)
        };
        let mut graph = match options.load_with_options(&path, GraphOptions::default()) {
            Ok(graph) => graph,
            Err(error) => {
                failures.push(format!("{label} timing=NOT RUN build error: {error}"));
                continue;
            }
        };
        for index in 0..7 {
            let feed = Tensor::from_array(([4], input.clone()))?;
            let start = Instant::now();
            let output = graph.run(ort::inputs!["flags" => feed]);
            eprintln!(
                "strict_cpu_bool_timing={}",
                serde_json::json!({"variant":label,"index":index,
                "phase":if index < 2 {"warmup"} else {"timed"},"host_ns":start.elapsed().as_nanos(),
                "runtime_error":output.as_ref().err().map(ToString::to_string)})
            );
            let snapshot = output.and_then(|outputs| {
                Ok(outputs["inverted"].try_extract_tensor::<bool>()?.1.to_vec())
            });
            if std::env::var_os("ONNX_CPU_POLICY_TEST_ARTIFACTS").is_some() {
                eprintln!(
                    "strict_cpu_output={}",
                    serde_json::json!({"variant":label,"index":index,"dtype":"bool",
                    "values":snapshot.as_ref().ok(),"runtime_error":snapshot.as_ref().err().map(ToString::to_string)})
                );
            }
            observed.push((label, snapshot));
        }
        if graph.execution_info().resolved_device != Device::Cpu {
            failures.push(format!(
                "{label} did not resolve the non-floating graph to CPU"
            ));
        }
        match graph.end_profiling() {
            Ok(profiles) => {
                if profiles.is_empty() {
                    failures.push(format!("{label} missing CPU graph profile"));
                }
                for profile in profiles {
                    if let Err(error) = profile_is_cpu(Path::new(&profile), 7) {
                        failures.push(format!("{label} profile: {error}"));
                    }
                }
            }
            Err(error) => failures.push(format!("{label} end profiling: {error}")),
        }
    }
    for (label, output) in observed {
        match output {
            Ok(output) if output == input.iter().map(|value| !value).collect::<Vec<_>>() => {}
            other => failures.push(format!("{label} boolean output changed: {other:?}")),
        }
    }
    if std::fs::read(path)? != bytes_before {
        failures.push("original model bytes changed".into());
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
