//! Local causal diagnostics, never an acceleration policy or performance claim.
use super::*;
use ort::value::Tensor;
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

fn timed<T>(
    label: &str,
    measurements: &mut BTreeMap<String, f64>,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let start = Instant::now();
    let result = work();
    measurements.insert(label.into(), start.elapsed().as_secs_f64() * 1000.0);
    result
}

fn snapshot(value: &layout::Layout) -> Value {
    json!({"lines":value.lines,"blocks":value.blocks,"markdown":value.markdown})
}

fn raw_layout(
    graph: &mut Session,
    lines: &[Line],
    width: u32,
    height: u32,
) -> Result<BTreeMap<String, Vec<f32>>> {
    let input = Tensor::from_array((
        [1, lines.len(), 16],
        layout::line_features(lines, width as f32, height as f32),
    ))?;
    let mask = Tensor::from_array(([1, lines.len()], vec![true; lines.len()]))?;
    let values = graph.run(ort::inputs!["feats" => input, "mask" => mask])?;
    values
        .iter()
        .map(|(name, value)| Ok((name.into(), value.try_extract_tensor::<f32>()?.1.to_vec())))
        .collect()
}

#[test]
#[ignore = "local diagnostic: requires ONNX_OCR_MODEL_DIR and ONNX_COMPONENT_REPORT; timings are not performance evidence"]
fn diagnose_component_precision_on_fixed_scan() -> Result<()> {
    let directory = std::env::var("ONNX_OCR_MODEL_DIR")?;
    let report = std::env::var("ONNX_COMPONENT_REPORT")?;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scan.png");
    let pixels = image::open(&fixture)?.into_luma8();
    let mut cpu =
        Engine::load_with_execution(Path::new(&directory), &SessionOptions::cpu(8), false)?;
    let mut ane = Engine::load_with_execution(
        Path::new(&directory),
        &SessionOptions {
            device: crate::execution::Device::Ane,
            ..SessionOptions::cpu(4)
        },
        false,
    )?;
    let mut times = BTreeMap::new();
    let upright = orient(cpu.orientation.as_mut(), &pixels)?;
    let image = &upright.image;
    let (width, height) = image.dimensions();
    let cpu_boxes = timed("cpu_detection", &mut times, || {
        detect_lines(&mut cpu.detector, image, cpu.det_long_side)
    })?;
    let cpu_lines = timed("cpu_recognition", &mut times, || {
        cpu.recognizers.recognize_lines(image, &cpu_boxes)
    })?;
    let cpu_layout = timed("cpu_lines_cpu_layout", &mut times, || {
        layout::assemble(cpu.order.as_mut(), cpu_lines.clone(), width, height)
    })?;
    let ane_same_inputs = timed("cpu_lines_ane_layout", &mut times, || {
        layout::assemble(ane.order.as_mut(), cpu_lines.clone(), width, height)
    })?;
    let cpu_raw = raw_layout(
        cpu.order.as_mut().context("layout model unavailable")?,
        &cpu_lines,
        width,
        height,
    )?;
    let ane_raw = raw_layout(
        ane.order.as_mut().context("layout model unavailable")?,
        &cpu_lines,
        width,
        height,
    )?;
    let n = cpu_lines.len();
    let crossing = cpu_raw["same"]
        .iter()
        .zip(&ane_raw["same"])
        .enumerate()
        .filter(|(_, (a, b))| (**a > 0.0) != (**b > 0.0))
        .map(|(index, (a, b))| json!({"from":index/n,"to":index%n,"cpu":a,"ane":b}))
        .collect::<Vec<_>>();
    let ane_recognition = timed("ane_recognition_cpu_boxes", &mut times, || {
        ane.recognizers.recognize_lines(image, &cpu_boxes)
    })?;
    let recognition_layout = timed("ane_recognition_cpu_layout", &mut times, || {
        layout::assemble(cpu.order.as_mut(), ane_recognition.clone(), width, height)
    })?;
    let mut confidence_only = cpu_lines.clone();
    for (line, candidate) in confidence_only.iter_mut().zip(&ane_recognition) {
        line.confidence = candidate.confidence;
    }
    let confidence_layout = timed("ane_confidence_cpu_layout", &mut times, || {
        layout::assemble(cpu.order.as_mut(), confidence_only, width, height)
    })?;
    let ane_boxes = timed("ane_detection", &mut times, || {
        detect_lines(&mut ane.detector, image, ane.det_long_side)
    })?;
    let detection_lines = timed("cpu_recognition_ane_boxes", &mut times, || {
        cpu.recognizers.recognize_lines(image, &ane_boxes)
    })?;
    let detection_layout = timed("ane_detection_cpu_layout", &mut times, || {
        layout::assemble(cpu.order.as_mut(), detection_lines.clone(), width, height)
    })?;
    let value = json!({
        "fixture":fixture,"model_directory":directory,"runtime":ort::info(),
        "limits":"Causal component ablations on a public fixture. Debug build, single runs including first-use compilation: these timings cannot establish performance or general quality. All output differences are retained.",
        "timings_ms":times,"cpu_boxes":cpu_boxes,"ane_boxes":ane_boxes,
        "cpu_lines":cpu_lines,"ane_recognition_cpu_boxes":ane_recognition,"cpu_recognition_ane_boxes":detection_lines,
        "cpu_lines_cpu_layout":snapshot(&cpu_layout),"cpu_lines_ane_layout":snapshot(&ane_same_inputs),
        "ane_recognition_cpu_layout":snapshot(&recognition_layout),"ane_confidence_cpu_layout":snapshot(&confidence_layout),
        "ane_detection_cpu_layout":snapshot(&detection_layout),
        "raw_layout_on_identical_cpu_lines":{"cpu":cpu_raw,"ane":ane_raw,"same_logit_zero_crossings":crossing},
        "layout_input":{"features":layout::line_features(&cpu_lines,width as f32,height as f32),"mask":vec![true;n],"shape":[1,n,16]},
    });
    std::fs::write(report, serde_json::to_vec_pretty(&value)?)?;
    Ok(())
}
