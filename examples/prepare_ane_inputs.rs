//! Prepare exact Rust image/tokenizer fixtures outside benchmark timing.
//! These are task input recipes, never model-specific backend transformations.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use image::{DynamicImage, imageops::FilterType};
use mesh_onnx::adapters::resize_rgb;
use mesh_onnx::execution::SessionOptions;
use serde_json::{Value, json};
use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

#[path = "../src/adapters/whisper/audio.rs"]
mod whisper_audio;

const SENTENCES: [&str; 4] = [
    "The quick brown fox jumps over the lazy dog.",
    "A fox leaps over a sleeping dog.",
    "Mesh routes inference to the node serving the model.",
    "The weather forecast predicts rain tomorrow.",
];

#[derive(Parser)]
struct Args {
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "tests/fixtures")]
    fixtures: PathBuf,
    #[arg(long)]
    minilm_dir: Option<PathBuf>,
    /// Optional exact frontend tensor for graph-level speech diagnostics.
    #[arg(long)]
    whisper_audio: Option<PathBuf>,
    #[arg(long, default_value = "input")]
    mobilenet_input_name: String,
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    std::fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

fn mobilenet(image: &DynamicImage) -> Vec<f32> {
    let pixels = resize_rgb(image, 224, 224, FilterType::Triangle);
    let mut tensor = vec![0.0_f32; 3 * 224 * 224];
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    for (index, pixel) in pixels.pixels().enumerate() {
        for channel in 0..3 {
            tensor[channel * 224 * 224 + index] =
                (f32::from(pixel[channel]) / 255.0 - mean[channel]) / std[channel];
        }
    }
    tensor
}

fn minilm_inputs(root: &Path, out: &Path) -> Result<Vec<Value>> {
    let tokenizer_path = root.join("tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|error| anyhow::anyhow!("load MiniLM tokenizer: {error}"))?;
    let model_path = root.join("onnx/model.onnx");
    // CPU metadata only: use the export's actual input contract, not an assumed subset.
    let graph = SessionOptions::cpu(1).load(&model_path)?;
    let names = graph
        .inputs()
        .iter()
        .map(|input| input.name().to_owned())
        .collect::<BTreeSet<_>>();
    ensure!(
        names.contains("input_ids") && names.contains("attention_mask"),
        "MiniLM export lacks required token inputs"
    );
    ensure!(
        names.iter().all(|name| matches!(
            name.as_str(),
            "input_ids" | "attention_mask" | "token_type_ids"
        )),
        "MiniLM export has an unhandled input"
    );
    let config: Value = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
    let pad_id = config["pad_token_id"]
        .as_u64()
        .context("MiniLM config has no pad_token_id")?;
    let pad_id = u32::try_from(pad_id).context("MiniLM pad ID is too large")?;
    let pad_token = tokenizer
        .id_to_token(pad_id)
        .context("MiniLM pad token is absent from vocabulary")?;
    let mut records = Vec::new();
    for batch in [1usize, 4] {
        for length in [32usize, 128] {
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: length,
                    ..Default::default()
                }))
                .map_err(|error| anyhow::anyhow!("configure MiniLM truncation: {error}"))?;
            tokenizer.with_padding(Some(PaddingParams {
                strategy: PaddingStrategy::Fixed(length),
                direction: PaddingDirection::Right,
                pad_to_multiple_of: None,
                pad_id,
                pad_type_id: 0,
                pad_token: pad_token.clone(),
            }));
            let encoded = tokenizer
                .encode_batch(SENTENCES[..batch].to_vec(), true)
                .map_err(|error| anyhow::anyhow!("tokenize MiniLM cases: {error}"))?;
            ensure!(
                encoded.iter().all(|encoding| encoding.len() == length),
                "MiniLM token length differs from registered case"
            );
            let mut inputs = Vec::new();
            for name in &names {
                let data = encoded
                    .iter()
                    .flat_map(|encoding| match name.as_str() {
                        "input_ids" => encoding.get_ids(),
                        "attention_mask" => encoding.get_attention_mask(),
                        "token_type_ids" => encoding.get_type_ids(),
                        _ => unreachable!("input contract validated above"),
                    })
                    .map(|&value| i64::from(value))
                    .collect::<Vec<_>>();
                inputs
                    .push(json!({"name":name,"dtype":"int64","shape":[batch,length],"data":data}));
            }
            let case = format!("minilm-b{batch}-s{length}");
            let path = out.join(format!("{case}.json"));
            let metadata = json!({"case":case,"tokenizer":tokenizer_path,"model":model_path,
                "sentences":&SENTENCES[..batch],"special_tokens":true,"padding":"right/fixed",
                "pad_id":pad_id,"pad_token":pad_token,"truncation_length":length,
                "preparation":"tokenizers Rust publisher vocabulary/config; no backend-specific changes"});
            write_json(
                &path,
                &json!({"schema":"mesh-onnx.graph-inputs.v1","inputs":inputs,"metadata":metadata}),
            )?;
            records.push(
                json!({"case":case,"tensor_input":path,"batch":batch,"sequence_length":length}),
            );
        }
    }
    Ok(records)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.mobilenet_input_name.is_empty(),
        "MobileNet input name is empty"
    );
    if args.out.exists() {
        bail!("preparation requires a fresh output directory");
    }
    std::fs::create_dir_all(&args.out)?;
    let image_dir = args.out.join("images");
    let tensor_dir = args.out.join("tensors");
    std::fs::create_dir(&image_dir)?;
    std::fs::create_dir(&tensor_dir)?;
    let scan_path = args.fixtures.join("scan.png");
    let math_path = args.fixtures.join("math.png");
    let scan = image::open(&scan_path).context("decode scan fixture")?;
    let math = image::open(&math_path).context("decode math fixture")?;
    let cases = [
        ("scan", scan.clone()),
        ("math", math),
        (
            "scan-75pct",
            scan.resize_exact(
                scan.width() * 3 / 4,
                scan.height() * 3 / 4,
                FilterType::Triangle,
            ),
        ),
        (
            "scan-125pct",
            scan.resize_exact(
                scan.width() * 5 / 4,
                scan.height() * 5 / 4,
                FilterType::Triangle,
            ),
        ),
        ("scan-90deg", scan.rotate90()),
        ("scan-180deg", scan.rotate180()),
    ];
    let mut images = Vec::new();
    let mut mobilenet_cases = Vec::new();
    for (name, image) in cases {
        let image_path = image_dir.join(format!("{name}.png"));
        let rgb_path = image_dir.join(format!("{name}.rgb8"));
        image.save(&image_path)?;
        std::fs::write(&rgb_path, image.to_rgb8().into_raw())?;
        images.push(json!({"case":name,"image":image_path,"raw_pixels":rgb_path,
            "pixel_layout":"RGB8 row-major","width":image.width(),"height":image.height()}));
        if matches!(name, "scan" | "math" | "scan-75pct") {
            let path = tensor_dir.join(format!("mobilenet-{name}.json"));
            let metadata = json!({"case":format!("mobilenet-{name}"),"source_image":image_path,
                "source_rgb8":rgb_path,"normalization_mean":[0.485,0.456,0.406],"normalization_std":[0.229,0.224,0.225],
                "preparation":"Rust image RGB8, direct Triangle resize to 224x224, NCHW, f32 pixel/255 then (pixel-mean)/std; no crop; protocol v1"});
            write_json(
                &path,
                &json!({"schema":"mesh-onnx.graph-inputs.v1","inputs":[
                {"name":args.mobilenet_input_name,"dtype":"float32","shape":[1,3,224,224],"data":mobilenet(&image)}
            ],"metadata":metadata}),
            )?;
            mobilenet_cases.push(json!({"case":format!("mobilenet-{name}"),"tensor_input":path}));
        }
    }
    let minilm_cases = if let Some(root) = &args.minilm_dir {
        minilm_inputs(root, &tensor_dir)?
    } else {
        Vec::new()
    };
    let whisper_encoder = if let Some(path) = &args.whisper_audio {
        let samples = whisper_audio::decode_wav(&std::fs::read(path)?)?;
        let values = whisper_audio::log_mel_with_threads(
            &samples,
            &std::sync::atomic::AtomicBool::new(false),
            1,
        )?;
        let target = tensor_dir.join("whisper-encoder.json");
        write_json(
            &target,
            &json!({
                "schema":"mesh-onnx.graph-inputs.v1",
                "inputs":[{"name":"input_features","dtype":"float32","shape":[1,whisper_audio::MELS,whisper_audio::FRAMES],"data":values}],
                "metadata":{"source_audio":path,"frontend_source":"src/adapters/whisper/audio.rs","case":"speech-encoder-diagnostic","limits":"Exact native frontend tensor; graph-only diagnostics do not replace complete transcription."}
            }),
        )?;
        Some(target)
    } else {
        None
    };
    write_json(
        &args.out.join("preparation.json"),
        &json!({
            "schema":"mesh-onnx.zero-touch-preparation.v1","source_images":[scan_path,math_path],
            "images":images,"mobilenet":mobilenet_cases,"minilm":minilm_cases,
            "whisper_encoder":whisper_encoder,
            "limits":"Preparation is outside graph timing. Run scripts/prepare_zero_touch_inputs.py to bind generated bytes/tensors. Graph timing excludes task preprocessing/postprocessing; complete-task timing remains separate.",
        }),
    )?;
    Ok(())
}
