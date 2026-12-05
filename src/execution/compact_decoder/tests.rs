use std::{fs, path::PathBuf};

use anyhow::ensure;
use ort::{session::SessionInputValue, value::Tensor};
use serde::Deserialize;

use super::*;

#[derive(Deserialize)]
struct Fixture {
    source: PathBuf,
    reference: PathBuf,
    hidden: String,
    cache_pairs: Vec<(String, String)>,
    cases: BTreeMap<String, Vec<Input>>,
}

#[derive(Deserialize)]
struct Input {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    shape: Vec<usize>,
    file: PathBuf,
}

#[test]
#[ignore = "requires an original decoder and compiled compact attention replay fixtures"]
fn compact_decoder_matches_reference_in_both_branches() -> Result<()> {
    let root = PathBuf::from(
        std::env::var_os("ONNX_COMPACT_DECODER_FIXTURE").context("missing replay directory")?,
    );
    let fixture: Fixture = serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    ensure!(
        !fixture.cases.is_empty() && !fixture.cache_pairs.is_empty(),
        "missing decoder cases"
    );
    let original = fs::read(&fixture.source)?;
    let pairs: Vec<_> = fixture
        .cache_pairs
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    assert!(prepare(&original, &fixture.hidden, &pairs[..pairs.len() - 1])?.is_none());
    let candidate =
        prepare(&original, &fixture.hidden, &pairs)?.context("decoder graph ineligible")?;
    let mut expected =
        crate::execution::cpu_session_builder()?.commit_from_file(&fixture.reference)?;
    let mut actual = crate::execution::cpu_session_builder()?.commit_from_memory(&candidate)?;
    for (case, inputs) in fixture.cases {
        let values = inputs
            .into_iter()
            .map(|input| {
                let data = fs::read(root.join(input.file))?;
                let value = match input.kind.as_str() {
                    "float32" => {
                        let array = ndarray::ArrayD::from_shape_vec(
                            input.shape,
                            read(&data, f32::from_le_bytes)?,
                        )?;
                        Tensor::from_array(array)?.into_dyn()
                    }
                    "int64" => Tensor::from_array((input.shape, read(&data, i64::from_le_bytes)?))?
                        .into_dyn(),
                    "bool" => Tensor::from_array((
                        input.shape,
                        data.iter().map(|&v| v != 0).collect::<Vec<_>>(),
                    ))?
                    .into_dyn(),
                    _ => anyhow::bail!("unsupported fixture tensor type"),
                };
                Ok((input.name, value))
            })
            .collect::<Result<Vec<_>>>()?;
        let inputs = || {
            values
                .iter()
                .map(|(name, tensor)| (name.as_str(), SessionInputValue::from(tensor)))
                .collect::<Vec<_>>()
        };
        let expected = expected.run(inputs())?;
        let actual = actual.run(inputs())?;
        assert_eq!(expected.len(), actual.len(), "{case}");
        for (name, tensor) in &expected {
            let (shape, values) = tensor.try_extract_tensor::<f32>()?;
            let (other_shape, other) = actual
                .get(name)
                .context("missing decoder output")?
                .try_extract_tensor::<f32>()?;
            assert_eq!(shape, other_shape, "{case} {name}");
            assert!(
                values
                    .iter()
                    .zip(other)
                    .all(|(left, right)| left.to_bits() == right.to_bits()),
                "{case} {name}"
            );
        }
        println!("{case} exact_outputs={}", expected.len());
    }
    assert_eq!(fs::read(&fixture.source)?, original);
    Ok(())
}

fn read<T, const N: usize>(bytes: &[u8], decode: impl Fn([u8; N]) -> T) -> Result<Vec<T>> {
    let (values, tail) = bytes.as_chunks::<N>();
    ensure!(tail.is_empty(), "truncated fixture tensor");
    Ok(values.iter().copied().map(decode).collect())
}
