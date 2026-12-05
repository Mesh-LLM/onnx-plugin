//! Store derived FP16 and per-output-channel INT8 constants for device blocks.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use half::f16;

use super::super::{
    blob_record, count,
    mil::{Flat, Op},
};
use super::{Writer, half_shape, tensor};

const HALF: u32 = 1;
const INT8: u32 = 4;
const ORIGINAL: &str = "@model_path/weights/weight.bin";

pub(super) struct Blob {
    file: BufWriter<File>,
    records: u32,
    reference: String,
}

#[derive(Clone, Copy)]
struct Int8Row {
    input_scale: f32,
    stored_scale: f16,
    zero_point: i8,
    lowest: i8,
}

impl Int8Row {
    fn encode(self, weight: f32) -> i8 {
        ((weight / self.input_scale).round_ties_even() + f32::from(self.zero_point))
            .clamp(f32::from(self.lowest), 127.0) as i8
    }

    fn squared_error(self, weights: &[f32]) -> f32 {
        let scale = self.stored_scale.to_f32();
        weights
            .iter()
            .map(|&weight| {
                let index = f32::from(self.encode(weight)) - f32::from(self.zero_point);
                let rounded = f16::from_f32(index * scale).to_f32();
                (weight - rounded).powi(2)
            })
            .sum()
    }

    fn choose(weights: &[f32]) -> (Self, f32, f32) {
        let (low, high) = weights
            .iter()
            .fold((0.0f32, 0.0f32), |(low, high), &weight| {
                (low.min(weight), high.max(weight))
            });
        let symmetric_scale = (low.abs().max(high) / 127.0).max(1e-8);
        let mut selected = Self {
            input_scale: symmetric_scale,
            stored_scale: f16::from_f32(symmetric_scale),
            zero_point: 0,
            lowest: -127,
        };
        let baseline_error = selected.squared_error(weights);
        let mut selected_error = baseline_error;
        // Include zero in the range, then select the lowest FP16 reconstruction
        // error. Keep the symmetric encoding for rows where clipping or shifting
        // would increase distortion.
        for fraction in [1.0, 0.99, 0.98, 0.96, 0.93, 0.90] {
            let scale = f16::from_f32((high - low) * fraction / 255.0);
            let input_scale = scale.to_f32();
            if input_scale == 0.0 {
                continue;
            }
            let zero_point = (-128.0 - low * fraction / input_scale)
                .round_ties_even()
                .clamp(-128.0, 127.0) as i8;
            let candidate = Self {
                input_scale,
                stored_scale: scale,
                zero_point,
                lowest: -128,
            };
            let error = candidate.squared_error(weights);
            if error < selected_error {
                selected = candidate;
                selected_error = error;
            }
        }
        (selected, baseline_error, selected_error)
    }
}

impl Blob {
    pub fn new(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .context("invalid compiled weight file name")?;
        ensure!(
            name.bytes()
                .all(|ch| ch.is_ascii_alphanumeric() || b"-_.".contains(&ch)),
            "invalid compiled weight file name"
        );
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(&[0; 64])?;
        Ok(Self {
            file,
            records: 0,
            reference: format!("@model_path/weights/{name}"),
        })
    }

    pub fn int8_rows<'a>(
        &mut self,
        writer: &mut Writer,
        shape: [usize; 2],
        row: impl Fn(usize) -> Result<&'a [f32]>,
    ) -> Result<String> {
        let [rows, columns] = shape;
        let bytes = count(&shape)?;
        ensure!(rows > 0 && columns > 0, "empty matrix for INT8 packing");
        let mut quantized = Vec::with_capacity(bytes);
        let mut scales = Vec::with_capacity(rows);
        let mut zero_points = Vec::with_capacity(rows);
        let mut rounded = Vec::with_capacity(columns);
        let mut symmetric_error = 0.0;
        let mut stored_error = 0.0;
        for index in 0..rows {
            let values = row(index)?;
            ensure!(values.len() == columns, "unexpected matrix row width");
            rounded.clear();
            for &value in values {
                let weight = f16::from_f32(value).to_f32();
                ensure!(weight.is_finite(), "nonfinite matrix for INT8 packing");
                rounded.push(weight);
            }
            let (encoding, before, after) = Int8Row::choose(&rounded);
            symmetric_error += f64::from(before);
            stored_error += f64::from(after);
            scales.push(encoding.stored_scale.to_f32());
            zero_points.push(encoding.zero_point as u8);
            quantized.extend(rounded.iter().map(|&weight| encoding.encode(weight) as u8));
        }
        tracing::debug!(target: "mesh_onnx::device_block", ?shape, symmetric_error, stored_error,
                        "decoder weight reconstruction");
        let quant = blob_record(&mut self.file, INT8, bytes)?;
        self.file.write_all(&quantized)?;
        self.records += 1;
        let scale = self.half_record(&[rows], scales.into_iter())?;
        let zero = blob_record(&mut self.file, INT8, rows)?;
        self.file.write_all(&zero_points)?;
        self.records += 1;
        let data = self.literal("int8", &shape, quant);
        let scales = self.literal("fp16", &[rows], scale);
        let zeros = self.literal("int8", &[rows], zero);
        let name = writer.name();
        let ty = tensor("fp16", &shape);
        writer.line(&format!("{ty} {name} = constexpr_affine_dequantize()[axis = int32(0), name = string(\"{name}\"), quantized_data = {data}, scale = {scales}, zero_point = {zeros}];"));
        Ok(name)
    }

    fn half_record(
        &mut self,
        shape: &[usize],
        values: impl ExactSizeIterator<Item = f32>,
    ) -> Result<u64> {
        ensure!(values.len() == count(shape)?, "wrong packed weight count");
        let bytes = values
            .len()
            .checked_mul(2)
            .context("oversized packed weight")?;
        let offset = blob_record(&mut self.file, HALF, bytes)?;
        for value in values {
            let value = f16::from_f32(value);
            ensure!(value.is_finite(), "nonfinite packed weight");
            self.file.write_all(&value.to_bits().to_le_bytes())?;
        }
        self.records += 1;
        Ok(offset)
    }

    pub fn half(
        &mut self,
        writer: &mut Writer,
        shape: &[usize],
        values: impl ExactSizeIterator<Item = f32>,
    ) -> Result<String> {
        let offset = self.half_record(shape, values)?;
        Ok(writer.literal(&tensor("fp16", shape), &self.literal("fp16", shape, offset)))
    }

    pub fn ids(&mut self, writer: &mut Writer, rows: usize) -> Result<String> {
        self.half(writer, &[1, rows], (0..rows).map(|id| id as f32))
    }

    fn literal(&self, kind: &str, shape: &[usize], offset: u64) -> String {
        let ty = tensor(kind, shape);
        format!(
            "{ty}(BLOBFILE(path = string(\"{}\"), offset = uint64({offset})))",
            self.reference
        )
    }

    pub fn finish(mut self) -> Result<()> {
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&self.records.to_le_bytes())?;
        self.file.write_all(&2u32.to_le_bytes())?;
        self.file.flush()?;
        Ok(())
    }
}

/// Pack immutable expanded linear matrices whose other consumers agree on the
/// weight layout. Bind them once before unrolling the original decoder body.
pub(super) fn pack_expanded<'a>(
    flat: &Flat<'a>,
    columns: usize,
    original: &Path,
    destination: &Path,
    writer: &mut Writer,
    shared: &mut BTreeMap<&'a str, String>,
) -> Result<usize> {
    let mut eligible = BTreeSet::new();
    let mut other = flat.outputs.iter().copied().collect::<BTreeSet<_>>();
    for op in &flat.ops {
        if op.kind == "linear" {
            eligible.insert(op.input("weight")?);
            other.extend(op.operands_except("weight"));
        } else {
            other.extend(op.operands());
        }
    }
    let mut packed = 0;
    let mut blob = Blob::new(destination)?;
    for op in &flat.ops {
        if op.kind != "const" || !eligible.contains(op.name) || other.contains(op.name) {
            continue;
        }
        let Ok(shape) = half_shape(op.ty) else {
            continue;
        };
        let [rows, width] = shape.as_slice() else {
            continue;
        };
        let shape = [*rows, *width];
        if !((*rows == columns && *width > columns) || (*width == columns && *rows > columns)) {
            continue;
        }
        let matrix = read_matrix(op, shape, original)
            .with_context(|| format!("read decoder weight {}", op.name))?;
        let name = blob.int8_rows(writer, shape, |index| {
            matrix
                .get(index * width..(index + 1) * width)
                .context("missing decoder matrix row")
        })?;
        ensure!(
            shared.insert(op.name, name).is_none(),
            "duplicate packed decoder weight"
        );
        packed += 1;
    }
    blob.finish()?;
    Ok(packed)
}

fn read_matrix(op: &Op<'_>, shape: [usize; 2], original: &Path) -> Result<Vec<f32>> {
    let (_, value) = op
        .line
        .split_once(", val = ")
        .context("missing decoder weight value")?;
    let value = value
        .strip_prefix(&format!("{}(", op.ty))
        .and_then(|value| value.strip_suffix(")];"))
        .context("unexpected decoder weight type")?;
    let elements = count(&shape)?;
    if let Some(offset) = value
        .strip_prefix(&format!(
            "BLOBFILE(path = string(\"{ORIGINAL}\"), offset = uint64("
        ))
        .and_then(|value| value.strip_suffix("))"))
    {
        return read_half_record(original, offset.parse()?, elements);
    }
    ensure!(
        value.starts_with('[') && value.ends_with(']'),
        "unsupported decoder weight storage"
    );
    let mut matrix = Vec::with_capacity(elements);
    for value in value
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '[' | ']' | ','))
        .filter(|value| !value.is_empty())
    {
        ensure!(matrix.len() < elements, "too many decoder matrix elements");
        matrix.push(parse_half(value)?);
    }
    ensure!(matrix.len() == elements, "incomplete decoder matrix");
    Ok(matrix)
}

fn read_half_record(path: &Path, offset: u64, elements: usize) -> Result<Vec<f32>> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut header = [0; 64];
    file.read_exact(&mut header)?;
    let marker = u32::from_le_bytes(header[0..4].try_into()?);
    let kind = u32::from_le_bytes(header[4..8].try_into()?);
    let length = u64::from_le_bytes(header[8..16].try_into()?);
    let data = u64::from_le_bytes(header[16..24].try_into()?);
    let bytes = elements
        .checked_mul(2)
        .context("oversized decoder weight record")?;
    ensure!(
        marker == 0xdead_beef
            && kind == HALF
            && length == u64::try_from(bytes)?
            && data
                >= offset
                    .checked_add(64)
                    .context("invalid decoder weight offset")?,
        "invalid FP16 decoder weight record"
    );
    ensure!(
        data.checked_add(length)
            .is_some_and(|end| file.metadata().is_ok_and(|stat| end <= stat.len())),
        "truncated decoder weight file"
    );
    let mut values = vec![0; bytes];
    file.seek(SeekFrom::Start(data))?;
    file.read_exact(&mut values)?;
    Ok(values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&word| f16::from_bits(u16::from_le_bytes(word)).to_f32())
        .collect())
}

fn parse_half(value: &str) -> Result<f32> {
    let unsigned = value.trim_start_matches(['-', '+']);
    let number = if let Some(hex) = unsigned.strip_prefix("0x") {
        let (mantissa, exponent) = hex
            .split_once('p')
            .context("missing hexadecimal weight exponent")?;
        let (leading, fractional) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let scale = i32::try_from(fractional.len())?
            .checked_mul(4)
            .context("oversized hexadecimal decoder weight")?;
        let power = exponent
            .parse::<i32>()?
            .checked_sub(scale)
            .context("invalid hexadecimal weight exponent")?;
        let significand =
            leading
                .bytes()
                .chain(fractional.bytes())
                .try_fold(0u32, |value, digit| {
                    let digit = (digit as char)
                        .to_digit(16)
                        .context("invalid hexadecimal decoder weight")?;
                    value
                        .checked_mul(16)
                        .and_then(|value| value.checked_add(digit))
                        .context("oversized hexadecimal decoder weight")
                })?;
        let number = (significand as f32) * 2.0f32.powi(power);
        if value.starts_with('-') {
            -number
        } else {
            number
        }
    } else {
        value.parse::<f32>()?
    };
    ensure!(number.is_finite(), "nonfinite decoder weight");
    Ok(number)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_encoding_improves_an_asymmetric_row() {
        let weights = [-9.0, -2.375, -1.25, 0.0, 0.125, 0.5, 0.75, 1.125];
        let (encoding, before, after) = Int8Row::choose(&weights);
        assert!(after < before);
        assert_ne!(encoding.zero_point, 0);
        assert_eq!(encoding.encode(0.0), encoding.zero_point);
        assert_eq!(encoding.squared_error(&weights), after);

        let (zero, before, after) = Int8Row::choose(&[0.0, 0.0]);
        assert_eq!((before, after), (0.0, 0.0));
        assert_eq!(zero.encode(0.0), 0);
    }

    #[test]
    fn exported_hexadecimal_half_constants_keep_their_value() -> Result<()> {
        for (value, expected) in [
            ("0x1.8p+1", 3.0),
            ("-0x1.4p-2", -0.3125),
            ("0x1p-24", 2.0f32.powi(-24)),
            ("-0x0p+0", -0.0),
        ] {
            assert_eq!(parse_half(value)?.to_bits(), expected.to_bits());
        }
        assert!(parse_half("0x1p+9000").is_err());
        assert!(parse_half("0xz.p+1").is_err());
        Ok(())
    }
}
