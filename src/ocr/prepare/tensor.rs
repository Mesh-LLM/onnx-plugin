use anyhow::{Result, ensure};
use half::f16;
use onnx_protobuf::TensorProto;

pub(super) const FLOAT: i32 = 1;
pub(super) const FLOAT16: i32 = 10;

pub(super) fn convert(tensor: &mut TensorProto) -> Result<()> {
    if tensor.data_type != FLOAT {
        return Ok(());
    }
    ensure!(
        tensor.external_data.is_empty() && tensor.segment.is_none(),
        "Indra ANE preparation requires embedded, unsegmented tensors"
    );
    let count = tensor
        .dims
        .iter()
        .try_fold(1usize, |count, &dim| {
            count.checked_mul(usize::try_from(dim).ok()?)
        })
        .ok_or_else(|| anyhow::anyhow!("invalid ONNX tensor dimensions"))?;
    let values = if tensor.raw_data.is_empty() {
        std::mem::take(&mut tensor.float_data)
    } else {
        ensure!(
            tensor.float_data.is_empty() && tensor.raw_data.len().is_multiple_of(4),
            "invalid float32 tensor storage"
        );
        tensor
            .raw_data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect()
    };
    ensure!(
        values.len() == count,
        "ONNX tensor storage does not match dimensions"
    );
    tensor.raw_data = values
        .into_iter()
        .flat_map(|value| {
            let value = if value.is_finite() {
                value.clamp(-65504.0, 65504.0)
            } else {
                value
            };
            f16::from_f32(value).to_bits().to_le_bytes()
        })
        .collect();
    tensor.data_type = FLOAT16;
    Ok(())
}

pub(super) fn scalar(name: String, value: f32) -> TensorProto {
    TensorProto {
        name,
        data_type: FLOAT,
        float_data: vec![value],
        ..TensorProto::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn float16_storage_preserves_shape_and_rejects_truncated_data() {
        let mut value = TensorProto {
            dims: vec![2],
            data_type: FLOAT,
            raw_data: [1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat(),
            ..TensorProto::default()
        };
        convert(&mut value).unwrap();
        assert_eq!(value.data_type, FLOAT16);
        assert_eq!(value.dims, [2]);
        assert_eq!(
            value.raw_data,
            [
                f16::from_f32(1.5).to_bits().to_le_bytes(),
                f16::from_f32(-2.0).to_bits().to_le_bytes()
            ]
            .concat()
        );
        let mut bad = TensorProto {
            data_type: FLOAT,
            raw_data: vec![0, 1, 2],
            ..TensorProto::default()
        };
        assert!(convert(&mut bad).is_err());
    }
}
