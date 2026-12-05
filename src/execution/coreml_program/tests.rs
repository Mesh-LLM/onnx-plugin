use super::*;

fn value(name: &str, dtype: i32, size: u64) -> NamedValue {
    use bindings::wire::{ConstantDimension, Dimension};
    NamedValue {
        name: name.into(),
        type_: MessageField::some(ValueType {
            tensor_type: MessageField::some(TensorType {
                data_type: dtype,
                rank: 1,
                dimensions: vec![Dimension {
                    constant: MessageField::some(ConstantDimension {
                        size,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn unary(kind: &str, source: &str, target: NamedValue) -> Operation {
    let mut op = Operation {
        kind: kind.into(),
        outputs: vec![target],
        ..Default::default()
    };
    set_input(&mut op, "x", source);
    op
}

#[test]
fn cast_cleanup_preserves_public_values_and_rejects_shape_changes() {
    let inputs = [value("input", HALF, 8)];
    let mut block = Block {
        outputs: vec![
            "float".into(),
            "public_half".into(),
            "result".into(),
            "bad_shape".into(),
        ],
        operations: vec![
            unary("cast", "input", value("float", FLOAT, 8)),
            unary("cast", "float", value("private_half", HALF, 8)),
            unary("cast", "float", value("public_half", HALF, 8)),
            unary("cast", "float", value("bad_shape", HALF, 9)),
            unary("identity", "private_half", value("result", HALF, 8)),
        ],
        ..Default::default()
    };
    assert_eq!(remove_cast_roundtrips(&mut block, &inputs), 1);
    assert_eq!(block.operations.len(), 4);
    assert_eq!(input(&block.operations[3], "x"), Some("input"));
    assert_eq!(input(&block.operations[1], "x"), Some("float"));
    assert_eq!(
        block.outputs,
        ["float", "public_half", "result", "bad_shape"]
    );
}

#[test]
fn parcel_keeps_opaque_public_description_and_unknown_metadata() -> Result<()> {
    let mut model = Model {
        specification_version: 9,
        description: vec![0xc8, 0x06, 0x07],
        ..Default::default()
    };
    model
        .special_fields
        .mut_unknown_fields()
        .add_length_delimited(6, b"publisher metadata".to_vec());
    let roundtrip = Model::parse_from_bytes(&model.write_to_bytes()?)?;
    assert_eq!(roundtrip.description, model.description);
    assert_eq!(
        roundtrip.special_fields.unknown_fields(),
        model.special_fields.unknown_fields()
    );
    Ok(())
}
