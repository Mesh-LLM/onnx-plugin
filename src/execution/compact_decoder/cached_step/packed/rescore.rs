use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use onnx_protobuf::ModelProto;
use protobuf::Message;

use super::{
    blob_record, body,
    mil::{Op, Writer, half_shape, tensor},
};
use crate::execution::precision;

pub(super) struct Projection<'a> {
    hidden: &'a str,
    channels: usize,
    vocabulary: usize,
    record: u64,
}

pub(super) struct Choices<'a> {
    pub table: &'a str,
    pub scores: &'a str,
    pub allowed: &'a str,
    pub ids: &'a str,
    pub leading: &'a str,
    pub best: &'a str,
    pub negative_inf: &'a str,
    pub capture_gap: bool,
}

pub(super) fn tied_projection<'a>(
    body: &body::Body,
    ops: &[Op<'a>],
    score: &str,
) -> Result<&'a str> {
    let model = ModelProto::parse_from_bytes(&body.onnx)?;
    let graph = model
        .graph
        .as_ref()
        .context("missing original projection graph")?;
    let branch = graph
        .node
        .iter()
        .find(|node| node.output.iter().any(|name| name == score))
        .context("missing original vocabulary projection")?;
    let [_, matrix] = branch.input.as_slice() else {
        anyhow::bail!("unexpected original projection operands");
    };
    ensure!(
        branch.op_type == "MatMul",
        "vocabulary projection is not a matrix product"
    );
    let transpose = graph
        .node
        .iter()
        .find(|node| node.output.as_slice() == [matrix.as_str()])
        .context("missing original vocabulary transpose")?;
    let [table] = transpose.input.as_slice() else {
        anyhow::bail!("unexpected transpose operands");
    };
    ensure!(
        transpose.op_type == "Transpose"
            && (transpose.attribute.is_empty()
                || matches!(transpose.attribute.as_slice(), [perm] if perm.name == "perm" && perm.ints == [1, 0])),
        "unexpected vocabulary transpose"
    );
    let table = graph
        .initializer
        .iter()
        .find(|weight| weight.name == *table)
        .context("vocabulary projection has no frozen weights")?;
    let rows = precision::float_values(table).map_err(anyhow::Error::msg)?;
    let channels = body.token_table.columns;
    let vocabulary = body.vocabulary;
    ensure!(
        table.dims == [i64::try_from(vocabulary)?, i64::try_from(channels)?]
            && rows == body.token_table.values,
        "projection rows differ from the original token table"
    );

    let op = ops
        .iter()
        .find(|op| op.name == score)
        .context("missing exported vocabulary projection")?;
    let hidden = op.input("x")?;
    let find = |name| {
        ops.iter()
            .find(|op| op.name == name)
            .context("missing projection tensor")
    };
    ensure!(
        op.kind == "matmul"
            && half_shape(op.ty)? == [1, 1, vocabulary]
            && half_shape(find(hidden)?.ty)? == [1, 1, channels]
            && half_shape(find(op.input("y")?)?.ty)? == [channels, vocabulary]
            && ["transpose_x", "transpose_y"].into_iter().all(|key| op
                .input(key)
                .ok()
                .and_then(|flag| find(flag).ok())
                .is_some_and(
                    |flag| flag.kind == "const" && flag.line.contains("val = bool(false)")
                )),
        "incompatible exported vocabulary projection"
    );
    Ok(hidden)
}

impl<'a> Projection<'a> {
    pub(super) fn new(
        body: &body::Body,
        ops: &[Op<'a>],
        score: &str,
        weights: &Path,
    ) -> Result<Self> {
        let hidden = tied_projection(body, ops, score)?;
        let channels = body.token_table.columns;
        let vocabulary = body.vocabulary;
        let rows = &body.token_table.values;
        let mut file = BufWriter::new(File::create(weights.join("projection.bin"))?);
        file.write_all(&1u32.to_le_bytes())?;
        file.write_all(&2u32.to_le_bytes())?;
        file.write_all(&[0; 56])?;
        let bytes = rows
            .len()
            .checked_mul(size_of::<f32>())
            .context("vocabulary table too large")?;
        let record = blob_record(&mut file, 2, bytes)?;
        for &value in rows {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        Ok(Self {
            hidden,
            channels,
            vocabulary,
            record,
        })
    }

    pub(super) fn literal(&self, writer: &mut Writer) -> String {
        let kind = tensor("fp32", &[self.vocabulary, self.channels]);
        writer.literal(&kind, &format!("{kind}(BLOBFILE(path = string(\"@model_path/weights/projection.bin\"), offset = uint64({})))", self.record))
    }

    pub(super) fn pick(
        &self,
        writer: &mut Writer,
        choice: Choices<'_>,
    ) -> Result<(String, Option<String>)> {
        let [vocab, channels] = [self.vocabulary, self.channels];
        let zero = writer.integer(0);
        let minus_one = writer.integer(-1);
        let vocab_axis = writer.vector(&[-1]);
        let row_axis = writer.vector(&[1]);
        let scalar_shape = writer.vector(&[1]);
        let hidden_shape = writer.vector(&[1, i32::try_from(channels)?]);
        let yes = writer.bool(true);
        let no = writer.bool(false);
        let f32_type = writer.literal("string", "string(\"fp32\")");
        let vocab_bool = tensor("bool", &[1, 1, vocab]);
        let vocab_half = tensor("fp16", &[1, 1, vocab]);
        let vocab_int = tensor("int32", &[1, 1, vocab]);
        let one_int = tensor("int32", &[1]);
        let one_bool = tensor("bool", &[1]);
        let other = writer.emit(
            &vocab_bool,
            "not_equal",
            &[("x", choice.ids), ("y", choice.leading)],
        );
        let runner_pool = writer.emit(
            &vocab_bool,
            "logical_and",
            &[("x", &other), ("y", choice.allowed)],
        );
        let remaining = writer.emit(
            &vocab_half,
            "select",
            &[
                ("cond", &runner_pool),
                ("a", choice.scores),
                ("b", choice.negative_inf),
            ],
        );
        let second = writer.emit(
            &tensor("fp16", &[1, 1, 1]),
            "reduce_max",
            &[
                ("axes", &vocab_axis),
                ("keep_dims", &yes),
                ("x", &remaining),
            ],
        );
        let equal = writer.emit(
            &vocab_bool,
            "equal",
            &[("x", choice.scores), ("y", &second)],
        );
        let candidates = writer.emit(
            &vocab_bool,
            "logical_and",
            &[("x", &equal), ("y", &runner_pool)],
        );
        let ids = writer.emit(
            &vocab_int,
            "select",
            &[("cond", &candidates), ("a", choice.ids), ("b", &minus_one)],
        );
        let id = writer.emit(
            &tensor("int32", &[1, 1]),
            "reduce_max",
            &[("axes", &vocab_axis), ("keep_dims", &no), ("x", &ids)],
        );
        let runner = writer.reshape(&id, "int32", &[1], &scalar_shape);

        let half = writer.reshape(self.hidden, "fp16", &[1, channels], &hidden_shape);
        let row_type = tensor("fp32", &[1, channels]);
        let hidden = writer.cast(&half, &row_type, &f32_type);
        let score = |writer: &mut Writer, token: &str| {
            let safe = writer.emit(&one_int, "maximum", &[("x", token), ("y", &zero)]);
            let row = writer.emit(
                &row_type,
                "gather",
                &[
                    ("axis", &zero),
                    ("batch_dims", &zero),
                    ("indices", &safe),
                    ("validate_indices", &yes),
                    ("x", choice.table),
                ],
            );
            let products = writer.emit(&row_type, "mul", &[("x", &row), ("y", &hidden)]);
            writer.emit(
                &tensor("fp32", &[1]),
                "reduce_sum",
                &[("axes", &row_axis), ("keep_dims", &no), ("x", &products)],
            )
        };
        let leading_score = score(writer, choice.leading);
        let runner_score = score(writer, &runner);
        let valid = writer.emit(&one_bool, "greater_equal", &[("x", &runner), ("y", &zero)]);
        let better = writer.emit(
            &one_bool,
            "greater",
            &[("x", &runner_score), ("y", &leading_score)],
        );
        let keep = writer.emit(&one_bool, "logical_and", &[("x", &valid), ("y", &better)]);
        let token = writer.emit(
            &one_int,
            "select",
            &[("cond", &keep), ("a", &runner), ("b", choice.leading)],
        );
        let gap = choice.capture_gap.then(|| {
            let gap = writer.emit(
                &tensor("fp16", &[1, 1, 1]),
                "sub",
                &[("x", choice.best), ("y", &second)],
            );
            writer.reshape(&gap, "fp16", &[1], &scalar_shape)
        });
        Ok((token, gap))
    }
}
