//! Local rewrites for the flat MLProgram partitions exported by ONNX Runtime.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context, Result, ensure};
use half::f16;
use protobuf::{Message, MessageField};
use serde::Serialize;

mod compile;
pub use compile::compile_package;
pub(super) use compile::{ORT_COMPILED, ORT_MODEL, only_ort_partition};
pub mod cpu;

#[cfg(test)]
mod tests;

#[allow(renamed_and_removed_lints)]
mod bindings {
    include!(concat!(env!("OUT_DIR"), "/coreml_program/mod.rs"));
}
use bindings::wire::{
    Argument, Binding, Block, Bytes, Floats, ImmediateValue, Model, NamedValue, Operation, Strings,
    TensorType, TensorValue, Value, ValueType, binding, tensor_value,
};

const STRING: i32 = 2;
const HALF: i32 = 10;
const FLOAT: i32 = 11;

#[derive(Debug, Default, Serialize)]
pub struct RewriteCounts {
    pub normalization: usize,
    pub gelu: usize,
    pub scalar_division: usize,
    pub redundant_cast: usize,
}

/// Rewrite a single, flat, stateless Core ML 8 program exported for a guarded ONNX variant.
/// `epsilons` binds private normalization outputs to the original FP32 epsilon.
pub fn lower(
    source: &[u8],
    epsilons: &BTreeMap<String, f32>,
    input_scale: f32,
) -> Result<(Vec<u8>, RewriteCounts)> {
    ensure!(!epsilons.is_empty(), "no normalization sites registered");
    ensure!(
        input_scale.is_finite()
            && input_scale > 1.0
            && f16::from_f32(input_scale).to_f32() == input_scale
    );
    let mut model = Model::parse_from_bytes(source)?;
    ensure!(
        model.specification_version == 9 && !model.description.is_empty(),
        "unsupported Core ML specification"
    );
    let program = model
        .ml_program
        .as_mut()
        .context("model has no MLProgram")?;
    ensure!(
        program.functions.len() == 1,
        "expected one stateless function"
    );
    let function = program
        .functions
        .get_mut("main")
        .context("missing main function")?;
    ensure!(
        function.opset == "CoreML8" && function.block_specializations.len() == 1,
        "unsupported MIL specialization"
    );
    let block = function
        .block_specializations
        .get_mut(&function.opset)
        .context("missing MIL block")?;
    let mut names = Names::new(&function.inputs, block)?;
    let counts = RewriteCounts {
        normalization: restore_normalizations(block, &mut names, epsilons, input_scale)?,
        ..Default::default()
    };
    let mut counts = counts;
    (counts.gelu, counts.scalar_division) = fuse_scalar_paths(block, &mut names);
    counts.redundant_cast = remove_cast_roundtrips(block, &function.inputs);
    Names::new(&function.inputs, block)?;
    Ok((model.write_to_bytes()?, counts))
}

struct Names {
    used: HashSet<String>,
    next: usize,
}

impl Names {
    fn new(inputs: &[NamedValue], block: &Block) -> Result<Self> {
        ensure!(
            block.inputs.is_empty(),
            "block-local inputs are unsupported"
        );
        let mut used = HashSet::new();
        for input in inputs {
            ensure!(
                !input.name.is_empty() && used.insert(input.name.clone()),
                "invalid MIL input"
            );
        }
        for op in &block.operations {
            ensure!(op.blocks.is_empty(), "control flow in MIL partition");
            ensure!(op.outputs.len() == 1, "unsupported MIL result arity");
            ensure!(
                matches!(
                    op.kind.as_str(),
                    "const"
                        | "cast"
                        | "reshape"
                        | "matmul"
                        | "linear"
                        | "transpose"
                        | "slice_by_index"
                        | "expand_dims"
                        | "instance_norm"
                        | "layer_norm"
                        | "add"
                        | "sub"
                        | "mul"
                        | "real_div"
                        | "gather"
                        | "greater_equal"
                        | "select"
                        | "softmax"
                        | "erf"
                        | "gelu"
                        | "concat"
                        | "identity"
                ),
                "unsupported MIL operator {}",
                op.kind
            );
            ensure!(
                references(op).all(|name| used.contains(name)),
                "MIL forward reference"
            );
            let name = &op.outputs[0].name;
            ensure!(
                !name.is_empty() && used.insert(name.clone()),
                "duplicate MIL value"
            );
        }
        ensure!(
            block.outputs.iter().all(|name| used.contains(name)),
            "missing MIL result"
        );
        Ok(Self { used, next: 0 })
    }

    fn fresh(&mut self) -> String {
        loop {
            let name = format!("__mesh_mil_{}", self.next);
            self.next += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}

fn references(operation: &Operation) -> impl Iterator<Item = &str> {
    operation
        .inputs
        .values()
        .flat_map(|arg| &arg.arguments)
        .filter_map(|binding| {
            if let Some(binding::Source::Name(name)) = &binding.source {
                Some(name.as_str())
            } else {
                None
            }
        })
}

fn input<'a>(operation: &'a Operation, port: &str) -> Option<&'a str> {
    match operation.inputs.get(port)?.arguments.as_slice() {
        [arg] => match &arg.source {
            Some(binding::Source::Name(name)) if !name.is_empty() => Some(name),
            _ => None,
        },
        _ => None,
    }
}

fn named(name: &str) -> Argument {
    Argument {
        arguments: vec![Binding {
            source: Some(binding::Source::Name(name.into())),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn set_input(operation: &mut Operation, port: &str, name: &str) {
    operation.inputs.insert(port.into(), named(name));
}

fn producers(block: &Block) -> HashMap<&str, &Operation> {
    block
        .operations
        .iter()
        .map(|op| (op.outputs[0].name.as_str(), op))
        .collect()
}

fn uses(block: &Block) -> HashMap<&str, Vec<&Operation>> {
    let mut result: HashMap<_, Vec<_>> = HashMap::new();
    for op in &block.operations {
        for name in references(op) {
            result.entry(name).or_default().push(op);
        }
    }
    result
}

fn constant_half(op: &Operation) -> Option<(&TensorType, &[u8])> {
    if op.kind != "const" {
        return None;
    }
    let value = op.attributes.get("val")?;
    let ty = value.type_.as_ref()?.tensor_type.as_ref()?;
    let tensor_value::Value::Bytes(bytes) = value
        .immediate_value
        .as_ref()?
        .tensor
        .as_ref()?
        .value
        .as_ref()?
    else {
        return None;
    };
    (ty.data_type == HALF).then_some((ty, &bytes.values))
}

fn scalar(op: &Operation) -> Option<f16> {
    let (ty, bytes) = constant_half(op)?;
    if ty.rank != 0 || !ty.dimensions.is_empty() {
        return None;
    }
    Some(f16::from_bits(u16::from_le_bytes(bytes.try_into().ok()?)))
}

fn data_type(value: &NamedValue) -> Option<i32> {
    Some(value.type_.as_ref()?.tensor_type.as_ref()?.data_type)
}

fn scalar_type(dtype: i32) -> ValueType {
    ValueType {
        tensor_type: MessageField::some(TensorType {
            data_type: dtype,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn literal(dtype: i32, value: tensor_value::Value) -> Value {
    Value {
        type_: MessageField::some(scalar_type(dtype)),
        immediate_value: MessageField::some(ImmediateValue {
            tensor: MessageField::some(TensorValue {
                value: Some(value),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn constant(name: &str, dtype: i32, value: tensor_value::Value) -> Operation {
    Operation {
        kind: "const".into(),
        outputs: vec![NamedValue {
            name: name.into(),
            type_: MessageField::some(scalar_type(dtype)),
            ..Default::default()
        }],
        attributes: HashMap::from([
            (
                "name".into(),
                literal(
                    STRING,
                    tensor_value::Value::Strings(Strings {
                        values: vec![name.into()],
                        ..Default::default()
                    }),
                ),
            ),
            ("val".into(), literal(dtype, value)),
        ]),
        ..Default::default()
    }
}

fn restore_normalizations(
    block: &mut Block,
    names: &mut Names,
    epsilons: &BTreeMap<String, f32>,
    scale: f32,
) -> Result<usize> {
    let by_output = producers(block);
    let consumers = uses(block);
    let mut replacements = HashMap::new();
    for (result, &epsilon) in epsilons {
        let norm = *by_output
            .get(result.as_str())
            .context("registered normalization was not emitted")?;
        ensure!(
            norm.kind == "instance_norm" && data_type(&norm.outputs[0]) == Some(HALF),
            "unexpected normalization operation"
        );
        ensure!(
            epsilon.is_finite() && epsilon > 0.0,
            "invalid original epsilon"
        );
        let epsilon_arg = input(norm, "epsilon").context("missing normalization epsilon")?;
        ensure!(
            by_output.get(epsilon_arg).and_then(|op| scalar(op))
                == Some(f16::from_f32(epsilon * scale * scale)),
            "normalization epsilon was not the registered value"
        );
        let view = input(norm, "x").context("missing normalization input")?;
        let mut reshape = (*by_output
            .get(view)
            .context("missing normalization reshape")?)
        .clone();
        ensure!(
            reshape.kind == "reshape"
                && consumers[view].as_slice() == [norm]
                && !block.outputs.iter().any(|s| s == view),
            "the normalization view is shared"
        );
        let mul = *by_output
            .get(input(&reshape, "x").context("missing scaled input")?)
            .context("missing input scale")?;
        ensure!(mul.kind == "mul", "unrecognized input scaling");
        let x = input(mul, "x").context("missing scale operand")?;
        let y = input(mul, "y").context("missing scale operand")?;
        let is_scale = |name: &str| {
            by_output.get(name).and_then(|op| scalar(op)) == Some(f16::from_f32(scale))
        };
        let source = match (is_scale(x), is_scale(y)) {
            (true, false) => y,
            (false, true) => x,
            _ => anyhow::bail!("ambiguous normalization input scale"),
        };
        let mut revised = norm.clone();
        for (port, expected) in [("gamma", f16::ONE), ("beta", f16::ZERO)] {
            let name = input(norm, port).context("missing normalization affine parameter")?;
            let (ty, bytes) = by_output
                .get(name)
                .and_then(|op| constant_half(op))
                .context("nonliteral normalization affine parameter")?;
            let [dimension] = ty.dimensions.as_slice() else {
                anyhow::bail!("unexpected normalization affine rank")
            };
            let size = dimension
                .constant
                .as_ref()
                .context("dynamic affine width")?
                .size;
            ensure!(
                ty.rank == 1
                    && size > 0
                    && size == bytes.len() as u64 / 2
                    && bytes
                        .chunks(2)
                        .all(|n| n == expected.to_bits().to_le_bytes()),
                "normalization affine parameter is not an identity"
            );
            revised.inputs.remove(port);
        }
        set_input(&mut reshape, "x", source);
        let epsilon_name = names.fresh();
        set_input(&mut revised, "epsilon", &epsilon_name);
        let exact = constant(
            &epsilon_name,
            FLOAT,
            tensor_value::Value::Floats(Floats {
                values: vec![epsilon],
                ..Default::default()
            }),
        );
        ensure!(
            replacements
                .insert(view.to_owned(), vec![reshape])
                .is_none(),
            "overlapping normalization sites"
        );
        replacements.insert(result.clone(), vec![exact, revised]);
    }
    replace_and_prune(block, replacements);
    Ok(epsilons.len())
}

fn other<'a>(binary: &'a Operation, exact_operand: &str) -> Option<&'a str> {
    let x = input(binary, "x")?;
    let y = input(binary, "y")?;
    match (x == exact_operand, y == exact_operand) {
        (true, false) => Some(y),
        (false, true) => Some(x),
        _ => None,
    }
}

fn fuse_scalar_paths(block: &mut Block, names: &mut Names) -> (usize, usize) {
    let by_output = producers(block);
    let users = uses(block);
    let literal = |name: &str| {
        by_output
            .get(name)
            .and_then(|op| scalar(op))
            .map(f16::to_f32)
    };
    let child = |op: &Operation, kind: &str| {
        let [node] = users.get(op.outputs[0].name.as_str())?.as_slice() else {
            return None;
        };
        (node.kind == kind).then_some(*node)
    };
    let match_gelu = |erf: &Operation| {
        let div = *by_output.get(input(erf, "x")?)?;
        let source = input(div, "x")?;
        if div.kind != "real_div"
            || data_type(&div.outputs[0]) != Some(HALF)
            || data_type(&erf.outputs[0]) != Some(HALF)
            || literal(input(div, "y")?) != Some(f16::from_f32(std::f32::consts::SQRT_2).to_f32())
        {
            return None;
        }
        let plus_one = child(erf, "add")?;
        if data_type(&plus_one.outputs[0]) != Some(HALF)
            || literal(other(plus_one, &erf.outputs[0].name)?) != Some(1.0)
        {
            return None;
        }
        let mul = child(plus_one, "mul")?;
        if data_type(&mul.outputs[0]) != Some(HALF)
            || other(mul, &plus_one.outputs[0].name)? != source
        {
            return None;
        }
        let end = child(mul, "mul")?;
        if literal(other(end, &mul.outputs[0].name)?) != Some(0.5)
            || data_type(&end.outputs[0]) != Some(HALF)
        {
            return None;
        }
        Some((source, end))
    };
    let mut replacements = HashMap::new();
    for erf in block.operations.iter().filter(|op| op.kind == "erf") {
        let Some((source, end)) = match_gelu(erf) else {
            continue;
        };
        let name = names.fresh();
        let mode = constant(
            &name,
            STRING,
            tensor_value::Value::Strings(Strings {
                values: vec!["EXACT".into()],
                ..Default::default()
            }),
        );
        let mut gelu = end.clone();
        gelu.kind = "gelu".into();
        gelu.inputs.clear();
        set_input(&mut gelu, "x", source);
        set_input(&mut gelu, "mode", &name);
        replacements.insert(end.outputs[0].name.clone(), vec![mode, gelu]);
    }
    let gelu = replacements.len();
    for div in block
        .operations
        .iter()
        .filter(|op| op.kind == "real_div" && data_type(&op.outputs[0]) == Some(HALF))
    {
        let Some(value) = input(div, "y")
            .and_then(literal)
            .filter(|v| v.is_finite() && *v > 1.0)
        else {
            continue;
        };
        let inverse = f16::from_f32(value.recip());
        if inverse.to_f32() * value != 1.0 {
            continue;
        }
        let name = names.fresh();
        let reciprocal = constant(
            &name,
            HALF,
            tensor_value::Value::Bytes(Bytes {
                values: inverse.to_bits().to_le_bytes().to_vec(),
                ..Default::default()
            }),
        );
        let mut mul = div.clone();
        mul.kind = "mul".into();
        set_input(&mut mul, "y", &name);
        replacements.insert(div.outputs[0].name.clone(), vec![reciprocal, mul]);
    }
    let divisions = replacements.len() - gelu;
    replace_and_prune(block, replacements);
    (gelu, divisions)
}

fn remove_cast_roundtrips(block: &mut Block, arguments: &[NamedValue]) -> usize {
    let by_output = producers(block);
    let types: HashMap<_, _> = arguments
        .iter()
        .chain(block.operations.iter().flat_map(|op| &op.outputs))
        .filter_map(|value| {
            Some((
                value.name.as_str(),
                value.type_.as_ref()?.tensor_type.as_ref()?,
            ))
        })
        .collect();
    let mut aliases = HashMap::new();
    for cast in block.operations.iter().filter(|op| op.kind == "cast") {
        let out = &cast.outputs[0].name;
        if block.outputs.contains(out) {
            continue;
        }
        let Some(mid) = input(cast, "x") else {
            continue;
        };
        let Some(inner) = by_output.get(mid).filter(|op| op.kind == "cast") else {
            continue;
        };
        let Some(src) = input(inner, "x") else {
            continue;
        };
        let Some((input, intermediate, output)) = types
            .get(src)
            .zip(types.get(mid))
            .zip(types.get(out.as_str()))
            .map(|((input, intermediate), output)| (*input, *intermediate, *output))
        else {
            continue;
        };
        let mut expected = input.clone();
        expected.data_type = FLOAT;
        if input.data_type == HALF && input == output && intermediate == &expected {
            aliases.insert(out.clone(), src.to_owned());
        }
    }
    for op in &mut block.operations {
        for port in op.inputs.values_mut() {
            for argument in &mut port.arguments {
                if let Some(binding::Source::Name(name)) = &mut argument.source
                    && let Some(src) = aliases.get(name)
                {
                    let mut root = src;
                    while let Some(previous) = aliases.get(root) {
                        root = previous;
                    }
                    *name = root.clone();
                }
            }
        }
    }
    replace_and_prune(block, HashMap::new());
    aliases.len()
}

fn replace_and_prune(block: &mut Block, mut replacements: HashMap<String, Vec<Operation>>) {
    let mut live: HashSet<_> = block.outputs.iter().cloned().collect();
    let mut kept = Vec::new();
    for original in std::mem::take(&mut block.operations).into_iter().rev() {
        let candidate = replacements
            .remove(&original.outputs[0].name)
            .unwrap_or_else(|| vec![original]);
        for op in candidate.into_iter().rev() {
            if live.contains(&op.outputs[0].name) {
                live.extend(references(&op).map(str::to_owned));
                kept.push(op);
            }
        }
    }
    kept.reverse();
    block.operations = kept;
}
