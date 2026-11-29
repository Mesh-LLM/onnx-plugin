//! Replay eligibility and public-output checks for original-CPU recovery.
//!
//! A finite result is not an accuracy guarantee. Replay is allowed only for
//! known functional inference operators; unknown contracts retain CPU routing.
use std::collections::BTreeSet;

use anyhow::{Context, Result};
use onnx_protobuf::{ModelProto, NodeProto, type_proto};
use ort::{
    session::SessionOutputs,
    value::{DynValue, TensorElementType, ValueType},
};

/// Independent facts about replay behavior and public-output check coverage.
#[derive(Clone, Debug)]
pub(super) struct Policy {
    pub retry_safe: bool,
    pub outputs_checkable: bool,
    pub reasons: Vec<String>,
}

/// Assess the original graph, before any preparation or candidate execution.
pub(super) fn assess(model: &ModelProto) -> Policy {
    let mut reasons = BTreeSet::new();
    let mut retry_safe = true;
    if !model.functions.is_empty() || !model.training_info.is_empty() {
        retry_safe = false;
        reasons.insert("local functions or training graphs have unproven replay semantics".into());
    }
    let standard_versions = model
        .opset_import
        .iter()
        .filter(|entry| standard_domain(&entry.domain))
        .map(|entry| entry.version)
        .collect::<Vec<_>>();
    if standard_versions.len() != 1 || !(9..=23).contains(&standard_versions[0]) {
        retry_safe = false;
        reasons.insert("replay requires one standard ONNX opset in 9..=23".into());
    }
    let Some(graph) = model.graph.as_ref() else {
        reasons.insert("model has no graph to assess".into());
        return Policy {
            retry_safe: false,
            outputs_checkable: false,
            reasons: reasons.into_iter().collect(),
        };
    };
    for node in &graph.node {
        if !node.overload.is_empty()
            || node
                .attribute
                .iter()
                .any(|attr| attr.g.is_some() || !attr.graphs.is_empty())
            || matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
        {
            retry_safe = false;
            reasons.insert(
                "overloaded operators or nested control flow have unproven replay semantics".into(),
            );
            continue;
        }
        let pure = if standard_domain(&node.domain) {
            standard_pure(node)
        } else {
            let mut versions = model
                .opset_import
                .iter()
                .filter(|entry| entry.domain == node.domain)
                .map(|entry| entry.version);
            // These version-1 contrib contracts are functional: attention caches
            // are explicit inputs/outputs, not hidden mutable session state.
            node.domain == "com.microsoft"
                && versions.next() == Some(1)
                && versions.next().is_none()
                && matches!(
                    node.op_type.as_str(),
                    "MultiHeadAttention" | "SkipLayerNormalization"
                )
        };
        if !pure {
            retry_safe = false;
            let domain = if standard_domain(&node.domain) {
                "ai.onnx"
            } else {
                &node.domain
            };
            reasons.insert(format!(
                "operator {domain}::{} has unproven deterministic replay semantics",
                node.op_type
            ));
        }
    }
    let mut outputs_checkable = true;
    for output in &graph.output {
        let checkable = output
            .type_
            .as_ref()
            .and_then(|ty| ty.value.as_ref())
            .is_some_and(|ty| {
                matches!(ty, type_proto::Value::TensorType(tensor)
                    if matches!(tensor.elem_type, 1..=13 | 16 | 21 | 22))
            });
        if !checkable {
            outputs_checkable = false;
            reasons.insert(format!(
                "output {} has an unsupported or unknown finiteness-check type",
                output.name
            ));
        }
    }
    Policy {
        retry_safe,
        outputs_checkable,
        reasons: reasons.into_iter().collect(),
    }
}

fn standard_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

fn standard_pure(node: &NodeProto) -> bool {
    if node.op_type == "BatchNormalization"
        && node.attribute.iter().any(|attr| {
            (attr.name == "training_mode" && attr.i != 0) || (attr.name == "is_test" && attr.i != 1)
        })
    {
        return false;
    }
    // Deliberately omit Dropout and random/sampling operators even if a
    // particular invocation could disable randomness or supply a fixed seed.
    matches!(
        node.op_type.as_str(),
        "Abs"
            | "Acos"
            | "Acosh"
            | "Add"
            | "And"
            | "ArgMax"
            | "ArgMin"
            | "Asin"
            | "Asinh"
            | "Atan"
            | "Atanh"
            | "AveragePool"
            | "BatchNormalization"
            | "BitShift"
            | "Cast"
            | "CastLike"
            | "Ceil"
            | "Clip"
            | "Compress"
            | "Concat"
            | "Constant"
            | "ConstantOfShape"
            | "Conv"
            | "ConvInteger"
            | "ConvTranspose"
            | "Cos"
            | "Cosh"
            | "CumSum"
            | "DepthToSpace"
            | "DequantizeLinear"
            | "Div"
            | "Einsum"
            | "Elu"
            | "Equal"
            | "Erf"
            | "Exp"
            | "Expand"
            | "Flatten"
            | "Floor"
            | "Gather"
            | "GatherElements"
            | "GatherND"
            | "Gelu"
            | "Gemm"
            | "GlobalAveragePool"
            | "GlobalLpPool"
            | "GlobalMaxPool"
            | "Greater"
            | "GreaterOrEqual"
            | "GRU"
            | "Hardmax"
            | "HardSigmoid"
            | "HardSwish"
            | "Identity"
            | "InstanceNormalization"
            | "IsInf"
            | "IsNaN"
            | "LayerNormalization"
            | "LeakyRelu"
            | "Less"
            | "LessOrEqual"
            | "Log"
            | "LogSoftmax"
            | "LpNormalization"
            | "LpPool"
            | "LRN"
            | "LSTM"
            | "MatMul"
            | "MatMulInteger"
            | "Max"
            | "MaxPool"
            | "MaxRoiPool"
            | "MaxUnpool"
            | "Mean"
            | "Min"
            | "Mod"
            | "Mul"
            | "Neg"
            | "NonMaxSuppression"
            | "NonZero"
            | "Not"
            | "OneHot"
            | "Or"
            | "Pad"
            | "Pow"
            | "PRelu"
            | "QLinearConv"
            | "QLinearMatMul"
            | "QuantizeLinear"
            | "Range"
            | "Reciprocal"
            | "ReduceL1"
            | "ReduceL2"
            | "ReduceLogSum"
            | "ReduceLogSumExp"
            | "ReduceMax"
            | "ReduceMean"
            | "ReduceMin"
            | "ReduceProd"
            | "ReduceSum"
            | "ReduceSumSquare"
            | "Relu"
            | "Reshape"
            | "Resize"
            | "RNN"
            | "RoiAlign"
            | "Round"
            | "Selu"
            | "Shape"
            | "Shrink"
            | "Sigmoid"
            | "Sign"
            | "Sin"
            | "Sinh"
            | "Size"
            | "Slice"
            | "Softmax"
            | "Softplus"
            | "Softsign"
            | "SpaceToDepth"
            | "Split"
            | "Sqrt"
            | "Squeeze"
            | "Sub"
            | "Sum"
            | "Tan"
            | "Tanh"
            | "TfIdfVectorizer"
            | "Tile"
            | "TopK"
            | "Transpose"
            | "Trilu"
            | "Unique"
            | "Unsqueeze"
            | "Upsample"
            | "Where"
            | "Xor"
    )
}

/// Coverage is explicit: unchecked outputs are never reported as finite.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Check {
    Finite,
    Nonfinite(String),
    Unchecked(String),
}

/// Inspect every public output. A discovered nonfinite value takes precedence
/// over incomplete coverage elsewhere; otherwise any unchecked output prevents
/// a finite verdict. Extraction errors retain the offending output's name.
pub(super) fn inspect(outputs: &SessionOutputs<'_>) -> Result<Check> {
    let mut nonfinite = None;
    let mut unchecked = None;
    for (name, value) in outputs.iter() {
        match inspect_value(name, &value)? {
            Check::Finite => {}
            Check::Nonfinite(reason) => {
                nonfinite.get_or_insert(reason);
            }
            Check::Unchecked(reason) => {
                unchecked.get_or_insert(reason);
            }
        }
    }
    Ok(if let Some(reason) = nonfinite {
        Check::Nonfinite(reason)
    } else if let Some(reason) = unchecked {
        Check::Unchecked(reason)
    } else {
        Check::Finite
    })
}

fn inspect_value(name: &str, value: &DynValue) -> Result<Check> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Ok(Check::Unchecked(format!(
            "output {name} is not a supported dense tensor"
        )));
    };
    if !value.is_tensor() {
        return Ok(Check::Unchecked(format!(
            "output {name} is not a dense tensor"
        )));
    }
    macro_rules! finite {
        ($element:ty) => {
            value
                .try_extract_tensor::<$element>()
                .with_context(|| format!("inspect output {name} for nonfinite values"))?
                .1
                .iter()
                .all(|element| element.is_finite())
        };
    }
    let finite = match ty {
        TensorElementType::Float32 => finite!(f32),
        TensorElementType::Float64 => finite!(f64),
        TensorElementType::Float16 => finite!(half::f16),
        TensorElementType::Bfloat16 => finite!(half::bf16),
        TensorElementType::Bool
        | TensorElementType::String
        | TensorElementType::Int4
        | TensorElementType::Int8
        | TensorElementType::Int16
        | TensorElementType::Int32
        | TensorElementType::Int64
        | TensorElementType::Uint4
        | TensorElementType::Uint8
        | TensorElementType::Uint16
        | TensorElementType::Uint32
        | TensorElementType::Uint64 => true,
        _ => {
            return Ok(Check::Unchecked(format!(
                "output {name} has unsupported finiteness-check element type {ty}"
            )));
        }
    };
    Ok(if finite {
        Check::Finite
    } else {
        Check::Nonfinite(format!("output {name} contains NaN or infinity"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_protobuf::{
        GraphProto, OperatorSetIdProto, TypeProto, ValueInfoProto, type_proto::Tensor,
    };
    use protobuf::MessageField;

    fn model(op: &str) -> ModelProto {
        ModelProto {
            opset_import: vec![OperatorSetIdProto {
                version: 17,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                node: vec![NodeProto {
                    op_type: op.into(),
                    ..Default::default()
                }],
                output: vec![ValueInfoProto {
                    name: "result".into(),
                    type_: MessageField::some(TypeProto {
                        value: Some(type_proto::Value::TensorType(Tensor {
                            elem_type: 1,
                            ..Default::default()
                        })),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn pure_arithmetic_can_replay_but_random_and_unknown_operators_cannot() {
        assert!(assess(&model("MatMul")).retry_safe);
        for op in [
            "Dropout",
            "RandomNormal",
            "Bernoulli",
            "Multinomial",
            "Unknown",
        ] {
            let policy = assess(&model(op));
            assert!(!policy.retry_safe, "{op}");
            assert!(policy.outputs_checkable);
            assert!(!policy.reasons.is_empty());
        }
    }

    #[test]
    fn known_contrib_inference_contracts_require_their_registered_domain_and_version() {
        for op in ["MultiHeadAttention", "SkipLayerNormalization"] {
            let mut model = model(op);
            model.graph.as_mut().unwrap().node[0].domain = "com.microsoft".into();
            model.opset_import.push(OperatorSetIdProto {
                domain: "com.microsoft".into(),
                version: 1,
                ..Default::default()
            });
            assert!(assess(&model).retry_safe);
            model.opset_import[1].version = 2;
            assert!(!assess(&model).retry_safe);
            model.opset_import[1].version = 1;
            model.graph.as_mut().unwrap().node[0].domain = "unknown.custom".into();
            assert!(!assess(&model).retry_safe);
        }
    }

    #[test]
    fn unsupported_public_outputs_do_not_claim_complete_coverage() {
        for dtype in [0, 14, 15, 17, 18, 19, 20, 23] {
            let mut model = model("Identity");
            let output = &mut model.graph.as_mut().unwrap().output[0];
            let Some(type_proto::Value::TensorType(tensor)) =
                &mut output.type_.as_mut().unwrap().value
            else {
                panic!("test output should be a tensor");
            };
            tensor.elem_type = dtype;
            let policy = assess(&model);
            assert!(policy.retry_safe);
            assert!(!policy.outputs_checkable, "dtype {dtype}");
            assert!(
                policy
                    .reasons
                    .iter()
                    .any(|reason| reason.contains("result"))
            );
        }
        let mut model = model("Identity");
        model.graph.as_mut().unwrap().output[0].type_ = MessageField::none();
        assert!(!assess(&model).outputs_checkable);
    }

    #[test]
    fn supported_public_tensor_types_have_complete_coverage() {
        for dtype in (1..=13).chain([16, 21, 22]) {
            let mut model = model("Identity");
            let output = &mut model.graph.as_mut().unwrap().output[0];
            let Some(type_proto::Value::TensorType(tensor)) =
                &mut output.type_.as_mut().unwrap().value
            else {
                panic!("test output should be a tensor");
            };
            tensor.elem_type = dtype;
            assert!(assess(&model).outputs_checkable, "dtype {dtype}");
        }
    }

    #[test]
    fn local_functions_training_definitions_and_missing_graphs_are_unproven() {
        let mut functions = model("Identity");
        functions.functions.push(Default::default());
        assert!(!assess(&functions).retry_safe);
        let mut training = model("Identity");
        training.training_info.push(Default::default());
        assert!(!assess(&training).retry_safe);
        let mut missing = model("Identity");
        missing.graph = MessageField::none();
        let policy = assess(&missing);
        assert!(!policy.retry_safe);
        assert!(!policy.outputs_checkable);
    }

    #[test]
    fn control_flow_overloads_and_nested_graphs_are_not_replayed() {
        assert!(!assess(&model("If")).retry_safe);
        let mut overloaded = model("Identity");
        overloaded.graph.as_mut().unwrap().node[0].overload = "custom".into();
        assert!(!assess(&overloaded).retry_safe);
        let mut nested = model("Identity");
        nested.graph.as_mut().unwrap().node[0]
            .attribute
            .push(onnx_protobuf::AttributeProto {
                g: MessageField::some(GraphProto::default()),
                ..Default::default()
            });
        assert!(!assess(&nested).retry_safe);
    }

    #[test]
    fn standard_opset_import_must_be_unique_and_supported() {
        let mut model = model("Identity");
        model.opset_import[0].version = 24;
        assert!(!assess(&model).retry_safe);
        model.opset_import[0].version = 17;
        model.opset_import.push(OperatorSetIdProto {
            domain: "ai.onnx".into(),
            version: 17,
            ..Default::default()
        });
        assert!(!assess(&model).retry_safe);
    }
}
