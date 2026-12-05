//! Read the flat MIL emitted by our Core ML provider and write its loop wrapper.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use anyhow::{Context, Result, ensure};

pub(super) fn tensor(kind: &str, shape: &[usize]) -> String {
    format!("tensor<{kind}, {shape:?}>")
}

pub(super) fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value
            .as_bytes()
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

pub(super) fn half_shape(ty: &str) -> Result<Vec<usize>> {
    let dims = ty
        .strip_prefix("tensor<fp16, [")
        .and_then(|s| s.strip_suffix("]>"))
        .context("packed body requires static FP16 tensors")?;
    let shape = dims
        .split(", ")
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        !shape.is_empty() && shape.iter().all(|&d| d > 0),
        "empty packed body tensor"
    );
    Ok(shape)
}

pub(super) struct Op<'a> {
    pub ty: &'a str,
    pub name: &'a str,
    pub kind: &'a str,
    inputs: BTreeMap<&'a str, Operand<'a>>,
    pub line: &'a str,
}

enum Operand<'a> {
    Value(&'a str),
    Tuple(Vec<&'a str>),
}

impl<'a> Op<'a> {
    pub fn input(&self, key: &str) -> Result<&'a str> {
        match self.inputs.get(key) {
            Some(Operand::Value(name)) => Ok(name),
            _ => anyhow::bail!("missing {key} tensor operand for {}", self.kind),
        }
    }

    pub fn operands(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.inputs
            .values()
            .flat_map(|operand| match operand {
                Operand::Value(name) => std::slice::from_ref(name),
                Operand::Tuple(names) => names,
            })
            .copied()
    }

    #[cfg(any(test, target_arch = "aarch64"))]
    pub fn operands_except(&self, except: &'static str) -> impl Iterator<Item = &'a str> + '_ {
        self.inputs
            .iter()
            .filter(move |(key, _)| **key != except)
            .flat_map(|(_, operand)| match operand {
                Operand::Value(name) => std::slice::from_ref(name),
                Operand::Tuple(names) => names,
            })
            .copied()
    }

    #[cfg(any(test, target_arch = "aarch64"))]
    fn emit_bound<'values>(
        &self,
        writer: &mut Writer,
        bind: impl Fn(&str) -> Option<&'values str>,
    ) -> Result<String> {
        let value = |name| bind(name).with_context(|| format!("unbound MIL value {name}"));
        let args = self
            .inputs
            .iter()
            .map(|(&key, operand)| {
                let value = match operand {
                    Operand::Value(name) => value(name)?.to_owned(),
                    Operand::Tuple(names) => {
                        let names = names
                            .iter()
                            .map(|name| value(name))
                            .collect::<Result<Vec<_>>>()?;
                        format!("({})", names.join(", "))
                    }
                };
                Ok((key, value))
            })
            .collect::<Result<Vec<_>>>()?;
        let inputs = args
            .iter()
            .map(|&(key, ref value)| (key, value.as_str()))
            .collect::<Vec<_>>();
        Ok(writer.emit(self.ty, self.kind, &inputs))
    }
}

pub(super) fn op(line: &str) -> Result<Op<'_>> {
    let line = line.trim();
    let (left, right) = line
        .split_once(" = ")
        .context("invalid Core ML operation")?;
    let (ty, name) = left
        .rsplit_once(' ')
        .context("missing Core ML operation type")?;
    let (kind, rest) = right
        .split_once('(')
        .context("missing Core ML operation kind")?;
    let (args, _) = rest
        .split_once(")[name = string(")
        .context("missing Core ML operation metadata")?;
    ensure!(
        identifier(name) && identifier(kind) && !name.starts_with("__pack_") && line.ends_with(";"),
        "unexpected private MIL operation declaration"
    );
    let mut inputs = BTreeMap::new();
    if !args.is_empty() {
        let mut args = args.split(", ");
        while let Some(arg) = args.next() {
            let (key, value) = arg.split_once(" = ").context("malformed Core ML operand")?;
            let operand = if let Some(first) = value.strip_prefix('(') {
                if first == ")" {
                    Operand::Tuple(Vec::new())
                } else {
                    let mut part = first;
                    let mut tuple = Vec::new();
                    loop {
                        if let Some(last) = part.strip_suffix(')') {
                            tuple.push(last);
                            break;
                        }
                        tuple.push(part);
                        part = args.next().context("unclosed Core ML operand tuple")?;
                    }
                    ensure!(
                        tuple.iter().all(|value| identifier(value)),
                        "invalid tuple operand"
                    );
                    Operand::Tuple(tuple)
                }
            } else {
                ensure!(identifier(value), "unsupported non-flat Core ML operand");
                Operand::Value(value)
            };
            ensure!(
                identifier(key) && inputs.insert(key, operand).is_none(),
                "invalid or duplicate Core ML operand"
            );
        }
    }
    Ok(Op {
        ty,
        name,
        kind,
        inputs,
        line,
    })
}

pub(super) struct Flat<'a> {
    pub header: Vec<&'a str>,
    pub inputs: BTreeMap<&'a str, Vec<usize>>,
    pub outputs: Vec<&'a str>,
    pub ops: Vec<Op<'a>>,
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(super) struct Fragment<'flat, 'source> {
    ops: Vec<&'flat Op<'source>>,
    outputs: Vec<&'source str>,
}

#[cfg(any(test, target_arch = "aarch64"))]
impl<'source> Flat<'source> {
    pub fn fragment(&self, outputs: Vec<&'source str>) -> Result<Fragment<'_, 'source>> {
        let mut live: BTreeSet<_> = outputs.iter().copied().collect();
        let mut ops = Vec::new();
        for op in self.ops.iter().rev() {
            if live.remove(op.name) {
                live.extend(op.operands());
                ops.push(op);
            }
        }
        ensure!(
            live.iter().all(|name| self.inputs.contains_key(name)),
            "undefined decoder fragment output"
        );
        ops.reverse();
        Ok(Fragment { ops, outputs })
    }
}

#[cfg(any(test, target_arch = "aarch64"))]
impl<'source> Fragment<'_, 'source> {
    /// Emit one instance. Hoist constants and pure work on invariant inputs.
    pub fn emit(
        &self,
        writer: &mut Writer,
        shared: &mut BTreeMap<&'source str, String>,
        mut local: BTreeMap<&'source str, String>,
    ) -> Result<Vec<String>> {
        ensure!(
            local.keys().all(|name| !shared.contains_key(name)),
            "overlapping decoder fragment bindings"
        );
        for op in &self.ops {
            if shared.contains_key(op.name) {
                continue;
            }
            if op.kind == "const" {
                writer.line(op.line);
                shared.insert(op.name, op.name.into());
                continue;
            }
            // The provider body is required to be flat and stateless. The
            // recognized operators have no attributes beyond the MIL arguments.
            ensure!(
                matches!(
                    op.kind,
                    "abs"
                        | "add"
                        | "cast"
                        | "concat"
                        | "div"
                        | "erf"
                        | "exp"
                        | "expand_dims"
                        | "gather"
                        | "gelu"
                        | "identity"
                        | "instance_norm"
                        | "layer_norm"
                        | "linear"
                        | "matmul"
                        | "mul"
                        | "pow"
                        | "real_div"
                        | "reduce_mean"
                        | "reduce_sum"
                        | "reshape"
                        | "rsqrt"
                        | "select"
                        | "slice_by_index"
                        | "softmax"
                        | "sqrt"
                        | "squeeze"
                        | "sub"
                        | "tanh"
                        | "transpose"
                ),
                "unsupported operation {} in decoder fragment",
                op.kind
            );
            let value = op.emit_bound(writer, |name| {
                local
                    .get(name)
                    .or_else(|| shared.get(name))
                    .map(String::as_str)
            })?;
            if op.operands().all(|name| shared.contains_key(name)) {
                shared.insert(op.name, value);
            } else {
                local.insert(op.name, value);
            }
        }
        self.outputs
            .iter()
            .map(|name| {
                local
                    .get(name)
                    .or_else(|| shared.get(name))
                    .cloned()
                    .context("missing emitted decoder fragment output")
            })
            .collect()
    }
}

pub(super) fn flat(source: &str) -> Result<Flat<'_>> {
    let mut lines = source.lines();
    let header: Vec<_> = lines.by_ref().take(3).collect();
    let [version, build, open] = header.as_slice() else {
        anyhow::bail!("incomplete MIL header")
    };
    ensure!(
        *version == "program(1.3)" && build.starts_with("[buildInfo = ") && *open == "{",
        "unsupported Core ML program format"
    );
    let mut declarations = lines
        .next()
        .and_then(|line| line.trim().strip_prefix("func main<ios18>("))
        .and_then(|line| line.strip_suffix(") {"))
        .context("unsupported Core ML function")?;
    let mut inputs = BTreeMap::new();
    while !declarations.is_empty() {
        let (ty, rest) = declarations
            .split_once("]> ")
            .context("missing fixed Core ML input shape")?;
        let (name, tail) = rest.split_once(", ").unwrap_or((rest, ""));
        let shape = half_shape(&format!("{ty}]>"))?;
        ensure!(
            identifier(name)
                && !name.starts_with("__pack_")
                && inputs.insert(name, shape).is_none(),
            "unexpected cached body input name"
        );
        declarations = tail;
    }
    let mut ops = Vec::new();
    let outputs = loop {
        let line = lines.next().context("missing cached body outputs")?.trim();
        if let Some(names) = line
            .strip_prefix("} -> (")
            .and_then(|rest| rest.strip_suffix(");"))
        {
            break names.split(", ").collect::<Vec<_>>();
        }
        ops.push(op(line)?);
    };
    ensure!(
        outputs.iter().all(|name| identifier(name))
            && lines.next() == Some("}")
            && lines.next().is_none(),
        "unexpected Core ML function tail"
    );
    let mut produced = inputs.clone().into_keys().collect::<BTreeSet<_>>();
    for operation in &ops {
        ensure!(
            operation.operands().all(|value| produced.contains(value))
                && produced.insert(operation.name),
            "invalid or unsupported MIL data flow"
        );
        ensure!(
            !operation.line.contains("BLOBFILE")
                || operation.line.split("BLOBFILE").skip(1).all(|value| value
                    .starts_with("(path = string(\"@model_path/weights/weight.bin\"),")),
            "unexpected cached body weight reference"
        );
    }
    ensure!(
        outputs.iter().all(|name| produced.contains(name)),
        "undefined cached body output"
    );
    Ok(Flat {
        header,
        inputs,
        outputs,
        ops,
    })
}

#[derive(Default)]
pub(super) struct Writer {
    data: String,
    next: usize,
}

impl Writer {
    pub fn name(&mut self) -> String {
        self.next += 1;
        format!("__pack_v_{}", self.next)
    }

    pub fn line(&mut self, line: &str) {
        self.data.push_str(line);
        self.data.push('\n');
    }

    pub fn operation(&mut self, ty: &str, op: &str, name: &str, inputs: &[(&str, &str)]) {
        write!(&mut self.data, "{ty} {name} = {op}(").unwrap();
        for (index, (key, value)) in inputs.iter().enumerate() {
            if index != 0 {
                self.data.push_str(", ");
            }
            write!(&mut self.data, "{key} = {value}").unwrap();
        }
        writeln!(&mut self.data, ")[name = string(\"{name}\")];").unwrap();
    }

    pub fn emit(&mut self, ty: &str, op: &str, inputs: &[(&str, &str)]) -> String {
        let name = self.name();
        self.operation(ty, op, &name, inputs);
        name
    }

    pub fn literal(&mut self, ty: &str, expr: &str) -> String {
        let name = self.name();
        writeln!(
            &mut self.data,
            "{ty} {name} = const()[name = string(\"{name}\"), val = {expr}];"
        )
        .unwrap();
        name
    }

    pub fn integer(&mut self, value: i32) -> String {
        self.literal("int32", &format!("int32({value})"))
    }

    pub fn bool(&mut self, value: bool) -> String {
        self.literal("bool", &format!("bool({value})"))
    }

    pub fn vector(&mut self, values: &[i32]) -> String {
        let ty = tensor("int32", &[values.len()]);
        self.literal(&ty, &format!("{ty}({values:?})"))
    }

    pub fn reshape(&mut self, x: &str, kind: &str, shape: &[usize], dims: &str) -> String {
        self.emit(
            &tensor(kind, shape),
            "reshape",
            &[("shape", dims), ("x", x)],
        )
    }

    pub fn cast(&mut self, x: &str, ty: &str, dtype: &str) -> String {
        self.emit(ty, "cast", &[("dtype", dtype), ("x", x)])
    }

    pub fn finish(mut self, mut output: impl std::io::Write) -> Result<()> {
        output.write_all(self.data.as_bytes())?;
        self.data.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_concat_tracks_all_tensor_operands() -> Result<()> {
        let source = r#"program(1.3)
[buildInfo = dict<string, string>({})]
{
func main<ios18>(tensor<fp16, [1, 1]> prefix, tensor<fp16, [1, 1]> row) {
int32 axis = const()[name = string("axis"), val = int32(1)];
tensor<fp16, [1, 2]> bank = concat(axis = axis, values = (prefix, row))[name = string("bank")];
} -> (bank);
}"#;
        let body = flat(source)?;
        assert_eq!(body.ops[1].input("axis")?, "axis");
        assert_eq!(
            body.ops[1].operands().collect::<Vec<_>>(),
            ["axis", "prefix", "row"]
        );
        assert!(flat(&source.replace("(prefix, row)", "(prefix, missing)")).is_err());
        assert!(flat(&source.replace("(prefix, row)", "(prefix, (row))")).is_err());
        Ok(())
    }
}
