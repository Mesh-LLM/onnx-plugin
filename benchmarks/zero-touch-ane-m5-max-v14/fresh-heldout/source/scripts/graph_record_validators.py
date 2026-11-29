"""Exact validator functions extracted from the reviewed graph supplement.
No historical source constants, executable paths, registration or main imported.
"""
import math
import struct

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def varint(data, offset):
    result = shift = 0
    while offset < len(data) and shift < 70:
        byte = data[offset]
        offset += 1
        result |= (byte & 127) << shift
        if not byte & 128:
            return result, offset
        shift += 7
    raise RuntimeError("invalid ONNX protobuf varint")


def protobuf_fields(data):
    """Read only ONNX graph I/O declarations; never import/load an inference runtime."""
    offset = 0
    while offset < len(data):
        tag, offset = varint(data, offset)
        number, wire = tag >> 3, tag & 7
        require(number > 0, "invalid ONNX protobuf field")
        if wire == 0:
            value, offset = varint(data, offset)
        elif wire in (1, 5):
            width = 8 if wire == 1 else 4
            value, offset = data[offset:offset + width], offset + width
        elif wire == 2:
            size, offset = varint(data, offset)
            value, offset = data[offset:offset + size], offset + size
        else:
            raise RuntimeError(f"unsupported ONNX protobuf wire type {wire}")
        require(offset <= len(data), "truncated ONNX protobuf")
        yield number, value


def model_declarations(path):
    graph = [value for field, value in protobuf_fields(path.read_bytes()) if field == 7]
    require(len(graph) == 1, "ONNX model must declare one graph")
    result = {"inputs": [], "outputs": []}
    for field, value in protobuf_fields(graph[0]):
        if field not in (11, 12):
            continue
        fields = dict(protobuf_fields(value))
        name = fields[1].decode("utf-8")
        tensor = dict(protobuf_fields(fields[2])).get(1)
        require(tensor is not None, f"unsupported ONNX graph I/O container: {name}")
        element = dict(protobuf_fields(tensor))[1]
        result["inputs" if field == 11 else "outputs"].append({"name": name, "onnx_element_type": element})
    require(result["outputs"] and len({x["name"] for x in result["outputs"]}) == len(result["outputs"]),
            "missing/duplicate original ONNX outputs")
    return result


def tensor_diagnostics(outputs, expected):
    problems, result = [], {}
    if not isinstance(outputs, list):
        return {"structure_valid": False, "errors": ["outputs must be a list"], "tensors": {}, "nonfinite_elements": 0}
    if [x.get("name") for x in outputs if isinstance(x, dict)] != [x["name"] for x in expected]:
        problems.append("original output names/order missing, duplicated or changed")
    types = {row["name"]: row["onnx_element_type"] for row in expected}
    for index, tensor in enumerate(outputs):
        try:
            name, dtype, shape, data = (tensor[k] for k in ("name", "dtype", "shape", "data"))
            require(name not in result, "duplicate output name")
            require(all(type(n) is int and n >= 0 for n in shape) and math.prod(shape) == len(data), "shape/data mismatch")
            require(types.get(name) == {"float32": 1, "int64": 7}.get(dtype), "original output dtype mismatch")
            if dtype == "float32":
                bits = tensor["bits"]
                require(len(bits) == len(data) and all(type(x) is int and 0 <= x <= 0xffffffff for x in bits), "invalid lossless float bits")
                values = [struct.unpack("<f", struct.pack("<I", b))[0] for b in bits]
                for value, encoded in zip(values, data):
                    require((not math.isfinite(value) and encoded is None) or
                            (math.isfinite(value) and type(encoded) in (float, int) and
                             struct.pack("<f", encoded) == struct.pack("<f", value)),
                            "float bits/numeric data mismatch")
            else:
                require(all(type(x) is int and -(2**63) <= x < 2**63 for x in data), "invalid int64 output")
                values = data
            result[name] = {"dtype": dtype, "shape": shape, "elements": len(values),
                            "nonfinite": sum(not math.isfinite(x) for x in values)}
        except (TypeError, ValueError, KeyError, RuntimeError, OverflowError) as error:
            problems.append(f"output {index}: {error}")
    return {"structure_valid": not problems, "errors": problems, "tensors": result,
            "nonfinite_elements": sum(row["nonfinite"] for row in result.values())}


def validate_native(native, requested, registered):
    errors = []
    for key in ("device", "cpu_threads"):
        if native.get(key) != requested[key]:
            errors.append(f"native {key} differs from request")
    require_model = registered["cases"][requested["task"]]
    for key, expected in (("model", require_model["model"]), ("inputs", requested["inputs"])):
        if native.get(key) != expected:
            errors.append(f"native {key} differs from bound path")
    if native.get("schema") != "mesh-onnx.graph-benchmark.v1":
        errors.append("wrong native schema")
    if native.get("diagnostic") is not False or native.get("raw_cpu_optimization") is not None or native.get("coreml_cpu_only") is not False or native.get("dimension_overrides") != [] or native.get("profiles") != []:
        errors.append("native diagnostic/raw reference/override mode enabled")
    for key, length in (("warmup_ms", 2), ("samples_ms", 5)):
        values = native.get(key)
        if not isinstance(values, list) or len(values) != length or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values):
            errors.append(f"invalid {key}")
    if type(native.get("load_ms")) not in (int, float) or not math.isfinite(native["load_ms"]) or native["load_ms"] < 0:
        errors.append("invalid load_ms")
    declarations = require_model["original_declarations"]
    for kind in ("inputs", "outputs"):
        if [x.get("name") for x in native.get("declared_" + kind, [])] != [x["name"] for x in declarations[kind]]:
            errors.append(f"native declared {kind} differ from original model")
    content = tensor_diagnostics(native.get("content", {}).get("outputs"), declarations["outputs"])
    changed = [{"iteration": row.get("iteration"), **tensor_diagnostics(row.get("outputs"), declarations["outputs"])}
               for row in native.get("changed_outputs", [])]
    iterations = [row["iteration"] for row in changed]
    if not all(type(i) is int and 1 <= i < 7 for i in iterations) or len(set(iterations)) != len(iterations):
        errors.append("invalid changed-output iteration snapshots")
    if not content["structure_valid"] or any(not row["structure_valid"] for row in changed):
        errors.append("materialized output structure invalid")
    finite = content["nonfinite_elements"] == 0 and all(row["nonfinite_elements"] == 0 for row in changed)
    if native.get("finite_outputs") is not finite:
        errors.append("native finite flag disagrees with lossless outputs")
    if native.get("repeat_content_exact") is not (not changed):
        errors.append("native repeat flag disagrees with changed snapshots")
    guard = native.get("execution_info", {}).get("finite_guard", {})
    counters = {}
    for key in ("nonfinite_retries", "finite_recoveries", "nonfinite_cpu_retry_results", "cpu_routed_calls"):
        value = guard.get(key)
        if type(value) is not int or value < 0:
            errors.append(f"missing/invalid native finite_guard.{key}")
        counters[key] = value
    return {"configuration_errors": errors, "outputs": content, "changed_outputs": changed,
            "finite_outputs": finite, "repeat_content_exact": not changed, "finite_guard": counters}

