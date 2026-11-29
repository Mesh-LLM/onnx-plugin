#!/usr/bin/env python3
"""Fixture task-decision checks for native heldout_bench records.

Numeric drift is diagnostic. Missing alternatives or CPU A/A ambiguous decisions
are UNPROVEN, never a vacuous PASS. This does not establish corpus accuracy.
"""

import argparse
import json
import math
from pathlib import Path
import struct


class QualityError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise QualityError(reason)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def numbers(values, count, role):
    require(isinstance(values, list) and len(values) == count, f"{role}: incomplete numeric vector")
    require(all(type(value) in (int, float) and math.isfinite(value) for value in values),
            f"{role}: nonfinite or invalid numeric values")
    return values


def named_tensors(values, role):
    require(isinstance(values, list), f"{role}: named tensors must be an array")
    result = {}
    for value in values:
        require(isinstance(value, dict), f"{role}: invalid tensor record")
        name = value.get("name")
        require(isinstance(name, str) and name and name not in result, f"{role}: empty/duplicate tensor name")
        shape = value.get("shape")
        require(isinstance(shape, list) and all(type(dim) is int and dim >= 0 for dim in shape),
                f"{role}/{name}: invalid shape")
        data = numbers(value.get("data"), math.prod(shape), f"{role}/{name}")
        dtype = value.get("dtype")
        if dtype == "float32":
            raw_bits = value.get("bits")
            require(isinstance(raw_bits, list) and len(raw_bits) == len(data)
                    and all(type(word) is int and 0 <= word < 2**32 for word in raw_bits),
                    f"{role}/{name}: missing/invalid lossless float32 bits")
            require(all(bits(number) == word for number, word in zip(data, raw_bits)),
                    f"{role}/{name}: float32 data/bits disagree")
            payload = raw_bits
        elif dtype == "int64":
            require(all(type(number) is int and -(2**63) <= number < 2**63 for number in data),
                    f"{role}/{name}: invalid int64 data")
            payload = data
        else:
            raise QualityError(f"{role}/{name}: unsupported dtype {dtype!r}")
        result[name] = {"name": name, "shape": shape, "dtype": dtype, "data": data, "payload": payload}
    return result


def same_contract(reference, candidate, role):
    require(set(reference) == set(candidate), f"{role}: original tensor names missing/added")
    for name, expected in reference.items():
        actual = candidate[name]
        require((expected["shape"], expected["dtype"]) == (actual["shape"], actual["dtype"]),
                f"{role}/{name}: original shape/dtype changed")


def same_inputs(reference, candidate, role):
    same_contract(reference, candidate, role)
    require(all(expected["payload"] == candidate[name]["payload"] for name, expected in reference.items()),
            f"{role}: prepared inputs differ bitwise")


def total_order(value):
    word = bits(value)
    return word ^ (0xFFFFFFFF if word >> 31 else 0x80000000)


def ranking(scores, allowed=None):
    allowed = range(len(scores)) if allowed is None else allowed
    return sorted(allowed, key=lambda index: (-total_order(scores[index]), index))


def numeric_errors(reference, candidate):
    require(len(reference) == len(candidate), "numeric comparison length mismatch")
    if not reference:
        return {"count": 0, "max_abs": 0.0, "rmse": 0.0, "range_normalized_rmse": None}
    differences = [actual - expected for expected, actual in zip(reference, candidate)]
    rmse = math.sqrt(math.fsum(value * value for value in differences) / len(differences))
    span = max(reference) - min(reference)
    return {"count": len(reference), "max_abs": max(abs(value) for value in differences),
            "rmse": rmse, "mean_abs": math.fsum(abs(value) for value in differences) / len(differences),
            "range_normalized_rmse": rmse / span if span else None}


def raw_errors(reference, candidate):
    return {name: numeric_errors(value["data"], candidate[name]["data"])
            for name, value in reference.items() if value["dtype"] == "float32"}


def parse_record(task, record, role):
    require(isinstance(record, dict) and record.get("task") == task, f"{role}: task identity mismatch")
    require(record.get("finite_outputs") is True, f"{role}: native finite-output check failed/missing")
    require(record.get("task_structure_valid") is True, f"{role}: native task structure failed/missing")
    require(type(record.get("repeat_content_exact")) is bool, f"{role}: repeat check missing")
    inputs = named_tensors(record.get("prepared_inputs"), f"{role}/inputs")
    require(inputs, f"{role}: prepared input snapshot missing")
    batch = record.get("batch")
    require(type(batch) is int and batch in ([1] if task == "mobilenet" else [1, 4]), f"{role}: unregistered batch")
    sequence = record.get("sequence_length")
    if task == "minilm":
        require(type(sequence) is int and sequence in [32, 128], f"{role}: unregistered sequence length")
        require("input_ids" in inputs and "attention_mask" in inputs, f"{role}: missing token IDs/mask")
        require(set(inputs) <= {"input_ids", "attention_mask", "token_type_ids"}, f"{role}: unknown token input")
        for name, tensor in inputs.items():
            require(tensor["dtype"] == "int64" and tensor["shape"] == [batch, sequence], f"{role}/{name}: token shape/dtype mismatch")
        require(all(value >= 0 for value in inputs["input_ids"]["data"]), f"{role}: negative token ID")
        mask = inputs["attention_mask"]["data"]
        require(all(value in [0, 1] for value in mask), f"{role}: nonbinary attention mask")
        require(all(sum(mask[row*sequence:(row+1)*sequence]) > 0 for row in range(batch)), f"{role}: empty token row")
    else:
        require(len(inputs) == 1 and next(iter(inputs.values()))["shape"] == [1, 3, 224, 224]
                and next(iter(inputs.values()))["dtype"] == "float32", f"{role}: classifier input contract mismatch")
    content = record.get("content")
    changed = record.get("changed_outputs")
    require(isinstance(changed, list), f"{role}: changed-output history missing")
    require(record["repeat_content_exact"] or changed, f"{role}: changed outputs were omitted")
    require(not record["repeat_content_exact"] or not changed, f"{role}: repeat flag contradicts changed-output history")
    snapshots = [("initial", content)]
    seen = set()
    total = len(record.get("warmup_ms", [])) + len(record.get("samples_ms", []))
    require(total > 0, f"{role}: request count missing")
    for change in changed:
        require(isinstance(change, dict), f"{role}: invalid changed-output history")
        iteration = change.get("iteration")
        require(type(iteration) is int and 0 < iteration < total and iteration not in seen,
                f"{role}: invalid/duplicate changed-output iteration")
        seen.add(iteration)
        snapshots.append((iteration, change.get("content")))
    parsed = []
    for iteration, current in snapshots:
        require(isinstance(current, dict), f"{role}: output snapshot missing")
        outputs = named_tensors(current.get("outputs"), f"{role}/outputs/{iteration}")
        require(outputs, f"{role}: original outputs missing")
        derived = current.get("derived")
        require(isinstance(derived, dict) and derived.get("task") == task, f"{role}: derived task output invalid")
        parsed.append({"iteration": iteration, "outputs": outputs, "derived": derived})
    return {"inputs": inputs, "snapshots": parsed, "batch": batch, "sequence_length": sequence}


def mobile_snapshot(snapshot, role):
    derived = snapshot["derived"]
    output = snapshot["outputs"].get(derived.get("score_output"))
    require(output is not None and output["dtype"] == "float32" and len(output["data"]) == 1000,
            f"{role}: complete classifier scores missing")
    order = derived.get("ranking")
    require(isinstance(order, list) and all(type(index) is int for index in order)
            and sorted(order) == list(range(1000)), f"{role}: incomplete/invalid classifier ranking")
    require(order == ranking(output["data"]), f"{role}: classifier ranking does not match full scores")
    return output["data"], order


def mini_snapshot(snapshot, parsed, role):
    batch, sequence = parsed["batch"], parsed["sequence_length"]
    derived = snapshot["derived"]
    output = snapshot["outputs"].get(derived.get("token_output"))
    require(output is not None and output["dtype"] == "float32" and len(output["shape"]) == 3
            and output["shape"][:2] == [batch, sequence] and output["shape"][2] > 0,
            f"{role}: complete token embedding output missing")
    hidden = output["shape"][2]
    embeddings, similarities, orders = (derived.get(key) for key in ("pooled_embeddings", "cosine_similarities", "ordered_neighbors"))
    require(isinstance(embeddings, list) and len(embeddings) == batch, f"{role}: incomplete pooled embeddings")
    for embedding in embeddings:
        numbers(embedding, hidden, f"{role}/pooled_embeddings")
    require(isinstance(similarities, list) and len(similarities) == batch, f"{role}: incomplete cosine matrix")
    require(isinstance(orders, list) and len(orders) == batch, f"{role}: incomplete neighbor rankings")
    for row, scores in enumerate(similarities):
        numbers(scores, batch, f"{role}/cosine_similarities")
        order = orders[row]
        allowed = [index for index in range(batch) if index != row]
        require(isinstance(order, list) and all(type(index) is int for index in order) and sorted(order) == allowed,
                f"{role}: incomplete/invalid neighbor ranking")
        require(order == ranking(scores, allowed), f"{role}: neighbor ranking does not match cosine matrix")
    return {"embeddings": embeddings, "scores": similarities, "orders": orders, "hidden": hidden}


def combine(verdicts):
    return "FAIL" if "FAIL" in verdicts else "UNPROVEN" if "UNPROVEN" in verdicts else "PASS"


def pair_checks(reference_scores, aa_scores, candidate_order, pairs, violation=None):
    positions = {index: position for position, index in enumerate(candidate_order)}
    ambiguous, failures = [], []
    ambiguous_count = failure_count = total = 0
    for left, right in pairs:
        total += 1
        margin = reference_scores[left] - reference_scores[right]
        noise = max((abs(margin - (scores[left] - scores[right])) for scores in aa_scores), default=0.0)
        row = {"left": left, "right": right, "cpu_margin": margin, "aa_uncertainty": noise}
        if margin <= noise:
            ambiguous_count += 1
            if len(ambiguous) < 24:
                ambiguous.append(row)
        elif (violation(left, right) if violation else positions[left] > positions[right]):
            failure_count += 1
            if len(failures) < 24:
                failures.append(row)
    return {"verdict": "FAIL" if failure_count else "UNPROVEN" if ambiguous_count else "PASS",
            "pairs_checked": total, "ambiguous_pair_count": ambiguous_count, "failed_pair_count": failure_count,
            "ambiguous_pairs": ambiguous, "failed_pairs": failures,
            "detail_limit": "First24 pairs shown; counts include every checked pair."}


def mobile_decision(reference, aa, candidate):
    scores, order = reference
    actual_scores, actual_order = candidate
    aa_scores = [row[0] for row in aa]
    expected_top, actual_top = set(order[:5]), set(actual_order[:5])
    first = pair_checks(scores, aa_scores, actual_order, ((order[0], other) for other in order[1:]),
                        lambda left, right: actual_order[0] == right)
    top5 = pair_checks(scores, aa_scores, actual_order, ((inside, outside) for inside in order[:5] for outside in order[5:]),
                       lambda left, right: left not in actual_top and right in actual_top)
    return {"verdict": combine([first["verdict"], top5["verdict"]]), "top1": first, "top5": top5,
            "top1_exact": order[0] == actual_order[0], "top5_set_exact": expected_top == actual_top,
            "ranking_exact": order == actual_order,
            "ranking_changed_positions": sum(left != right for left, right in zip(order, actual_order)),
            "score_errors": numeric_errors(scores, actual_scores),
            "decision_signature": {"task": "mobilenet", "top1": actual_order[0], "top5_set": sorted(actual_top)}}


def dot_f32(left, right):
    total = 0.0
    for a, b in zip(left, right):
        total = f32(total + f32(a * b))
    return total


def miniature_decision(reference, aa, candidate, sequence, gallery=None):
    if gallery is None:
        cpu_scores, actual_scores = reference["scores"], candidate["scores"]
        orders = reference["orders"]
        actual_orders = candidate["orders"]
        aa_scores = [row["scores"] for row in aa]
        query_indices = list(range(len(cpu_scores)))
        gallery_kind = "request_batch4"
    else:
        reference_gallery, repeated_galleries = gallery
        other_indices = list(range(1, len(reference_gallery)))
        require(len(other_indices) == 3, "gallery must contain the other three registered sentences")
        cpu_scores = [[dot_f32(reference["embeddings"][0], value) for value in reference_gallery]]
        actual_scores = [[dot_f32(candidate["embeddings"][0], value) for value in reference_gallery]]
        orders = [ranking(cpu_scores[0], other_indices)]
        actual_orders = [ranking(actual_scores[0], other_indices)]
        aa_scores = [[[dot_f32(row["embeddings"][0], value) for value in current_gallery]]
                     for row in aa for current_gallery in repeated_galleries]
        query_indices = [0]
        gallery_kind = "fixed_cpu_batch4"
    checks = []
    for row, order in enumerate(orders):
        check = pair_checks(cpu_scores[row], [values[row] for values in aa_scores], actual_orders[row],
                            ((left, right) for position, left in enumerate(order) for right in order[position+1:]))
        check["query_sentence_index"] = query_indices[row]
        checks.append(check)
    return {"verdict": combine([row["verdict"] for row in checks]), "queries": checks,
            "ordered_neighbors_exact": orders == actual_orders,
            "pooled_embedding_errors": numeric_errors([v for row in reference["embeddings"] for v in row],
                                                       [v for row in candidate["embeddings"] for v in row]),
            "cosine_errors": numeric_errors([v for row in cpu_scores for v in row], [v for row in actual_scores for v in row]),
            "decision_signature": {"task": "minilm", "ordered_neighbors": actual_orders,
                                   "query_sentence_indices": query_indices, "gallery": gallery_kind,
                                   "sequence_length": sequence},
            "decision_scores": actual_scores}


def compare_records(task, reference_record, repeat_record, candidate_record, gallery_record=None):
    """Compare complete records; gallery may be a CPU batch4 record or an A/A pair.

    gallery_record={"reference":record,"repeat":record} additionally measures
    gallery A/A noise. A single record defines a frozen CPU gallery; query A/A
    uncertainty still applies. Every retained changed-output snapshot is checked.
    """
    result = {"task": task, "verdict": "UNPROVEN", "checks": {}, "snapshot_decisions": [],
              "raw_output_errors": [], "decision_signature": None,
              "limitations": ["Fixture task-decision agreement only; not corpus accuracy or general task-quality noninferiority.",
                              "Raw/pooled numerical drift is diagnostic; no candidate-derived tolerance is used.",
                              "CPU A/A ambiguous decisions are UNPROVEN, even when candidate order matches.",
                              "Cross-batch/padding consistency requires the suite orchestrator's separate aggregate check."]}
    role = "reference"
    try:
        require(task in ["mobilenet", "minilm"], "unsupported held-out task")
        require(isinstance(reference_record, dict) and isinstance(repeat_record, dict), "CPU control record missing/invalid")
        require(reference_record.get("device") == "cpu" and repeat_record.get("device") == "cpu", "reference/repeat must be CPU controls")
        reference = parse_record(task, reference_record, "reference")
        role = "repeat"
        repeat = parse_record(task, repeat_record, "repeat")
        require((reference["batch"], reference["sequence_length"]) == (repeat["batch"], repeat["sequence_length"]), "CPU A/A case mismatch")
        same_inputs(reference["inputs"], repeat["inputs"], "CPU A/A")
        cpu_snapshots = reference["snapshots"] + repeat["snapshots"]
        expected_outputs = cpu_snapshots[0]["outputs"]
        for snapshot in cpu_snapshots:
            same_contract(expected_outputs, snapshot["outputs"], "CPU A/A outputs")
        source_key = "score_output" if task == "mobilenet" else "token_output"
        expected_source = cpu_snapshots[0]["derived"].get(source_key)
        require(all(snapshot["derived"].get(source_key) == expected_source for snapshot in cpu_snapshots),
                "CPU A/A task postprocessing selected different original outputs")
        role = "candidate"
        candidate = parse_record(task, candidate_record, "candidate")
        require((reference["batch"], reference["sequence_length"]) == (candidate["batch"], candidate["sequence_length"]), "candidate case mismatch")
        same_inputs(reference["inputs"], candidate["inputs"], "candidate")
        for snapshot in candidate["snapshots"]:
            same_contract(expected_outputs, snapshot["outputs"], "candidate outputs")
            result["raw_output_errors"].append({"iteration": snapshot["iteration"], "outputs": raw_errors(expected_outputs, snapshot["outputs"])})
        require(all(snapshot["derived"].get(source_key) == expected_source for snapshot in candidate["snapshots"]),
                "candidate task postprocessing selected a different original output")
        result["checks"].update({"original_output_contract": True, "prepared_inputs_bitwise_exact": True,
                                  "finite_all_snapshots": True, "complete_changed_output_history": True})
        gallery = None
        if task == "mobilenet":
            role = "reference"
            cpu = [mobile_snapshot(snapshot, "CPU") for snapshot in cpu_snapshots]
            role = "candidate"
            actual = [mobile_snapshot(snapshot, "candidate") for snapshot in candidate["snapshots"]]
            decisions = [mobile_decision(cpu[0], cpu, snapshot) for snapshot in actual]
        else:
            role = "reference"
            cpu = [mini_snapshot(snapshot, reference, "CPU") for snapshot in cpu_snapshots]
            role = "candidate"
            actual = [mini_snapshot(snapshot, candidate, "candidate") for snapshot in candidate["snapshots"]]
            if reference["batch"] == 1:
                if gallery_record is None:
                    result["reason"] = "Singleton query has no distinct alternatives; matching CPU batch4 gallery is required."
                    result["checks"]["distinct_sentence_alternatives"] = False
                    return result
                role = "gallery"
                require(isinstance(gallery_record, dict), "gallery record missing/invalid")
                records = [gallery_record["reference"], gallery_record["repeat"]] if "reference" in gallery_record else [gallery_record]
                galleries = []
                gallery_inputs = None
                gallery_outputs = None
                for record in records:
                    require(isinstance(record, dict), "gallery control record missing/invalid")
                    require(record.get("device") == "cpu", "gallery must be a CPU control")
                    current = parse_record(task, record, "gallery")
                    require(current["batch"] == 4 and current["sequence_length"] == reference["sequence_length"], "gallery batch/padding mismatch")
                    require(set(current["inputs"]) == set(reference["inputs"]), "gallery input contract mismatch")
                    for name, tensor in reference["inputs"].items():
                        require(current["inputs"][name]["payload"][:reference["sequence_length"]] == tensor["payload"], "gallery/query first sentence inputs differ")
                    if gallery_inputs is None:
                        gallery_inputs = current["inputs"]
                        gallery_outputs = current["snapshots"][0]["outputs"]
                    else:
                        same_inputs(gallery_inputs, current["inputs"], "gallery A/A")
                    for snapshot in current["snapshots"]:
                        same_contract(gallery_outputs, snapshot["outputs"], "gallery A/A outputs")
                        require(snapshot["derived"].get(source_key) == expected_source,
                                "gallery/query task postprocessing selected different original outputs")
                    galleries += [mini_snapshot(snapshot, current, "gallery")["embeddings"] for snapshot in current["snapshots"]]
                require(all(len(row) == cpu[0]["hidden"] for current in galleries for row in current), "gallery embedding dimensions mismatch")
                gallery = galleries[0], galleries
                result["checks"]["distinct_sentence_alternatives"] = True
                result["checks"]["gallery_aa_measured"] = len(records) > 1
            role = "candidate"
            decisions = [miniature_decision(cpu[0], cpu, snapshot, reference["sequence_length"], gallery) for snapshot in actual]
        for snapshot, decision in zip(candidate["snapshots"], decisions):
            result["snapshot_decisions"].append({"iteration": snapshot["iteration"], **decision})
        result["decision_signature"] = decisions[0]["decision_signature"]
        result["verdict"] = combine([decision["verdict"] for decision in decisions])
        result["reason"] = {"PASS": "All registered fixture decisions agree beyond measured CPU A/A ambiguity.",
                            "FAIL": "At least one unambiguous fixture task decision changed.",
                            "UNPROVEN": "CPU A/A ambiguity prevents a strict task-decision verdict."}[result["verdict"]]
    except (QualityError, KeyError, TypeError, ValueError, OverflowError, IndexError, struct.error) as error:
        result["verdict"] = "FAIL" if role == "candidate" else "UNPROVEN"
        result["reason"] = f"{role} integrity: {error}"
        result["checks"][f"{role}_integrity"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["mobilenet", "minilm"])
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--gallery-repeat", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    def read(path):
        return json.loads(path.read_text())
    gallery = read(args.gallery) if args.gallery else None
    if args.gallery_repeat:
        if gallery is None:
            parser.error("--gallery-repeat requires --gallery")
        gallery = {"reference": gallery, "repeat": read(args.gallery_repeat)}
    result = compare_records(args.task, read(args.reference), read(args.repeat), read(args.candidate), gallery)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return {"PASS": 0, "FAIL": 1, "UNPROVEN": 2}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
