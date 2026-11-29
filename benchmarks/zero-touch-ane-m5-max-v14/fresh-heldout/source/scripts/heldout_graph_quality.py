"""Graph-record adapters for the exact frozen heldout decision checker.

Postprocessing is identical for CPU/ANE and outside every native graph timer.
The checker itself is imported unchanged and no numeric tolerance is introduced.
"""
import copy
import math
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def word(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def tensor_values(tensor):
    require(tensor.get('dtype') == 'float32', 'postprocessor requires original FP32 output')
    bits = tensor.get('bits')
    require(isinstance(bits, list) and len(bits) == math.prod(tensor['shape']), 'complete lossless output bits missing')
    require(all(type(value) is int and 0 <= value < 2**32 for value in bits), 'invalid output bits')
    values = [struct.unpack('<f', struct.pack('<I', value))[0] for value in bits]
    require(all(math.isfinite(value) for value in values), 'nonfinite output in task postprocessing')
    return values


def input_snapshots(bundle):
    result = copy.deepcopy(bundle['inputs'])
    for tensor in result:
        if tensor['dtype'] == 'float32':
            tensor['data'] = [f32(value) for value in tensor['data']]
            tensor['bits'] = [word(value) for value in tensor['data']]
    return result


def derive(kind, outputs, bundle, checker):
    """Preserve all outputs; choose only the prospectively bound output contract."""
    if kind == 'classifier':
        candidates = [tensor for tensor in outputs if tensor.get('dtype') == 'float32' and tensor.get('shape') == [1, 1000]]
        require(len(candidates) == 1, 'classifier needs one original FP32 [1,1000] output')
        tensor = candidates[0]
        values = tensor_values(tensor)
        return {'task': 'mobilenet', 'score_output': tensor['name'], 'ranking': checker.ranking(values)}
    require(kind == 'embedding', 'unknown graph-only postprocessing contract')
    inputs = {tensor['name']: tensor for tensor in bundle['inputs']}
    mask = inputs['attention_mask']
    batch, length = mask['shape']
    require(mask['dtype'] == 'int64' and all(value in (0, 1) for value in mask['data']), 'invalid attention mask')
    candidates = [tensor for tensor in outputs if tensor.get('dtype') == 'float32' and len(tensor.get('shape', [])) == 3 and tensor['shape'][:2] == [batch, length] and tensor['shape'][2] > 0]
    require(len(candidates) == 1, 'encoder needs one original FP32 [batch,sequence,hidden] output')
    tensor = candidates[0]
    hidden = tensor['shape'][2]
    values = tensor_values(tensor)
    pooled = []
    # Match examples/heldout_bench.rs scalar f32 multiply/add, mean, L2 norm,
    # divide and cosine reductions. No double-precision reduction or FMA.
    for row in range(batch):
        weights = mask['data'][row * length:(row + 1) * length]
        count = 0.0
        for weight in weights:
            count = f32(count + f32(weight))
        count = max(count, f32(1e-9))
        embedding = [0.0] * hidden
        for position, weight in enumerate(weights):
            offset = (row * length + position) * hidden
            for dimension in range(hidden):
                embedding[dimension] = f32(embedding[dimension] + f32(values[offset + dimension] * f32(weight)))
        embedding = [f32(value / count) for value in embedding]
        squares = 0.0
        for value in embedding:
            squares = f32(squares + f32(value * value))
        norm = max(f32(math.sqrt(squares)), f32(1e-12))
        pooled.append([f32(value / norm) for value in embedding])
    cosine = [[checker.dot_f32(left, right) for right in pooled] for left in pooled]
    neighbors = [checker.ranking(scores, [index for index in range(batch) if index != row]) for row, scores in enumerate(cosine)]
    return {'task': 'minilm', 'token_output': tensor['name'], 'pooled_embeddings': pooled,
            'cosine_similarities': cosine, 'ordered_neighbors': neighbors}


def adapt(native, bundle, kind, checker):
    inputs = input_snapshots(bundle)
    task = 'mobilenet' if kind == 'classifier' else 'minilm'
    batch = 1 if kind == 'classifier' else next(t['shape'][0] for t in inputs if t['name'] == 'attention_mask')
    sequence = None if kind == 'classifier' else next(t['shape'][1] for t in inputs if t['name'] == 'attention_mask')
    def snapshot(outputs):
        require(isinstance(outputs, list) and outputs, 'all original outputs missing')
        return {'outputs': copy.deepcopy(outputs), 'derived': derive(kind, outputs, bundle, checker)}
    initial = snapshot(native['content']['outputs'])
    changes = [{'iteration': change['iteration'], 'content': snapshot(change['outputs'])} for change in native['changed_outputs']]
    return {'task': task, 'heldout_graph_model': native.get('model'), 'device': native.get('device'),
            'batch': batch, 'sequence_length': sequence, 'prepared_inputs': inputs,
            'finite_outputs': native.get('finite_outputs'), 'task_structure_valid': True,
            'repeat_content_exact': native.get('repeat_content_exact'), 'warmup_ms': native.get('warmup_ms'),
            'samples_ms': native.get('samples_ms'), 'content': initial, 'changed_outputs': changes}


def derived_snapshots(adapted):
    return [{'iteration': 'initial', 'derived': adapted['content']['derived']}] + [
        {'iteration': change['iteration'], 'derived': change['content']['derived']} for change in adapted['changed_outputs']]


def compare(kind, reference, repeat, candidate, bundle, checker, gallery=None):
    """Adapt all retained snapshots, then delegate every decision to frozen code."""
    task = 'mobilenet' if kind == 'classifier' else 'minilm'
    try:
        left, again = adapt(reference, bundle, kind, checker), adapt(repeat, bundle, kind, checker)
    except Exception as error:
        return {'verdict': 'UNPROVEN', 'reason': f'CPU A/A adapter integrity: {type(error).__name__}: {error}', 'decision_signature': None, 'snapshot_decisions': []}
    try:
        right = adapt(candidate, bundle, kind, checker)
    except Exception as error:
        return {'verdict': 'FAIL', 'reason': f'candidate adapter integrity: {type(error).__name__}: {error}', 'decision_signature': None, 'snapshot_decisions': []}
    adapted_gallery = None
    if gallery is not None:
        try:
            gallery_reference, gallery_repeat, gallery_bundle = gallery
            adapted_gallery = {'reference': adapt(gallery_reference, gallery_bundle, kind, checker),
                               'repeat': adapt(gallery_repeat, gallery_bundle, kind, checker)}
        except Exception as error:
            return {'verdict': 'UNPROVEN', 'reason': f'CPU gallery adapter integrity: {type(error).__name__}: {error}', 'decision_signature': None, 'snapshot_decisions': []}
    result = checker.compare_records(task, left, again, right, adapted_gallery)
    result['postprocessed_reference_snapshots'] = derived_snapshots(left)
    result['postprocessed_repeat_snapshots'] = derived_snapshots(again)
    result['postprocessed_candidate_snapshots'] = derived_snapshots(right)
    if adapted_gallery is not None:
        result['postprocessed_gallery_snapshots'] = {key: derived_snapshots(value) for key, value in adapted_gallery.items()}
    result['adapter_limit'] = 'Frozen checker schema uses mobilenet for classifier decisions; original ResNet model/path/output names are unchanged. Graph-only input recipe is not an accuracy corpus.'
    return result


def cross_case(qualities, complete):
    """Same query-index/ranking consistency rule used by the frozen suite driver."""
    signatures = {}
    for value in qualities:
        for signature in [value.get('decision_signature'), *[row.get('decision_signature') for row in value.get('snapshot_decisions', [])]]:
            if signature and signature.get('task') == 'minilm':
                for query, neighbors in zip(signature.get('query_sentence_indices', []), signature.get('ordered_neighbors', [])):
                    signatures.setdefault(query, set()).add(tuple(neighbors))
    return {'verdict': 'FAIL' if any(len(rows) > 1 for rows in signatures.values()) else 'PASS' if set(signatures) == {0, 1, 2, 3} and complete else 'UNPROVEN',
            'decision_variants_by_query': {str(key): [list(row) for row in sorted(value)] for key, value in signatures.items()},
            'limit': 'Cross-batch/padding decision consistency only; numerical drift remains diagnostic and no tolerance is added.'}
