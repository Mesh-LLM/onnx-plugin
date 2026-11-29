"""Evidence-only interpretation of unavailable Core ML compute-plan usage.

No framework import, subprocess or device execution. Callers inject the exact
frozen provider join and qualified_checks functions used by their evidence run.
"""
from collections import Counter
from pathlib import PurePosixPath


HARDWARE_CHECKS = {'cpu_hardware_predictions_zero', 'ane_hardware_predictions_positive'}
STATIC_CHECKS = {'selected_threads_valid', 'cpu_trace_cpu_only', 'executed_coreml_events_present',
                 'all_executed_partitions_joined', 'ane_preferred_operations_present',
                 'no_gpu_or_unexpected_provider', 'compute_units_cpu_and_ane'}
LIMITS = [
    'Unavailable usage is UNASSIGNED: never CPU, ANE, zero cost, or proof of non-execution.',
    'Preferred devices are anticipated placement; supported devices are capabilities, not execution.',
    'Supported GPU capability alone is not GPU selection; an explicit preferred GPU or unrecognized device enum fails this assessment.',
    'Operation multisets preserve the old observable type/name/preference multiplicities; old ML Program output had no stable operation paths.',
    'All executed_* fields and unassigned executed_total/executed_by_type describe plan inventories inside model/partition tuples joined to provider execution, not proof that each individual operation executed.',
    'This assessment cannot quantify Core ML internal CPU fallback time, device utilization, or a device percentage.',
    'Placement reassessment alone never qualifies physical ANE activity, speed, task quality or goal completion.',
]


def _models(raw, label):
    if not isinstance(raw, dict) or not isinstance(raw.get('models'), list):
        raise ValueError(label + ': model list missing')
    result = {}
    for model in raw['models']:
        name = model.get('model')
        path = PurePosixPath(name) if isinstance(name, str) else None
        if not name or path.is_absolute() or '..' in path.parts or path.as_posix() != name:
            raise ValueError(label + ': invalid relative model path')
        if name in result or not isinstance(model.get('operations'), list):
            raise ValueError(label + ': duplicate model or missing operation list')
        result[name] = model
    if not result:
        raise ValueError(label + ': empty model inventory')
    return result


def _static(placement, qualified_checks, selected_valid):
    checks = dict(qualified_checks(placement, {'prediction_intervals': 0},
                                  {'prediction_intervals': 1}, selected_valid))
    if set(checks) != STATIC_CHECKS | HARDWARE_CHECKS or any(type(value) is not bool for value in checks.values()):
        raise ValueError('unsupported frozen qualified_checks contract')
    return {key: value for key, value in checks.items() if key not in HARDWARE_CHECKS}


def placement_assessment(raw, oldraw, provider_root, cpu_counts, *, joiner,
                         qualified_checks, selected_valid=True):
    """Return static evidence only; do not mask nil usage in the strict raw join.

    joiner(raw, provider_root, cpu_counts) must call the bound frozen
    core.join_placement(provider_helper, provider_root, raw, cpu_counts).
    Both joins and every frozen nonhardware check remain visible in the result.
    """
    errors, unassigned, per_model = [], [], {}
    preferred, supported = Counter(), Counter()
    schema_ok = True
    inventory_ok = True
    unsafe_preferred, unknown_supported = [], []
    unavailable_ok = True
    new_models, old_models = {}, {}
    try:
        new_models, old_models = _models(raw, 'new'), _models(oldraw, 'old')
        if raw.get('schema') != 'mesh-onnx.compute-plan-usage.v1':
            raise ValueError('new compute-plan usage schema differs')
        if raw.get('compute_units') != 'CPUAndNeuralEngine' or oldraw.get('compute_units') != raw.get('compute_units'):
            schema_ok = False
            errors.append('old/new compute-unit configurations differ or permit unsupported devices')
        if set(new_models) != set(old_models):
            inventory_ok = False
            errors.append('new/old exact compiled-model path sets differ')
        for name, model in new_models.items():
            paths = set()
            legacy = old_models.get(name, {}).get('operations', [])
            named = [isinstance(op, dict) and 'name' in op for op in legacy]
            if any(named) and not all(named):
                inventory_ok = False
                errors.append('unsupported mixed legacy operation naming: ' + name)
            use_names = bool(named) and all(named)
            new_counter, old_counter = Counter(), Counter()
            stats = {'available_preferred_counts': Counter(), 'unassigned_by_type': Counter(),
                     'supported_device_capabilities': Counter(), 'operation_count': len(model['operations'])}
            for op in legacy:
                if not isinstance(op, dict) or not isinstance(op.get('operation'), str) or not op['operation']:
                    raise ValueError('invalid legacy operation: ' + name)
                if op.get('preferred_device') not in ('cpu', 'ane', 'gpu', 'unknown'):
                    raise ValueError('unsupported legacy preferred device: ' + name)
                old_counter[(op['operation'], op.get('name') if use_names else None,
                             op['preferred_device'])] += 1
            for op in model['operations']:
                if not isinstance(op, dict) or not isinstance(op.get('operation'), str) or not op['operation']:
                    raise ValueError('invalid new operation: ' + name)
                path = op.get('structure_path')
                if not isinstance(path, str) or not path or path in paths:
                    raise ValueError('missing/duplicate structure path: ' + name)
                paths.add(path)
                if use_names and not isinstance(op.get('name'), str):
                    raise ValueError('legacy layer name missing: ' + name)
                available, device, capabilities = op.get('usage_available'), op.get('preferred_device'), op.get('supported_devices')
                if type(available) is not bool or not isinstance(capabilities, list) or not all(isinstance(x, str) for x in capabilities):
                    raise ValueError('invalid usage availability/capability schema: ' + name)
                if len(set(capabilities)) != len(capabilities):
                    raise ValueError('duplicate supported device: ' + name)
                identity = {'model': name, 'structure_path': path, 'operation': op['operation']}
                if 'name' in op:
                    identity['name'] = op['name']
                if not available:
                    if device != 'unavailable' or capabilities != []:
                        unavailable_ok = False
                        errors.append('unavailable usage must have preferred unavailable and supported []: ' + name + '/' + path)
                    unassigned.append(identity)
                    stats['unassigned_by_type'][op['operation']] += 1
                    old_device = 'unknown'
                else:
                    if device not in ('cpu', 'ane', 'gpu', 'unknown_enum'):
                        raise ValueError('unsupported preferred device value: ' + name + '/' + path)
                    if device not in ('cpu', 'ane'):
                        unsafe_preferred.append(dict(identity, preferred_device=device))
                    unknown_supported.extend(dict(identity, supported_device=x) for x in capabilities
                                             if x not in ('cpu', 'ane', 'gpu'))
                    if device not in capabilities:
                        errors.append('preferred device absent from supported capabilities: ' + name + '/' + path)
                        schema_ok = False
                    preferred[device] += 1
                    supported.update(capabilities)
                    stats['available_preferred_counts'][device] += 1
                    stats['supported_device_capabilities'].update(capabilities)
                    old_device = 'unknown' if device == 'unknown_enum' else device
                new_counter[(op['operation'], op.get('name') if use_names else None, old_device)] += 1
            if name in old_models and new_counter != old_counter:
                inventory_ok = False
                errors.append('operation/type/legacy-name/legacy-preference multiset differs: ' + name)
            per_model[name] = {key: dict(value) if isinstance(value, Counter) else value for key, value in stats.items()}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        schema_ok = False
        errors.append(type(error).__name__ + ': ' + str(error))
    joined, legacy_joined = {}, {}
    revised = {name: False for name in STATIC_CHECKS}
    old_checks = {name: False for name in STATIC_CHECKS}
    complete_static_contract = False
    try:
        joined = joiner(raw, provider_root, cpu_counts)
        legacy_joined = joiner(oldraw, provider_root, cpu_counts)
        revised = _static(joined, qualified_checks, selected_valid)
        old_checks = _static(legacy_joined, qualified_checks, selected_valid)
        complete_static_contract = True
        # Exactly one old predicate changes. The strict join itself is untouched:
        # unavailable and unknown_enum remain present in unknown_preferred_devices.
        revised['no_gpu_or_unexpected_provider'] = bool(
            not joined.get('gpu_ops') and not joined.get('unexpected_providers')
            and not unsafe_preferred and not unknown_supported and schema_ok and unavailable_ok)
    except Exception as error:
        errors.append('strict provider join: ' + type(error).__name__ + ': ' + str(error))
    integrity = {'usage_schema_valid': schema_ok,
                 'original_model_and_operation_multisets_preserved': inventory_ok,
                 'unavailable_usage_is_explicitly_unassigned': unavailable_ok,
                 'no_unrecognized_compute_device_enum': not unknown_supported and
                     not any(op['preferred_device'] == 'unknown_enum' for op in unsafe_preferred),
                 'strict_frozen_static_check_contract_available': complete_static_contract,
                 'assessment_errors_absent': not errors,
                 'unchanged_frozen_static_checks_preserved': all(revised[name] == old_checks[name]
                     for name in STATIC_CHECKS - {'no_gpu_or_unexpected_provider'})}
    executed = {row['compiled_model'] for row in joined.get('joined_models', [])}
    executed_unassigned = [op for op in unassigned if op['model'] in executed]
    assigned_executed = Counter()
    for name in executed:
        assigned_executed.update(per_model.get(name, {}).get('available_preferred_counts', {}))
    verdict = 'BOUND_PARTIAL_PLACEMENT' if all(value is True for value in revised.values()) and all(value is True for value in integrity.values()) else 'UNPROVEN'
    return {'schema': 'mesh-onnx.placement-usage-assessment.v1', 'verdict': verdict,
            'revised_static_checks': revised, 'old_strict_static_checks': old_checks,
            'assessment_integrity_checks': integrity,
            'joined_placement': joined, 'legacy_joined_placement': legacy_joined,
            'model_paths': sorted(new_models), 'per_model': per_model,
            'available_preferred_counts': dict(preferred),
            'executed_available_preferred_counts': dict(assigned_executed),
            'supported_device_capabilities': dict(supported),
            'unassigned_operations': {'total': len(unassigned), 'executed_total': len(executed_unassigned),
                'by_type': dict(Counter(op['operation'] for op in unassigned)),
                'executed_by_type': dict(Counter(op['operation'] for op in executed_unassigned)),
                'details': unassigned},
            'unsafe_preferred_operations': unsafe_preferred, 'unknown_supported_devices': unknown_supported,
            'errors': errors, 'hardware_evidence': 'UNPROVEN', 'speed_claim': 'UNPROVEN',
            'complete_internal_cpu_fallback_quantification': 'UNPROVEN', 'limits': LIMITS}
