"""Combine the completed blinded review with bound frozen fixture checks.

Run only after the independent public-only reviewer has recorded observations.
No native inference, image selection, metric threshold changes or summary edits.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'registered-v14-default'
PACKET = ROOT / 'v14-depth-review'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


manifest = read(PACKET / 'manifest.json')
method = read(PACKET / 'method.json')
review = read(PACKET / 'public/review.json')
require(review['verdict'] == 'PASS' and review['reviewer'] and review['reviewed_utc'], 'completed independent review missing')
require('public panels and review.json only' in review['reviewer'] and 'blinded' in review['reviewer'], 'public-only blinded scope missing')
require(review['policy'] == method['policy'] and review['track'] == method['track'] == 'default-proof', 'review policy/track differs')
review_sha_before_unblinding = sha(PACKET / 'public/review.json')
# Roles are read only after a completed blinded review has been verified above.
unblinding = read(PACKET / 'private/unblinding.json')
require(sha(PACKET / 'method.json') == manifest['method_sha256'] == unblinding['method_sha256'] == sha(RUN / 'depth-review-method.json'), 'depth method changed')
require(manifest['helper_sha256'] == unblinding['helper_sha256'] == sha(ROOT / 'prepare_depth_default_review.py'), 'depth helper changed')
require(manifest['plan_sha256'] == method['plan_sha256'] == sha(RUN / 'plan.json'), 'depth plan binding changed')
require(manifest['bindings']['valid'] and not manifest['problems'], 'depth packet binding or checkpoint issue')
require(manifest['default_proof_completion']['summary_sha256'] == sha(RUN / 'default-proof-summary.json'), 'completed default summary changed')
summary = read(RUN / 'default-proof-summary.json')
require(summary['stage_complete'] and summary['all_six_models_complete'] and summary['comparison_protocol_integrity'] and
        all(summary[key]['valid'] for key in ('bindings_before', 'bindings_after', 'current_integrity')), 'incomplete or invalid comparison')
panels = {row['panel_id']: row for row in unblinding['panels']}
reviewed = {row['panel_id']: row for row in review['panels']}
require(len(panels) == len(unblinding['panels']) == len(reviewed) == len(review['panels']) and set(panels) == set(reviewed), 'missing/duplicate/unreviewed panels')
require(review['global_checkpoint_issues'] == 0, 'reviewed global checkpoint issues')
cases = []
expected_cases = method['scope']['cases']
require([row['case'] for row in manifest['cases']] == expected_cases, 'depth case coverage changed')
for case in manifest['cases']:
    name = case['case']
    require(not case['issues'] and case['unrenderable_distinct_maps'] == 0 and case['candidate_occurrences'] == 6,
            f'missing or unrenderable depth outcomes: {name}')
    require(len(case['region_screen']) == 6, f'missing depth rounds: {name}')
    for result in case['region_screen']:
        check = result['result']
        require(all(row['task_decisions_pass'] for group in ('cpu_aa', 'candidate_checks') for row in check[group]),
                f'CPU A/A or candidate region/structure failed: {name}')
    case_panels = [row for row in panels.values() if row['case'] == name]
    require(set(case['panels']) == {row['panel_id'] for row in case_panels} and len(case_panels) == case['distinct_candidate_maps'],
            f'distinct map coverage differs: {name}')
    seen_occurrences = set()
    for panel in case_panels:
        identifier = panel['panel_id']
        require(sha(PACKET / 'public' / f'panel-{identifier}.png') == panel['panel_sha256'], 'reviewed panel changed')
        decision = reviewed[identifier]
        require(decision['same_quality_small_differences'] is True and decision['missing_structure'] is False and
                decision['changed_boundaries'] is False and decision['distortions_or_artifacts'] is False and decision['notes'],
                'independent visual concern or unresolved panel')
        require(panel['cpu_is'] in ('A', 'B'), 'invalid blinded role key')
        occurrences = [panel['reference']['occurrence'], *panel['candidate']['occurrences']]
        for occurrence in occurrences:
            checkpoint = Path(occurrence['checkpoint'])
            require(checkpoint.is_relative_to(RUN) and sha(checkpoint / 'record.json') == occurrence['record_sha256'] and
                    sha(checkpoint / 'native.json.gz') == occurrence['native_artifact_sha256'], 'reviewed raw map checkpoint changed')
        seen_occurrences.update((row['checkpoint'], row['iteration']) for row in panel['candidate']['occurrences'])
    require(len(seen_occurrences) == case['candidate_occurrences'], f'candidate occurrence coverage differs: {name}')
    cases.append(dict(case=name,verdict='PASS',candidate_occurrences=case['candidate_occurrences'],
                      distinct_maps=case['distinct_candidate_maps'],panels=case['panels']))
require(all(model['quality'] == 'PASS' for task, model in summary['models'].items() if task != 'depth'), 'other fixture quality is incomplete')
require(sha(PACKET / 'public/review.json') == review_sha_before_unblinding, 'review changed during synthesis')
result = dict(schema='mesh-onnx.depth-fixture-quality-synthesis.v1', depth_fixture_quality='PASS',
    suite_fixture_task_agreement='PASS', cases=cases, source_sha256=summary['source_sha256'],
    plan_sha256=sha(RUN / 'plan.json'), completed_summary_sha256=sha(RUN / 'default-proof-summary.json'),
    packet_manifest_sha256=sha(PACKET / 'manifest.json'), method_sha256=sha(PACKET / 'method.json'),
    blinded_review_sha256=review_sha_before_unblinding, unblinding_sha256=sha(PACKET / 'private/unblinding.json'),
    synthesis_source_sha256=sha(__file__), reviewer=review['reviewer'], reviewed_utc=review['reviewed_utc'],
    limits=['Fixed fixture decision and agent visual structural agreement only; no labeled or broad accuracy claim.',
            'Numerical RMSE/max errors and contrast boost are diagnostics, not acceptance thresholds.',
            'Original default comparison summary is retained unchanged; this is the later independent quality supplement.',
            'Hardware attribution, fallback and goal completion are separate gates.'])
with (PACKET / 'quality-synthesis.json').open('x') as stream:
    json.dump(result,stream,sort_keys=True,indent=2);stream.write('\n')
print('| Depth case | Combined fixture quality |')
print('|---|---|')
for case in cases:print(f"| {case['case']} | PASS |")
