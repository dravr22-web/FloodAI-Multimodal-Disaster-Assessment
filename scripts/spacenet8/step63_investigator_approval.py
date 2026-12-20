#!/usr/bin/env python3
"""Flood AI Step 63: record investigator's chat approval and prepare independent review.

NO training, inference, Germany manifest/tile access, signing, or automatic authorization.

Commands (Anaconda Prompt):
    python step63_investigator_approval.py --preflight
    python step63_investigator_approval.py --create
    python step63_investigator_approval.py --verify

Offline testing:
    python step63_investigator_approval.py --preflight --inputs-dir /path/to/flat/json
    python step63_investigator_approval.py --create --inputs-dir /path/to/flat/json --output-dir /path/to/out
    python step63_investigator_approval.py --verify --inputs-dir /path/to/flat/json --output-dir /path/to/out
"""
from __future__ import annotations

import argparse
import datetime as datetime
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_ROOT = Path(r'E:\Flood_AI')
REPORTS = {
    'step57_lock': 'results/spacenet8_step57_candidate_lock/step57_candidate_lock.json',
    'step60': 'results/spacenet8_step60_numerical_overlap/step60_report.json',
    'step61': 'results/spacenet8_step61_scientific_review/step61_report.json',
    'step62': 'results/spacenet8_step62_external_review/step62_report.json',
}
FLAT = {
    'step57_lock': 'step57_candidate_lock.json',
    'step60': 'step60_report.json',
    'step61': 'step61_report.json',
    'step62': 'step62_report.json',
}
DEFAULT_OUTPUT = 'results/spacenet8_step63_investigator_approval'
THRESHOLD_ORDER = [
    'benchmark_nonflood_building', 'benchmark_flood_building',
    'benchmark_nonflood_road', 'benchmark_flood_road',
]
APPROVAL_CONTEXT = ('User explicitly said "approve" on 2026-11-21 in the '
                    'Flood AI project chat, and subsequently requested Step 63.')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return data


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite immutable output: {path}')
    tmp = path.with_name(path.name + '.tmp')
    try:
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def encode_json(data: dict) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


def resolve(args):
    root = Path(args.project_root)
    if args.inputs_dir:
        paths = {k: Path(args.inputs_dir) / filename for k, filename in FLAT.items()}
    else:
        paths = {k: root / filename for k, filename in REPORTS.items()}
    output = Path(args.output_dir) if args.output_dir else root / DEFAULT_OUTPUT
    return paths, output


def audit(paths):
    objects = {}
    checks = []

    def check(name, passed, evidence):
        checks.append({'check': name, 'result': 'PASS' if passed else 'FAIL', 'evidence': evidence})

    for label, path in paths.items():
        try:
            objects[label] = load_json(path)
            check('read_' + label, True, str(path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            check('read_' + label, False, str(exc))
    if len(objects) != len(paths):
        return objects, checks

    lock, s60, s61, s62 = (objects[key] for key in ('step57_lock', 'step60', 'step61', 'step62'))
    check('expected_stage_numbers',
          (lock.get('stage'), s60.get('stage'), s61.get('stage'), s62.get('stage')) == (57, 60, 61, 62),
          'Expected stages 57, 60, 61, 62')
    check('step62_complete_checks',
          s62.get('status') == 'UNSIGNED_REVIEW_PACKAGE_READY_NOT_AUTHORIZED'
          and len(s62.get('checks', [])) == 30
          and all(x.get('result') == 'PASS' for x in s62.get('checks', []))
          and not s62.get('integrity_failures'),
          'Step 62 has 30 passing checks and zero failures')
    check('step62_direct_inputs_consistent',
          all(s62.get('source_sha256', {}).get('lock' if key == 'step57_lock' else key) == sha256(paths[key])
              for key in ('step57_lock', 'step60', 'step61')),
          'Check Step 62 source SHA-256 for lock, Step 60 and Step 61')
    check('candidate_has_not_been_authorized',
          lock.get('authorization', {}).get('external_test_authorized') is False
          and s60.get('external_test_authorized') is False
          and s61.get('external_test_authorized') is False
          and s62.get('external_test_authorized') is False,
          'Any unexpected previous authorization requires manual investigation')
    check('no_germany_access_reported',
          lock.get('authorization', {}).get('germany_test_accessed') is False
          and s60.get('external_test_accessed') is False
          and s61.get('external_test_accessed') is False
          and s62.get('external_data_accessed') is False,
          'All input evidence must report external data untouched')
    check('reviewer_unsigned',
          s62.get('reviewer_signature_present') is False
          and s62.get('human_review_decision') == 'PENDING_NOT_SIGNED'
          and s61.get('human_review_decision') == 'PENDING_NOT_SIGNED',
          'Independent reviewer has not signed')
    cp = lock.get('model', {}).get('checkpoint_sha256')
    check('checkpoint_sha256_consistency',
          cp == s60.get('integrity_sha256', {}).get('checkpoint') ==
          s62.get('candidate', {}).get('checkpoint_sha256'),
          'Checkpoint SHA-256 must match in Steps 57, 60, 62')
    check('model_epoch_7',
          lock.get('model', {}).get('checkpoint_epoch') ==
          s60.get('locked_model_checkpoint_epoch') ==
          s62.get('candidate', {}).get('checkpoint_epoch') == 7,
          'Epoch 7')
    thresholds = lock.get('predictor', {}).get('thresholds', {})
    check('locked_thresholds_unchanged',
          [thresholds.get(k) for k in THRESHOLD_ORDER] == [0.9, 0.2, 0.8, 0.7]
          and thresholds == s60.get('locked_thresholds') == s62.get('candidate', {}).get('thresholds'),
          'Thresholds in fixed channel order [0.9, 0.2, 0.8, 0.7]')
    check('locked_flood_priority_rule',
          lock.get('predictor', {}).get('rule') ==
          s60.get('locked_predictor_rule') == s62.get('candidate', {}).get('policy') == 'flood_priority',
          'Flood-priority rule')
    check('macro_iou_and_samples_consistent',
          abs(s60.get('macro_iou', -1) - 0.259445381662112) < 1e-12
          and abs(s62.get('candidate', {}).get('macro_iou_louisiana_validation_only', -1) - s60.get('macro_iou', 0)) < 1e-12
          and s60.get('validation_tiles_processed') == s62.get('candidate', {}).get('validation_tiles') == 1005
          and s60.get('validation_sources_analyzed') == s62.get('candidate', {}).get('validation_sources') == 113,
          'Reported Louisiana-only validation matches')
    check('review_caveats_documented',
          all(k in s62.get('unresolved_scientific_limitations', {})
              for k in ['acquisition_independence','nonflood_labels','validation_selection','precision','preprocessing','category_overlap','human_review']),
          'Scientific limitations cannot be silently dropped')
    return objects, checks


def review_template(report):
    return f'''# Step 63 — Independent External-Evaluation Decision Form

**CURRENT STATUS: UNSIGNED. EXTERNAL TEST NOT AUTHORIZED.**

This document must be completed by an actual independent reviewer. The project investigator's approval recorded in Step 63 is **not** independent review authorization.

## Evidence reviewed

- Step 62 report SHA-256: `{report['input_hashes']['step62']}`
- Step 57 checkpoint SHA-256: `{report['candidate']['checkpoint_sha256']}`
- Fixed checkpoint: Step 51, epoch 7
- Fixed inference: CUDA FP16 autocast, shared Siamese Swin-T, four output channels
- Fixed decision: flood priority; thresholds `[0.90, 0.20, 0.80, 0.70]`
- Validation: Louisiana (1,005 tiles, 113 source images), macro IoU 25.94%, selected on the same validation set
- Germany data: NOT accessed during Steps 57–63

## Limitations requiring explicit reviewer consideration

1. Louisiana split is geographically disjoint; verified independent satellite acquisitions are **not** established.
2. Benchmark nonflood outputs include unknown-status label conventions; verified negatives cannot be claimed.
3. Model and threshold selection used Louisiana validation, so its IoU is optimistically selected.
4. Numerical sensitivity: Step 60 observed 12 FP16/FP32 pixel disagreements on one tile.
5. Building–road cross-category overlap is nonzero (6,952 validation pixels).
6. This is benchmark flood-status segmentation, not direct causal flood-damage certification.

## Independent review decision — blank until completed by reviewer

- Decision: [ ] APPROVE WITH QUALIFICATIONS   [ ] DEFER PENDING EVIDENCE   [ ] REJECT
- Explicitly authorize one-time Germany evaluation: [ ] YES  [ ] NO
- Reviewer full name:
- Reviewer institution / role:
- Reviewer independence / conflicts declaration:
- Date (YYYY-MM-DD):
- Evidence examined:
- Scientific rationale and qualifications:
- Signature (manual / externally verifiable):

No script in this package accepts, simulates, or inserts an independent reviewer signature. If a reviewer signs and approves, preserve that decision separately and verify it before any one-time Germany evaluation.
'''


def investigator_record(report):
    return f'''# Step 63 — Project Investigator Approval Record

**Investigator intent:** Approves preparing Step 63 and proceeding toward a proposed one-time external evaluation, subject to independent scientific review.

**Evidence of intent:** {APPROVAL_CONTEXT}

**Identity/signature:** Not independently authenticated; no investigator's legal name or handwritten signature is asserted by this script.

**Frozen predictor:** Step 51 checkpoint epoch 7 (SHA-256 `{report['candidate']['checkpoint_sha256']}`); four thresholds `[0.90, 0.20, 0.80, 0.70]`, flood priority.

**Technical evidence:** Step 62 report checksum `{report['input_hashes']['step62']}`; 30/30 input checks passed there; Step 63 confirms consistency.

**Investigator approval does not equal independent reviewer authorization.** Germany external test remains unauthorized in this package. Review the separate unsigned form and obtain the real independent decision before accessing Germany data.

**No training, inference, external-data access, or model-selection changes were performed by this step.**
'''


def make_report(objects, checks, paths):
    lock, s60, s62 = (objects[k] for k in ('step57_lock', 'step60', 'step62'))
    return {
        'stage': 63,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'INVESTIGATOR_INTENT_RECORDED_INDEPENDENT_REVIEW_PENDING',
        'checks': checks,
        'integrity_failures': [],
        'input_hashes': {k: sha256(p) for k, p in paths.items()},
        'investigator_approval': {
            'intent_reported_in_chat': True,
            'source': APPROVAL_CONTEXT,
            'independently_authenticated': False,
            'manual_signature_provided': False,
            'scope': 'Approve Step 63 preparation and proposed evaluation subject to independent review',
        },
        'independent_review': {
            'decision': 'PENDING_NOT_SIGNED',
            'reviewer_identity_verified': False,
            'reviewer_signature_present': False,
        },
        'external_test_authorized': False,
        'germany_data_accessed': False,
        'training_performed': False,
        'inference_performed': False,
        'checkpoint_or_policy_modified': False,
        'candidate': {
            'checkpoint_epoch': 7,
            'checkpoint_sha256': lock['model']['checkpoint_sha256'],
            'rule': 'flood_priority',
            'thresholds': lock['predictor']['thresholds'],
            'inference_precision': 'CUDA FP16 autocast (proposed, not yet externally run)',
            'louisiana_validation_only_macro_iou': s60['macro_iou'],
            'louisiana_validation_tiles': s60['validation_tiles_processed'],
            'louisiana_validation_sources': s60['validation_sources_analyzed'],
        },
        'limitations': s62['unresolved_scientific_limitations'],
        'next_action': 'Obtain and independently verify signed reviewer decision; no Germany access until then',
    }


def verify_output(paths, out):
    integrity_path = out / 'step63_integrity.json'
    report_path = out / 'step63_report.json'
    decision_path = out / 'STEP63_UNSIGNED_INDEPENDENT_REVIEW.md'
    approval_path = out / 'STEP63_INVESTIGATOR_APPROVAL.md'
    integrity = load_json(integrity_path)
    report = load_json(report_path)
    expected = {
        'step63_report.json': report_path,
        'STEP63_UNSIGNED_INDEPENDENT_REVIEW.md': decision_path,
        'STEP63_INVESTIGATOR_APPROVAL.md': approval_path,
    }
    errors = []
    for name, path in expected.items():
        if not path.is_file() or integrity.get('output_sha256', {}).get(name) != sha256(path):
            errors.append('Missing or changed: ' + name)
    for k, p in paths.items():
        if not p.is_file() or report.get('input_hashes', {}).get(k) != sha256(p):
            errors.append('Input changed: ' + k)
    _, checks = audit(paths)
    if any(c['result'] != 'PASS' for c in checks):
        errors.append('Upstream validation no longer passes')
    if report.get('external_test_authorized') is not False or report.get('independent_review', {}).get('decision') != 'PENDING_NOT_SIGNED':
        errors.append('Unexpected authorization in Step 63 report')
    if errors:
        print('STEP 63 VERIFY FAIL\n' + '\n'.join(errors))
        return False
    print('STEP 63 VERIFY PASS: output hashes and source inputs unchanged; Germany remains unauthorized.')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--create', action='store_true')
    mode.add_argument('--verify', action='store_true')
    parser.add_argument('--project-root', default=str(DEFAULT_ROOT))
    parser.add_argument('--inputs-dir', default=None,
                        help='Optional flat directory of Step 57, 60, 61, 62 JSON reports for offline verification')
    parser.add_argument('--output-dir', default=None)
    args = parser.parse_args()
    paths, out = resolve(args)

    if args.verify:
        try:
            return 0 if verify_output(paths, out) else 2
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print('STEP 63 VERIFY ERROR:', exc)
            return 2
    objects, checks = audit(paths)
    failed = [c for c in checks if c['result'] != 'PASS']
    for check in checks:
        print(f"{'PASS' if check['result'] == 'PASS' else 'FAIL'} {check['check']}: {check['evidence']}")
    if failed:
        print(f'STEP 63 BLOCKED: {len(failed)} checks failed. No approval record created.')
        return 2
    print(f'STEP 63 PREFLIGHT PASS: {len(checks)} checks passed. No Germany access.')
    if args.preflight:
        return 0
    if out.exists() and any(out.iterdir()):
        print('STEP 63 CREATE BLOCKED: output directory already contains files; refusing overwrite:', out)
        return 2
    report = make_report(objects, checks, paths)
    payloads = {
        'step63_report.json': encode_json(report),
        'STEP63_INVESTIGATOR_APPROVAL.md': investigator_record(report),
        'STEP63_UNSIGNED_INDEPENDENT_REVIEW.md': review_template(report),
    }
    try:
        for name, content in payloads.items():
            write_once(out / name, content)
        integrity = {
            'stage': 63,
            'status': 'OUTPUT_CHECKSUM_RECORD',
            'output_sha256': {name: sha256(out / name) for name in payloads},
            'source_sha256': report['input_hashes'],
            'external_test_authorized': False,
        }
        write_once(out / 'step63_integrity.json', encode_json(integrity))
    except (OSError, ValueError) as exc:
        print('STEP 63 CREATE ERROR:', exc)
        return 2
    print('STEP 63 CREATED:', out)
    print('Independent review remains unsigned; external data access NOT authorized.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
