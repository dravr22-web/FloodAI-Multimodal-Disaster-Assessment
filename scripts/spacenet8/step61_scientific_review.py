#!/usr/bin/env python3
"""Step 61: evidence-based, read-only scientific protocol review package.

Uses only Steps 57-60 JSON reports, never imports model code or reads Germany.
Produces a decision aid and unsigned human-review template; never authorizes tests.

Usage (Anaconda Prompt):
  python step61_scientific_review.py --preflight
  python step61_scientific_review.py --create
  python step61_scientific_review.py --verify

For offline evaluation of uploaded reports:
  python step61_scientific_review.py --preflight --inputs-dir C:\\path\\to\\reports
"""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys

FILES = {
    'lock': 'step57_candidate_lock.json',
    'step58': 'step58_report.json',
    'step59': 'step59_report.json',
    'step60': 'step60_report.json',
}
ORDER = ['benchmark_nonflood_building', 'benchmark_flood_building',
         'benchmark_nonflood_road', 'benchmark_flood_road']
EXPECTED_THRESHOLD = [0.9, 0.2, 0.8, 0.7]
TOL = 1e-10


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=TOL)


def checks_from_reports(data, paths):
    lock, s58, s59, s60 = (data[k] for k in FILES)
    checks = []

    def check(name, ok, observed=None, expected=None, severity='error'):
        checks.append({'name': name, 'result': 'PASS' if ok else 'FAIL',
                       'severity_if_failed': severity, 'observed': observed, 'expected': expected})

    check('stages_and_statuses', lock.get('stage') == 57 and s58.get('stage') == 58
          and s59.get('stage') == 59 and s60.get('stage') == 60,
          [lock.get('stage'), s58.get('stage'), s59.get('stage'), s60.get('stage')], [57,58,59,60])
    check('candidate_only_lock', lock.get('status') == 'CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST'
          and lock.get('immutable_candidate') is True)
    check('step58_lock_hash', s58.get('candidate_lock_sha256') == digest(paths['lock']),
          s58.get('candidate_lock_sha256'), digest(paths['lock']))
    check('step59_lock_hash', s59.get('input_sha256', {}).get('step57_lock') == digest(paths['lock']))
    check('step59_step58_hash', s59.get('input_sha256', {}).get('step58_report') == digest(paths['step58']))
    check('no_external_data_access_claim', all([
        lock.get('authorization', {}).get('germany_test_accessed') is False,
        s58.get('germany_test_accessed') is False,
        s59.get('germany_data_accessed') is False,
        s60.get('external_test_accessed') is False,
    ]))
    check('external_testing_not_authorized', all([
        lock.get('authorization', {}).get('external_test_authorized') is False,
        s58.get('external_test_authorized') is False,
        s59.get('external_test_authorized') is False,
        s60.get('external_test_authorized') is False,
    ]))
    check('publication_split_not_approved', all([
        lock.get('authorization', {}).get('publication_split_approved') is False,
        s58.get('scientific_publication_split_approved') is False,
        s59.get('publication_split_approved') is False,
        s60.get('scientific_publication_split_approved') is False,
    ]))
    check('no_training_in_audits', s58.get('training_performed') is False
          and s59.get('training_or_inference_performed') is False
          and s60.get('training_performed') is False)
    ck = lock.get('model', {}).get('checkpoint_sha256')
    check('checkpoint_sha256_across_reports', ck == s59.get('model_checkpoint_sha256')
          == s60.get('integrity_sha256', {}).get('checkpoint'))
    check('step60_checkpoint_epoch', s60.get('locked_model_checkpoint_epoch') == lock.get('model', {}).get('checkpoint_epoch') == 7)
    check('decision_rule', lock.get('predictor', {}).get('rule') == s59.get('locked_predictor', {}).get('rule')
          == s60.get('locked_predictor_rule') == 'flood_priority')
    locked_t = lock.get('predictor', {}).get('thresholds', {})
    step59_t = s59.get('locked_predictor', {}).get('thresholds', {})
    step60_t = s60.get('locked_thresholds', {})
    check('thresholds_consistent', all(k in locked_t and k in step59_t and k in step60_t and
          close(locked_t[k], EXPECTED_THRESHOLD[i]) and close(step59_t[k], EXPECTED_THRESHOLD[i])
          and close(step60_t[k], EXPECTED_THRESHOLD[i]) for i,k in enumerate(ORDER)))
    candidate = lock.get('validation_evidence', {}).get('macro_iou_candidate_validation_only')
    actual = s60.get('macro_iou')
    check('macro_iou_reproduced', actual is not None and candidate is not None
          and close(actual, candidate) and s60.get('step57_validation_reproduced') is True,
          actual, candidate)
    reference = lock.get('validation_evidence', {}).get('class_metrics_candidate_validation_only', {})
    seen = s60.get('per_class_metrics', {})
    check('class_counts_reproduced', all(
          cls in reference and cls in seen and all(
              reference[cls].get(key) == seen[cls].get(key) for key in ('tp','fp','fn','tn'))
          for cls in ORDER))
    check('within_pair_conflicts_zero', s60.get('within_pair_conflicts', {}) == {'building':0,'road':0})
    check('source_and_tile_counts_match', s60.get('validation_tiles_processed') == 1005
          and s60.get('validation_sources_analyzed') == 113
          and s59.get('validation_only', {}).get('tiles') == 1005
          and s59.get('validation_only', {}).get('sources') == 113)
    check('loader_sample_equivalence', bool(s60.get('loader_vs_npz_numeric_equivalence')) and
          all(x.get('pre_max_abs_difference') == 0 and x.get('post_max_abs_difference') == 0
              and x.get('labels_exact') is True and x.get('valid_mask_exact') is True
              for x in s60.get('loader_vs_npz_numeric_equivalence', [])))
    overlap = s60.get('cross_category_overlap', {})
    cnt = overlap.get('building_road_overlap_pixels')
    valid = overlap.get('valid_pixels')
    check('cross_category_overlap_arithmetic', isinstance(cnt, int) and isinstance(valid, int)
          and valid > 0 and 0 <= cnt <= valid and
          close(cnt / valid, overlap.get('building_road_overlap_fraction_of_valid', -1)),
          cnt, '0 <= overlap <= valid and fraction consistent')
    check('step38_code_hash', s59.get('step38_pin_extension_proposal', {}).get('verified_source', {}).get('sha256')
          == s60.get('step38_source_sha256')
          == s58.get('source_review', {}).get('tile_builder_unpinned_sha256'))
    check('scientific_limitations_retained', lock.get('authorization', {}).get('acquisition_independence_verified') is False
          and s58.get('human_review_required') is True
          and s60.get('human_protocol_review_required') is True
          and s59.get('human_review_decision') == 'PENDING_NOT_SIGNED')
    return checks


def assemble(data, paths):
    lock, s58, s59, s60 = (data[k] for k in FILES)
    checks = checks_from_reports(data, paths)
    failures = [c['name'] for c in checks if c['result'] != 'PASS']
    overlap = s60['cross_category_overlap']
    focus = {
        'acquisition_independence': 'UNVERIFIED: zero acquisition identity fields in 599 examined TIFF files; same acquisition-like prefix crosses Louisiana roles',
        'nonflood_labels': 'BENCHMARK CONVENTION: unknown flood status is mapped to nonflood; cannot claim verified negatives',
        'validation_selection': 'BIAS: checkpoint and policy were selected using Louisiana validation',
        'precision': 'FP16 and FP32 differed at 12 valid pixels on one tested tile; use a specified precision path',
        'category_overlap': f"DISCLOSE: {overlap['building_road_overlap_pixels']:,} building-road overlapping pixels of {overlap['valid_pixels']:,} valid",
        'preprocessing': 'SAMPLED: 8 tiles matched loader-to-NPZ numerically; not a full cross-platform reproducibility study',
        'human_review': 'PENDING: independent reviewer must assess evidence and separately decide whether one-time test is warranted',
    }
    return {
        'stage': 61,
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'status': 'INTEGRITY_MISMATCH_HUMAN_REVIEW_REQUIRED' if failures else 'EVIDENCE_PACKAGE_READY_HUMAN_REVIEW_REQUIRED',
        'mode': 'READ_ONLY_REPORT_REVIEW',
        'external_test_authorized': False,
        'external_test_accessed': False,
        'training_or_inference_performed': False,
        'human_review_decision': 'PENDING_NOT_SIGNED',
        'automatic_scientific_approval': False,
        'source_files_sha256': {k: digest(v) for k,v in paths.items()},
        'consistency_checks': checks,
        'integrity_failures': failures,
        'candidate': {
            'checkpoint_sha256': lock['model']['checkpoint_sha256'],
            'checkpoint_epoch': 7,
            'prediction_rule': lock['predictor']['rule'],
            'thresholds': {k: lock['predictor']['thresholds'][k] for k in ORDER},
            'macro_iou_louisiana_validation_only': s60['macro_iou'],
            'validation_tiles': s60['validation_tiles_processed'],
            'validation_sources': s60['validation_sources_analyzed'],
            'within_pair_conflicts': s60['within_pair_conflicts'],
            'building_road_overlap_pixels': overlap['building_road_overlap_pixels'],
            'building_road_overlap_fraction_of_valid': overlap['building_road_overlap_fraction_of_valid'],
            'fp16_vs_fp32_first_tile_disagreeing_pixels': s60['amp_vs_fp32_first_tile_diagnostic']['fp32_vs_fp16_policy_disagreement_valid_pixels'],
        },
        'unresolved_scientific_items': focus,
        'allowed_claim': 'Geographically blocked Louisiana benchmark validation, with acquisition independence unverified and policy selected on the same validation data',
        'disallowed_claims': [
            'Acquisition-independent validation',
            'Verified-negative nonflood ground truth',
            'Independent Germany-domain performance',
            'Evidence of causal flood damage from benchmark labels alone',
            'Externally validated/generalizable performance',
        ],
        'next_decision': 'Defer external testing until separate human review of provenance, reporting limitations, fixed inference precision, and locked protocol',
    }


def write_review(path, report):
    c = report['candidate']
    ok = not report['integrity_failures']
    lines = [
        '# Step 61 — Independent scientific protocol review (unsigned)', '',
        '**This document is not an authorization to access Germany.**', '',
        f"- Evidence consistency: **{'PASS' if ok else 'FAIL'}**",
        f"- Selected checkpoint epoch: **{c['checkpoint_epoch']}**",
        f"- Louisiana validation macro IoU (selection-biased): **{c['macro_iou_louisiana_validation_only']:.6f}**",
        f"- Louisiana tiles / sources: **{c['validation_tiles']} / {c['validation_sources']}**",
        f"- Within-pair building/road conflicts: **{c['within_pair_conflicts']}**",
        f"- Cross-category overlapping pixels: **{c['building_road_overlap_pixels']:,}**",
        f"- First-tile FP16/FP32 decision disagreements: **{c['fp16_vs_fp32_first_tile_disagreeing_pixels']}**", '',
        '## Evidence gaps requiring reviewer assessment', '',
    ]
    lines.extend(f"- **{k.replace('_',' ').title()}:** {v}" for k,v in report['unresolved_scientific_items'].items())
    lines.extend(['', '## Scientific reporting permitted', '', report['allowed_claim'], '',
                  '## Claims that must not be made from these reports', ''])
    lines.extend(f'- {x}' for x in report['disallowed_claims'])
    lines.extend(['', '## Human review decision — not completed by this script', '',
                  '- Reviewer name and affiliation: __________________________',
                  '- Date and signature: _____________________________________',
                  '- Acquisition provenance evidence evaluated: ______________',
                  '- Preprocessing/inference protocol reviewed: _______________',
                  '- Reporting limitations accepted and documented: __________',
                  '- Decision (DEFER / DENY / SEPARATELY AUTHORIZE): __________',
                  '- Rationale and any conditions: ___________________________', '',
                  '**A signed review alone does not alter Step 57 or permit an automated external run.**',
                  'Any approved one-time evaluation requires a separate explicit protocol, documented approval and untouched test data.', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--create', action='store_true')
    mode.add_argument('--verify', action='store_true')
    ap.add_argument('--root', default=r'E:\Flood_AI', help='Project root on Windows')
    ap.add_argument('--inputs-dir', default='', help='Override: folder containing the four named JSON files')
    ap.add_argument('--output-dir', default='', help='Override: generated output directory')
    args = ap.parse_args()
    root = Path(args.root)
    folder = Path(args.inputs_dir) if args.inputs_dir else root / 'results'
    if args.inputs_dir:
        paths = {key: folder / name for key, name in FILES.items()}
    else:
        paths = {
            'lock': folder/'spacenet8_step57_candidate_lock'/'step57_candidate_lock.json',
            'step58': folder/'spacenet8_step58_independent_audit'/'step58_report.json',
            'step59': folder/'spacenet8_step59_readiness'/'step59_report.json',
            'step60': folder/'spacenet8_step60_numerical_overlap'/'step60_report.json',
        }
    out = Path(args.output_dir) if args.output_dir else folder/'spacenet8_step61_scientific_review'
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        print('Missing required reports:\n' + '\n'.join(missing), file=sys.stderr)
        return 2
    try:
        data = {key: load(path) for key,path in paths.items()}
        report = assemble(data, paths)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as e:
        print(f'Input report inconsistent or unreadable: {e}', file=sys.stderr)
        return 2
    print(f"Evidence consistency: {'PASS' if not report['integrity_failures'] else 'FAIL'}")
    print(f"Checks passed: {sum(x['result']=='PASS' for x in report['consistency_checks'])}/{len(report['consistency_checks'])}")
    print('External testing remains NOT AUTHORIZED.')
    if report['integrity_failures']:
        print('FAILED: '+', '.join(report['integrity_failures']), file=sys.stderr)
        return 3
    if args.preflight:
        return 0
    result = out/'step61_report.json'
    note = out/'STEP61_HUMAN_REVIEW.md'
    sidecar = out/'step61_integrity.json'
    if args.create:
        if any(p.exists() for p in [result,note,sidecar]):
            print('Refusing to overwrite existing Step61 package. Use --verify.', file=sys.stderr)
            return 4
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(result, report)
        write_review(note, report)
        atomic_json(sidecar, {'step61_report_sha256':digest(result), 'human_review_md_sha256':digest(note)})
        print('Created:', result, '\nCreated:', note, '\nCreated:', sidecar)
        return 0
    if not all(p.exists() for p in (result,note,sidecar)):
        print('Step61 package missing; run --create first.', file=sys.stderr)
        return 4
    previous = load(result)
    signatures = load(sidecar)
    valid = (digest(result) == signatures.get('step61_report_sha256')
             and digest(note) == signatures.get('human_review_md_sha256')
             and previous.get('source_files_sha256') == report.get('source_files_sha256')
             and previous.get('external_test_authorized') is False
             and previous.get('human_review_decision') == 'PENDING_NOT_SIGNED'
             and previous.get('integrity_failures') == [])
    print('Sealed review package:', 'PASS' if valid else 'FAIL')
    return 0 if valid else 5


if __name__ == '__main__':
    sys.exit(main())
