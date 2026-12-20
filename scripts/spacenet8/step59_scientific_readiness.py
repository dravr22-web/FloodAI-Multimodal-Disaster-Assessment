#!/usr/bin/env python3
"""Step 59: read-only scientific readiness audit for the SpaceNet8 flood project.

No training, inference, Germany access, or external-test authorization.
Usage (Windows Anaconda Prompt):
  python step59_scientific_readiness.py --preflight
  python step59_scientific_readiness.py --create
  python step59_scientific_readiness.py --verify

The script *never* grants approval. It produces a pending human-review checklist.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(r'E:\Flood_AI')
LOCK = ROOT / 'results' / 'spacenet8_step57_candidate_lock' / 'step57_candidate_lock.json'
AUDIT = ROOT / 'results' / 'spacenet8_step58_independent_audit' / 'step58_report.json'
STEP38 = ROOT / 'step38_spacenet8_tiles.py'
OUT = ROOT / 'results' / 'spacenet8_step59_readiness'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(p: Path):
    with p.open('r', encoding='utf-8-sig') as f:
        return json.load(f)


def dump_json(p: Path, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(o, f, indent=2, ensure_ascii=False)
        f.write('\n')
    os.replace(temp, p)


def audit(lock_path: Path, audit_path: Path, step38_path: Path, check_local: bool):
    checks = []
    blockers = []
    def check(name, status, evidence):
        checks.append({'name': name, 'status': status, 'evidence': evidence})
        return status
    if not lock_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError('Step57 candidate lock and Step58 report are required.')
    l = read_json(lock_path)
    a = read_json(audit_path)
    if l.get('stage') != 57 or a.get('stage') != 58:
        raise ValueError('Expected Step57 candidate lock and Step58 audit.')
    lockhash = sha256(lock_path)
    check('step58_references_exact_step57_lock',
          'PASS' if a.get('candidate_lock_sha256') == lockhash else 'FAIL',
          {'step58_recorded': a.get('candidate_lock_sha256'), 'actual': lockhash})
    auth = l.get('authorization', {})
    prohibited = (auth.get('external_test_authorized') is True or
                  a.get('external_test_authorized') is True or
                  a.get('germany_test_accessed') is True or
                  auth.get('germany_test_accessed') is True)
    check('external_test_protection', 'FAIL' if prohibited else 'PASS',
          {'lock_external_authorized': auth.get('external_test_authorized'),
           'audit_external_authorized': a.get('external_test_authorized'),
           'audit_germany_accessed': a.get('germany_test_accessed')})
    check('candidate_only', 'PASS' if l.get('immutable_candidate') is True and
          l.get('status') == 'CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST' else 'FAIL',
          l.get('status'))
    f = a.get('findings', [])
    failed = [x.get('check') for x in f if x.get('status') == 'FAIL']
    check('step58_integrity_findings', 'FAIL' if failed or a.get('errors') else 'PASS',
          {'failed': failed, 'errors': a.get('errors', [])})
    original = l.get('provenance', {})
    listed_paths, hashes = original.get('file_paths', {}), original.get('sha256', {})
    present = []
    if check_local:
        for key, expected in sorted(hashes.items()):
            pathstr = listed_paths.get(key)
            if not pathstr:
                check('pinned_' + key, 'FAIL', 'Pinned path missing')
                continue
            p = Path(pathstr)
            if not p.is_file():
                check('pinned_' + key, 'FAIL', {'path': str(p), 'error': 'missing file'})
                continue
            actual = sha256(p)
            present.append(key)
            check('pinned_' + key, 'PASS' if actual == expected else 'FAIL',
                  {'path': str(p), 'sha256': actual, 'expected': expected})
    else:
        check('local_artifact_rehash', 'NOT_CHECKED',
              'Offline review only; run on E:\\Flood_AI to verify local artifacts')

    # Step 38 is intentionally independent of the immutable Step 57 candidate.
    reported_step38 = a.get('source_review', {}).get('tile_builder_unpinned_sha256')
    step38_info = {'recorded_in_step58': reported_step38, 'pinned_in_step57':
                   'tile_builder' in hashes, 'path_checked': None}
    if check_local:
        candidate_names = [step38_path]
        if not step38_path.is_file():
            # Read filenames only in the project's root, never Germany tiles.
            candidate_names = sorted(step38_path.parent.glob('step38*.py'))
        matches = []
        for p in candidate_names:
            if p.is_file():
                dig = sha256(p)
                matches.append({'path': str(p), 'sha256': dig, 'matches_step58': dig == reported_step38})
        exact = [x for x in matches if x['matches_step58']]
        step38_info['path_checked'] = matches
        if len(exact) == 1:
            step38_info['verified_source'] = exact[0]
            check('step38_tile_builder_provenance', 'PASS', exact[0])
        else:
            check('step38_tile_builder_provenance', 'FAIL',
                  {'matches_found': len(exact), 'candidates': matches})
    else:
        check('step38_tile_builder_provenance', 'NOT_CHECKED',
              'Run on project machine with the original Step38 source')
    observations = a.get('provenance', {})
    identity = observations.get('tiff_metadata_stats', {})
    groups = observations.get('prefixes_crossing_roles', [])
    separation = observations.get('scientific_decision', {})
    check('geographically_blocked_validation',
          'PASS' if separation.get('geographic_component_exclusivity') else 'UNVERIFIED',
          {'train_validation_bounds_overlap': observations.get('train_validation_bounds_overlap_count'),
           'source_name_overlap': a.get('manifest_review', {}).get('source_name_overlap_count')})
    check('acquisition_independence', 'UNVERIFIED',
          {'metadata_with_identity_fields': identity.get('has_identity_fields'),
           'cross_role_acquisition_like_prefixes': groups,
           'same_acquisition_ruled_out': separation.get('same_acquisition_provenance_ruled_out')})
    check('verified_negative_flood_labels', 'LIMITATION',
          {'strict_binary_flood_training_supported': separation.get('strict_binary_flood_training_supported'),
           'finding': 'Benchmark null/unknown-to-nonflood convention does not certify negative flood status'})
    check('full_functional_preprocessing_equivalence', 'UNVERIFIED',
          'Step58 checked static patterns and 16 sampled NPZ tiles, not end-to-end numeric equivalence')
    check('cross_category_exclusivity', 'UNVERIFIED',
          'No building-versus-road overlap audit or exclusion is established')
    vals = l.get('validation_evidence', {})
    pol = l.get('predictor', {})
    m = vals.get('macro_iou_candidate_validation_only')
    check('locked_candidate_specification', 'PASS' if (
        l.get('model', {}).get('checkpoint_epoch') == 7 and
        pol.get('rule') == 'flood_priority' and
        pol.get('thresholds') == {'benchmark_flood_building': 0.2,
                                 'benchmark_flood_road': 0.7,
                                 'benchmark_nonflood_building': 0.9,
                                 'benchmark_nonflood_road': 0.8} and
        isinstance(m, (int, float))) else 'FAIL',
        {'epoch': l.get('model', {}).get('checkpoint_epoch'), 'rule': pol.get('rule'),
         'thresholds': pol.get('thresholds'), 'validation_macro_iou': m})
    blockers = [c['name'] for c in checks if c['status'] == 'FAIL']
    # These are substantive research limitations regardless of hash checks.
    outstanding = [
      {'issue': 'acquisition_independence', 'severity': 'BLOCKS_INDEPENDENCE_CLAIM',
       'required_evidence': 'Traceable acquisition IDs, timestamps/platform IDs, or provider documentation establishing independence; otherwise explicitly qualify split.'},
      {'issue': 'benchmark_negative_semantics', 'severity': 'BLOCKS_VERIFIED_NEGATIVE_CLAIM',
       'required_evidence': 'Annotation-codebook evidence of verified negative flood status, or relabel outputs as benchmark convention.'},
      {'issue': 'preprocessing_equivalence', 'severity': 'REQUIRES_HUMAN_REVIEW',
       'required_evidence': 'Source-level numerical test using a fixed Louisiana tile; match channel order, scaling, valid mask, logits, and prediction outputs.'},
      {'issue': 'building_road_overlap', 'severity': 'REQUIRES_REPORTING',
       'required_evidence': 'Audit building-road simultaneous positives; disclose if task permits multilabel geometry.'},
      {'issue': 'selection_bias', 'severity': 'BLOCKS_INDEPENDENT_VALIDATION_CLAIM',
       'required_evidence': 'Describe candidate as selected by Louisiana validation, and reserve external data for one-time analysis after independently documented authorization.'},
      {'issue': 'human_protocol_authorization', 'severity': 'EXTERNAL_TEST_NOT_AUTHORIZED',
       'required_evidence': 'Independent human reviewer signs a separate review outside this script; no automatic approval.'},
    ]
    return {
      'stage': 59,
      'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
      'status': 'SCIENTIFIC_READINESS_REVIEW_REQUIRED',
      'artifact_integrity_status': 'FAIL' if blockers else ('PASS' if check_local else 'PARTIAL_OFFLINE'),
      'external_test_authorized': False,
      'germany_data_accessed': False,
      'publication_split_approved': False,
      'training_or_inference_performed': False,
      'candidate_selection_changed': False,
      'input_sha256': {'step57_lock': lockhash, 'step58_report': sha256(audit_path)},
      'model_checkpoint_sha256': l.get('model', {}).get('checkpoint_sha256'),
      'locked_predictor': {'rule': pol.get('rule'), 'thresholds': pol.get('thresholds'),
                           'checkpoint_epoch': l.get('model', {}).get('checkpoint_epoch')},
      'validation_only': {'macro_iou': m, 'sources': vals.get('source_images'),
                          'tiles': vals.get('locked_validation_tiles'),
                          'selected_on_same_validation': vals.get('selected_from_same_validation')},
      'checks': checks, 'integrity_failures': blockers,
      'step38_pin_extension_proposal': step38_info,
      'outstanding_scientific_items': outstanding,
      'human_review_decision': 'PENDING_NOT_SIGNED',
      'permitted_reporting': 'Geographically blocked, acquisition-unverified Louisiana benchmark validation using convention-defined nonflood labels; validation-selected policy.',
      'prohibited_reporting': [
        'Acquisition-independent validation established',
        'Verified negative flood labels',
        'Independent external-domain results',
        'Publication-level generalization proven'],
    }


def report_md(r):
    lines = [
      '# Step 59 — Scientific readiness and human-review record', '',
      '**Status:** SCIENTIFIC_READINESS_REVIEW_REQUIRED',
      '**External Germany access:** NOT AUTHORIZED / NOT PERFORMED',
      '**Human approval:** PENDING / NOT SIGNED', '',
      '## Frozen candidate', '',
      f"- Checkpoint epoch: {r['locked_predictor']['checkpoint_epoch']}",
      f"- Checkpoint SHA-256: `{r['model_checkpoint_sha256']}`",
      f"- Policy: `{r['locked_predictor']['rule']}`",
      f"- Thresholds: `{json.dumps(r['locked_predictor']['thresholds'], sort_keys=True)}`",
      f"- Louisiana candidate validation macro IoU: {r['validation_only']['macro_iou']:.6f} (selection-biased; **not** an external result)", '',
      '## Artifact checks', '',
      '| Check | Result |', '|---|---|'
    ]
    lines += [f"| {c['name']} | {c['status']} |" for c in r['checks']]
    lines += ['', '## Scientific review requirements', '']
    for it in r['outstanding_scientific_items']:
        lines.append(f"- **{it['issue']}** ({it['severity']}): {it['required_evidence']}")
    lines += ['', '## Reviewer action (manual; not approval by this script)', '',
              '- [ ] Review exact acquisition provenance and split limitations',
              '- [ ] Review annotation semantics and truthfulness of label names',
              '- [ ] Review preprocessing and prediction equivalence',
              '- [ ] Review candidate selection and preregistered external-test protocol',
              '- [ ] Record human determination in a separately signed document', '',
              '> The machine-generated report cannot authorize any external test.', '']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--create', action='store_true')
    mode.add_argument('--verify', action='store_true')
    ap.add_argument('--lock', type=Path, default=LOCK)
    ap.add_argument('--audit', type=Path, default=AUDIT)
    ap.add_argument('--step38', type=Path, default=STEP38)
    ap.add_argument('--output-dir', type=Path, default=OUT)
    ap.add_argument('--offline-report', action='store_true', help='Do not rehash Windows paths (for review on another machine only)')
    args = ap.parse_args()
    if args.verify:
        p = args.output_dir / 'step59_report.json'
        if not p.is_file():
            raise FileNotFoundError(f'Run --create first: {p}')
        prior = read_json(p)
        current = audit(args.lock, args.audit, args.step38, not args.offline_report)
        important = ('input_sha256', 'model_checkpoint_sha256', 'locked_predictor',
                     'validation_only', 'artifact_integrity_status', 'checks',
                     'integrity_failures', 'step38_pin_extension_proposal')
        match = all(prior.get(x) == current.get(x) for x in important)
        print('VERIFY:', 'PASS' if match else 'FAIL')
        if not match:
            sys.exit(2)
        return
    r = audit(args.lock, args.audit, args.step38, not args.offline_report)
    print('Stage:', r['stage'], ' | Status:', r['status'])
    print('Artifact integrity:', r['artifact_integrity_status'])
    for c in r['checks']:
        if c['status'] != 'PASS':
            print(' -', c['status'], c['name'])
    print('External test authorization: NO')
    if args.preflight:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rp = args.output_dir / 'step59_report.json'
    if rp.exists():
        raise FileExistsError('Refusing to overwrite existing Step59 report. Use --verify or move the output folder.')
    dump_json(rp, r)
    md = args.output_dir / 'STEP59_HUMAN_REVIEW.md'
    md.write_text(report_md(r), encoding='utf-8')
    print('Wrote:', rp)
    print('Wrote:', md)
    if r['integrity_failures']:
        print('WARNING: Integrity failures present; no authorization issued.')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError, FileExistsError) as e:
        print(f'STEP59 ERROR: {e}', file=sys.stderr)
        sys.exit(2)
