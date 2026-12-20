#!/usr/bin/env python3
"""Step 62: generate an unsigned external-evaluation review package.

Read-only evidence packaging: NO model import, GPU, Germany-data read, training,
threshold tuning, inference, or automatic external-test authorization.

Anaconda Prompt:
  python step62_external_review_package.py --preflight
  python step62_external_review_package.py --create
  python step62_external_review_package.py --verify

Offline testing with copies of JSON source reports:
  python step62_external_review_package.py --create --inputs-dir C:\\reports
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(r'E:\Flood_AI')
REPORTS = {
    'lock': Path('results/spacenet8_step57_candidate_lock/step57_candidate_lock.json'),
    'step58': Path('results/spacenet8_step58_independent_audit/step58_report.json'),
    'step59': Path('results/spacenet8_step59_readiness/step59_report.json'),
    'step60': Path('results/spacenet8_step60_numerical_overlap/step60_report.json'),
    'step61': Path('results/spacenet8_step61_scientific_review/step61_report.json'),
}
FLAT_NAMES = {'lock': 'step57_candidate_lock.json', **{k: f'{k}_report.json' for k in ('step58','step59','step60','step61')}}
DEFAULT_OUTPUT = Path('results/spacenet8_step62_external_review')
CLASSES = ['benchmark_nonflood_building','benchmark_flood_building',
           'benchmark_nonflood_road','benchmark_flood_road']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_write(path, contents):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(contents,encoding='utf-8')
    tmp.replace(path)


def json_write(path,obj):
    atomic_write(path,json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n')


def locations(args):
    if args.inputs_dir:
        root=Path(args.inputs_dir)
        paths={k:root/name for k,name in FLAT_NAMES.items()}
    else:
        root=Path(args.project_root)
        paths={k:root/rel for k,rel in REPORTS.items()}
    out=Path(args.output_dir) if args.output_dir else Path(args.project_root)/DEFAULT_OUTPUT
    return paths,out


def validate(paths):
    failures=[]; checks=[]
    def check(name,cond,details=''):
        checks.append({'name':name,'result':'PASS' if cond else 'FAIL','details':details})
        if not cond: failures.append(name)
    objects={}
    for k,p in paths.items():
        if p.is_file():
            try: objects[k]=read(p); check('read_'+k,True,str(p))
            except (OSError,ValueError) as exc:check('read_'+k,False,str(exc))
        else:check('read_'+k,False,'Required report absent: '+str(p))
    if len(objects)!=len(paths):return objects,checks,failures
    lock,s58,s59,s60,s61=(objects[k] for k in ('lock','step58','step59','step60','step61'))
    check('stage_sequence',lock.get('stage')==57 and [objects[k].get('stage') for k in ('step58','step59','step60','step61')]==[58,59,60,61])
    check('step57_candidate_only',lock.get('status')=='CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST')
    check('step61_ready_for_human_review',s61.get('status')=='EVIDENCE_PACKAGE_READY_HUMAN_REVIEW_REQUIRED' and s61.get('integrity_failures')==[])
    check('step61_checks_all_pass',len(s61.get('consistency_checks',[]))==21 and all(c.get('result')=='PASS' for c in s61['consistency_checks']))
    check('step58_references_lock',s58.get('candidate_lock_sha256')==sha(paths['lock']))
    for k, field in [('lock','lock'),('step58','step58'),('step59','step59'),('step60','step60')]:
        check('step61_source_digest_'+k,s61.get('source_files_sha256',{}).get(field)==sha(paths[k]))
    check('step59_references_lock',s59.get('input_sha256',{}).get('step57_lock')==sha(paths['lock']))
    check('step59_references_step58',s59.get('input_sha256',{}).get('step58_report')==sha(paths['step58']))
    auth=lock.get('authorization',{})
    check('external_still_unauthorized',auth.get('external_test_authorized') is False and
          s58.get('external_test_authorized') is False and s59.get('external_test_authorized') is False and
          s60.get('external_test_authorized') is False and s61.get('external_test_authorized') is False)
    check('external_unaccessed_all',auth.get('germany_test_accessed') is False and
          s58.get('germany_test_accessed') is False and s59.get('germany_data_accessed') is False and
          s60.get('external_test_accessed') is False and s61.get('external_test_accessed') is False)
    check('no_external_split_approval',auth.get('publication_split_approved') is False and s61.get('automatic_scientific_approval') is False)
    check('no_reviewer_signature',s61.get('human_review_decision')=='PENDING_NOT_SIGNED')
    ck=lock.get('model',{}).get('checkpoint_sha256')
    check('checkpoint_matches',ck==s60.get('integrity_sha256',{}).get('checkpoint')==s61.get('candidate',{}).get('checkpoint_sha256'))
    check('checkpoint_epoch',lock.get('model',{}).get('checkpoint_epoch')==s61.get('candidate',{}).get('checkpoint_epoch')==7)
    rule=lock.get('predictor',{}).get('rule')
    check('prediction_rule',rule==s60.get('locked_predictor_rule')==s61.get('candidate',{}).get('prediction_rule')=='flood_priority')
    thresholds=lock.get('predictor',{}).get('thresholds',{})
    check('thresholds_unchanged',all(thresholds.get(c)==s60.get('locked_thresholds',{}).get(c)==s61.get('candidate',{}).get('thresholds',{}).get(c) for c in CLASSES)
          and [thresholds.get(c) for c in CLASSES]==[.9,.2,.8,.7])
    check('validation_score_reproduced',s60.get('step57_validation_reproduced') is True and
          abs(s60.get('macro_iou',0)-s61.get('candidate',{}).get('macro_iou_louisiana_validation_only',-10))<1e-12)
    check('validation_sample_count',s60.get('validation_tiles_processed')==1005 and s60.get('validation_sources_analyzed')==113)
    check('within_pair_exclusivity',s60.get('within_pair_conflicts')=={'building':0,'road':0})
    check('overlap_consistency',s60.get('cross_category_overlap',{}).get('building_road_overlap_pixels')==s61.get('candidate',{}).get('building_road_overlap_pixels')==6952)
    check('limitations_remain_recorded',all(k in s61.get('unresolved_scientific_items',{}) for k in
          ['acquisition_independence','nonflood_labels','validation_selection','precision','preprocessing','category_overlap','human_review']))
    check('step38_provenance_consistency',s59.get('step38_pin_extension_proposal',{}).get('verified_source',{}).get('sha256')==s60.get('step38_source_sha256'))
    return objects,checks,failures


def build(objects,paths,checks):
    lock,s60,s61=(objects[k] for k in ('lock','step60','step61'))
    threshold=lock['predictor']['thresholds']; evidence=s61['candidate']
    report={
        'stage':62,'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'status':'UNSIGNED_REVIEW_PACKAGE_READY_NOT_AUTHORIZED',
        'checks':checks,'integrity_failures':[],
        'training_performed':False,'inference_performed':False,'external_data_accessed':False,
        'external_test_authorized':False,'human_review_decision':'PENDING_NOT_SIGNED',
        'source_sha256':{k:sha(p) for k,p in paths.items()},
        'candidate':{
            'checkpoint_epoch':7,'checkpoint_sha256':lock['model']['checkpoint_sha256'],
            'architecture':lock['model']['architecture'],'policy':'flood_priority',
            'policy_function':lock['predictor']['prediction_function_source'],
            'policy_code_sha256':lock['predictor']['code_sha256']['policy'],
            'thresholds':threshold,
            'macro_iou_louisiana_validation_only':evidence['macro_iou_louisiana_validation_only'],
            'validation_tiles':1005,'validation_sources':113,
            'within_pair_conflicts':s60['within_pair_conflicts'],
            'building_road_overlap_pixels':s60['cross_category_overlap']['building_road_overlap_pixels']
        },
        'proposed_external_protocol_not_approved':{
            'site':'Germany (SpaceNet8) external domain','access':'DO NOT READ until independently signed approval',
            'precision':'CUDA FP16 autocast as in validated full Louisiana evaluation; document hardware/framework versions',
            'checkpoint_selection':'no change','prediction_rule':'no change',
            'decision_thresholds':[threshold[k] for k in CLASSES],
            'preprocessing':'use SHA-pinned Step42 loader and verified Step38 tile-builder with locked channel order',
            'validity':'use pinned benchmark valid/ambiguous handling; no new nonflood interpretation',
            'metrics':'four class IoU/Dice/precision/recall, macro IoU, confusion counts, valid pixels, contradictions, building-road overlap',
            'analysis_unit':'report per-image/source outcomes and source-level uncertainty where feasible; avoid unsupported independence claims',
            'single_use':'after approval run one predeclared evaluation and preserve outputs; do not adjust checkpoint/policy/thresholds after seeing results',
            'reporting':'label benchmark task and geographic shift explicitly; do not claim verified causal flood damage or acquisition independence'
        },
        'unresolved_scientific_limitations':s61['unresolved_scientific_items'],
        'allowed_preapproval_actions':['read signed decision document outside this script','inspect existing Louisiana evidence','review model environment'],
        'prohibited_actions':['run Germany inference without independent authorization','optimize on Germany','overwrite locked candidate','assert externally verified performance'],
        'proposed_reviewer_options':['APPROVE_WITH_QUALIFICATIONS','DEFER_PENDING_EVIDENCE','REJECT'],
        'reviewer_signature_present':False,
    }
    return report


def markdown(report):
    t=report['candidate']['thresholds']; th=', '.join(f'{k}={t[k]}' for k in CLASSES)
    return f'''# Step 62 — Independent Scientific Review / External Evaluation Decision

**Status:** UNSIGNED. **External test authorization:** NO. The report below is a decision aid, not an approval.

## Frozen candidate

- Checkpoint: epoch 7, SHA-256 `{report['candidate']['checkpoint_sha256']}`
- Architecture: {report['candidate']['architecture']}
- Postprocessing: flood priority, exclusive within building flood-status pair and road flood-status pair
- Locked thresholds (channel order): {th}
- Validation: Louisiana_East, 1,005 tiles from 113 source images
- Validation-selected macro IoU: {report['candidate']['macro_iou_louisiana_validation_only']:.8f} (NOT independent test accuracy)
- Within-pair contradictions: zero
- Building-road overlap: 6,952 pixels (0.0057% of valid pixels)
- Precision for any proposed future external inference: **CUDA FP16 autocast**, reproduce and record software/hardware details

## Review evidence and limitations

1. Model, architecture, train/policy scripts, manifests, and prior reports are SHA-256 pinned.
2. Step 60 reproduces full validation class confusion counts and macro IoU; sampled preprocessing matches NPZ arrays.
3. **Acquisition independence UNVERIFIED**: no verified acquisition identity metadata; a common acquisition-like prefix crosses Louisiana roles.
4. **Nonflood label is a benchmark convention**, not an independently verified absence of flooding.
5. **Validation selection bias**: checkpoint and decision policy chosen using the same Louisiana validation data.
6. Cross-category building/road overlap remains measurable; status-pair overlap is zero.
7. FP16 and FP32 differed on 12 valid pixel decisions in the one-tile Step 60 precision check.
8. Germany is untouched; no external-domain performance claim may be made.

## Proposed one-time Germany evaluation *only if separately authorized*

- Confirm signed approval first, before reading the Germany manifest or any Germany tile.
- Recheck pinned artifacts and exact input normalization, channel order, masks, and output rule.
- Use the frozen Step 51 epoch-7 checkpoint, locked flood-priority thresholds and FP16 inference.
- Do not retrain, select models or thresholds, or adjust postprocessing based on external outcomes.
- Report four class IoU, Dice, precision, recall, confusion matrices, macro IoU, source-level summaries, and overlaps.
- Report acquisition and label-semantic caveats. An external regional test does not, by itself, prove causal damage or independence of Louisiana acquisitions.
- Archive one-time outcomes, logs, software environment, and SHA-256 evidence.

## Reviewer decision — to be completed manually

**Decision (select one):** [ ] APPROVE WITH QUALIFICATIONS  [ ] DEFER PENDING EVIDENCE  [ ] REJECT

**Reviewer full name:** ______________________________________________

**Independent institution/role:** _______________________________________

**Review date (YYYY-MM-DD):** __________________________________________

**Evidence reviewed and rationale:**

_________________________________________________________________________

_________________________________________________________________________

**Limitations accepted / conditions required:**

_________________________________________________________________________

**Signature (independent human reviewer):** _____________________________

**Explicit authorization of one-time Germany evaluation:** [ ] YES  [ ] NO

**This unsigned template cannot authorize data access.** A manually signed decision must be assessed separately before any test script is prepared/executed. Completing this document never changes Step 57 or any locked input artifacts.
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--create',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--project-root',default=str(BASE))
    parser.add_argument('--inputs-dir',help='Flat folder containing uploaded report JSONs (offline test mode)')
    parser.add_argument('--output-dir',help='Override generated output directory')
    a=parser.parse_args()
    if sum([a.preflight,a.create,a.verify])!=1:parser.error('Select exactly one: --preflight, --create or --verify')
    paths,out=locations(a)
    objects,checks,failures=validate(paths)
    print(f'Step 62 source checks: {len(checks)-len(failures)}/{len(checks)} PASS')
    for c in checks:
        if c['result']=='FAIL':print('FAIL:',c['name'],c['details'])
    if failures:print('ABORT: Input evidence inconsistent. Germany remains prohibited.');return 2
    if a.preflight:
        print('PREFLIGHT PASS. All evidence inputs consistent; no files written; external testing NOT authorized.')
        return 0
    if a.create:
        if out.exists() and any(out.iterdir()):
            print('ABORT: output folder already nonempty. Refusing overwrite:',out);return 3
        report=build(objects,paths,checks)
        json_write(out/'step62_report.json',report)
        atomic_write(out/'STEP62_UNSIGNED_HUMAN_REVIEW.md',markdown(report))
        atomic_write(out/'STEP62_EXTERNAL_EVALUATION_PLAN.md',
            '# External-domain plan — NOT AUTHORIZED\n\n'+
            'One-time external evaluation is contingent on a separate independent human review.\n\n'+
            markdown(report).split('## Proposed one-time Germany evaluation *only if separately authorized*')[1].split('## Reviewer decision')[0])
        integrity={'stage':62,'files':{name:sha(out/name) for name in
             ['step62_report.json','STEP62_UNSIGNED_HUMAN_REVIEW.md','STEP62_EXTERNAL_EVALUATION_PLAN.md']},
             'authorization':False,'decision':'PENDING_NOT_SIGNED'}
        json_write(out/'step62_integrity.json',integrity)
        print('CREATED:',out);print('REVIEWER DECISION: UNSIGNED. GERMANY ACCESS: NOT AUTHORIZED.')
        return 0
    assert a.verify
    integrity_path=out/'step62_integrity.json'
    if not integrity_path.is_file():print('FAIL: Step62 integrity file missing');return 4
    integrity=read(integrity_path)
    ok=True
    for name,expected in integrity.get('files',{}).items():
        p=out/name
        good=p.is_file() and sha(p)==expected
        print(('PASS' if good else 'FAIL'),name)
        ok &=good
    report_path=out/'step62_report.json'
    if report_path.is_file():
        report=read(report_path)
        ok &=report.get('external_test_authorized') is False and report.get('human_review_decision')=='PENDING_NOT_SIGNED'
    ok &=integrity.get('authorization') is False and integrity.get('decision')=='PENDING_NOT_SIGNED'
    print('VERIFY PASS — UNSIGNED / GERMANY NOT AUTHORIZED' if ok else 'VERIFY FAILED')
    return 0 if ok else 5


if __name__=='__main__':sys.exit(main())
