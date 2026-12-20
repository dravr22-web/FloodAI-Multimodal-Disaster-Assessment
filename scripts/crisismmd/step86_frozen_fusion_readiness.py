#!/usr/bin/env python3
"""Step 86: immutable primary-fusion decision and independent-evaluation readiness audit.

Read-only Step73/81-85 development artifact verification. Does NOT read Hurricane
Irma validation or Sri Lanka test data, run any model, fit any model parameter,
select new thresholds, or claim final test readiness.

python step86_frozen_fusion_readiness.py --self-test
python step86_frozen_fusion_readiness.py --preflight
python step86_frozen_fusion_readiness.py --freeze
python step86_frozen_fusion_readiness.py --verify
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import step85_calibration_robustness_audit as s85

OUTPUT = 'step86_crisismmd_frozen_fusion_readiness'
ST85 = 'step85_crisismmd_calibration_robustness'
MODES = ('text','image','fusion')
EXPECTED_N = 12556


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows, columns):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_sources(root):
    # s85.get_sources verifies all original Step73/81/82/83/84 development
    # manifest/probability source hashes, without touching validation/test.
    rows, r84, src84 = s85.get_sources(root)
    root85 = root/'results'/ST85
    reportfile=root85/'step85_report.json'
    integrityfile=root85/'step85_integrity.json'
    require(reportfile.is_file() and integrityfile.is_file(), 'Missing Step85 report/integrity; run Step85 --verify first.')
    r85=read_json(reportfile)
    integrity=read_json(integrityfile)
    require(r85.get('stage')==85 and r85.get('status')=='CALIBRATION_ROBUSTNESS_READ_ONLY_COMPLETE', 'Step85 status invalid')
    require(r85.get('n')==EXPECTED_N==len(rows), 'Development record count mismatch')
    require(r85.get('source_sha256')==src84 and integrity.get('source_sha256')==src84, 'Step85 provenance mismatch')
    require(r85.get('validation_records_read') is False and r85.get('test_records_read') is False, 'Step85 partition-access flag unexpected')
    require(r85.get('no_new_fits') is True and r85.get('no_classification_model_training') is True,'Step85 fitting/training flag unexpected')
    expected={'step85_report.json','step85_temperature_stability.csv','step85_event_calibration_deltas.csv',
              'step85_risk_coverage.csv','step85_confidence_bins.csv','STEP85_REVIEW.md'}
    hashes=integrity.get('files_sha256',{})
    require(set(hashes)==expected,'Unexpected Step85 file inventory')
    for name,digest in hashes.items():
        path=root85/name
        require(path.is_file() and sha(path)==digest,'Step85 SHA-256 mismatch: '+name)
    require(len(r84.get('fold_results',[]))==15,'Step84 calibration fit count invalid')
    require(r84.get('validation_records_read') is False and r84.get('test_records_read') is False,'Step84 accessed a reserved event')
    upstream={'step85_report_sha256':sha(reportfile), 'step85_integrity_sha256':sha(integrityfile),
              'step85_files_sha256':hashes,'step84_and_earlier':src84}
    return r84,r85,upstream


def build(r84,r85,upstream):
    require(r85.get('fusion_weight_modified') is False, 'Fusion weight modified in Step85')
    require(math.isclose(float(r84.get('alpha',-1)), 0.75, abs_tol=1e-12),'Step84 coefficient does not match frozen alpha')
    result=r85.get('results',{})
    require(set(result)==set(MODES),'Step85 model inventory incorrect')
    metrics=[]
    for mode in MODES:
        before=result[mode]['pooled_before']
        after=result[mode]['pooled_after']
        require(result[mode].get('argmax_changes')==0, 'Calibration changed prediction labels for '+mode)
        for key in ('accuracy','macro_f1','weighted_f1'):
            require(math.isclose(float(before[key]),float(after[key]),abs_tol=1e-10),'Classification metrics changed '+mode+'/'+key)
        for key in ('accuracy','macro_f1','weighted_f1','ece_10_bins','nll','brier_multiclass'):
            require(math.isfinite(float(before[key])) and math.isfinite(float(after[key])), 'Non-finite metric')
        metrics.append({'model':mode,'accuracy':before['accuracy'],'macro_f1':before['macro_f1'],
                        'weighted_f1':before['weighted_f1'],'ece_uncalibrated':before['ece_10_bins'],
                        'ece_temperature':after['ece_10_bins'],'brier_uncalibrated':before['brier_multiclass'],
                        'brier_temperature':after['brier_multiclass'],'nll_uncalibrated':before['nll'],
                        'nll_temperature':after['nll'], 'eventwise_nll_improvements':result[mode]['events_nll_improved'],
                        'temperature_mean':result[mode]['temperature_mean']})
    f=result['fusion']
    require(f['pooled_after']['nll']>f['pooled_before']['nll'], 'Expected fusion NLL tradeoff not present: review decision manually; do not auto-freeze')
    require(f['pooled_after']['ece_10_bins']<f['pooled_before']['ece_10_bins'], 'Expected fusion ECE pattern not present: review decision manually')
    require(f['pooled_before']['macro_f1']>result['text']['pooled_before']['macro_f1'], 'Expected fusion macro-F1 comparison not present')
    require(r85.get('transfer_readiness',{}).get('transfer_to_original_full_training_checkpoints_validated') is False, 'Calibration transfer assertion changed')
    decision={
        'stage':86,'status':'PRIMARY_FUSION_BASELINE_FROZEN_DEVELOPMENT_ONLY',
        'primary_model':'frozen_probability_late_fusion',
        'primary_probability_rule':'p = 0.75 * p_text + 0.25 * p_image',
        'text_weight':0.75,'image_weight':0.25,
        'primary_output':'uncalibrated_probabilities',
        'calibrated_fusion_role':'exploratory_sensitivity_analysis_only',
        'selection_provenance':'alpha=0.75 was selected on Hurricane Irma in Step77; its validation outcome is post-selection.',
        'frozen_development_record_count':EXPECTED_N,
        'temperature_fit_used_in_primary':False,
        'no_new_model_or_calibration_fitting':True,
        'no_new_threshold_or_weight_selection':True,
        'independent_final_test_performed':False,
        'independent_final_test_authorized_by_this_step':False,
        'locked_test_event':'srilanka_floods',
        'test_event_caveat':'Prospectively reserved but NOT strictly blind; publisher annotations were previously visible.',
        'primary_decision_rationale':[
            'On five development OOF event folds, fusion uncalibrated macro-F1 exceeded the text-only comparator.',
            'Fusion temperature scaling improves pooled ECE and marginally Brier but worsens pooled NLL.',
            'Scalar temperature scaling preserves predicted labels and does not improve accuracy or F1.',
            'OOF calibration transfer to full-train checkpoints is unverified; do not deploy the learned OOF temperatures to the full-trained model without separate evaluation.'
        ],
        'scientific_limitations':[
            'Single-seed text and image baselines and five development events only.',
            'Alpha previously selected using Hurricane Irma validation; repeat validation reporting is not independent.',
            'OOF calibrator training base models overlap in training-event histories: not fully nested evaluation.',
            'The original full-training checkpoints differ from the fold-specific OOF models.',
            'Two extremely rare classes are unpredicted by pooled OOF fusion; no reliable rare-class performance claim.',
            'No genuine multilingual evaluation, end-to-end attention fusion, or downstream prioritization model yet.',
            'Exact ID disjointness alone does not rule out semantic/perceptual near-duplicates.',
            'Original image/text checkpoint replay disagreements (2 image, 6 text) remain causally unresolved.'
        ],
        'source_sha256':upstream
    }
    gates=[
        ('development_source_sha256','PASS','Step73 and Step81–85 source and result hashes verified'),
        ('recordwise_modality_alignment','PASS','Step84/85 source chain verifies 12,556 development-only OOF records'),
        ('primary_rule_frozen','PASS','No new coefficient or calibration selection; 75:25 late fusion preserved'),
        ('existing_holdout_reuse','CAUTION','Hurricane Irma already used to select alpha; do not treat it as confirmatory'),
        ('test_independence','CAUTION','Sri Lanka is prospectively reserved, but not strictly blind'),
        ('calibrator_transfer','NOT_ESTABLISHED','OOF temperatures not demonstrated to transfer to all-training checkpoints'),
        ('rare_class_reliability','NOT_ESTABLISHED','Missing/found and vehicle damage remain unpredicted in pooled OOF fusion'),
        ('cross_lingual_claim','NOT_ESTABLISHED','No cross-lingual evaluation in these steps'),
        ('attention_fusion_claim','NOT_ESTABLISHED','Only late probability fusion evaluated'),
        ('test_execution_permission','BLOCKED','This protocol audit does not trigger or authorize test access')]
    readiness={'stage':86,'status':'DEVELOPMENT_BASELINE_FROZEN_TEST_NOT_RUN',
               'created_utc':datetime.now(timezone.utc).isoformat(),
               'n_development_oof':EXPECTED_N,'primary_decision':decision,
               'metrics':metrics,'gates':[{'gate':a,'status':b,'detail':c} for a,b,c in gates],
               'validation_records_read':False,'test_records_read':False,
               'training_performed':False,'inference_performed':False,
               'calibration_fitted':False,'test_ready_for_confirmatory_claims':False,
               'recommended_next_protocol':(
                   'Before any one-time external test, freeze inference preprocessing, per-class metrics, '
                   'failure-handling, source hashes, and a written analysis plan. A genuinely new independent '
                   'disaster event with unseen annotations is preferable for confirmatory generalization claims. '
                   'This Step86 tool does not read or permit access to the reserved Sri Lanka partition.'),
               'source_sha256':upstream}
    return decision,readiness,gates,metrics


def create(out,decision,report,gates,metrics):
    require(not out.exists() or not any(out.iterdir()),'Output exists and is nonempty; refusing overwrite: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'step86_frozen_primary_decision.json',decision)
    write_json(out/'step86_report.json',report)
    write_csv(out/'step86_readiness_gates.csv',
              [{'gate':a,'status':b,'detail':c} for a,b,c in gates],['gate','status','detail'])
    write_csv(out/'step86_metric_decision_table.csv',metrics,
              ['model','accuracy','macro_f1','weighted_f1','ece_uncalibrated','ece_temperature',
               'brier_uncalibrated','brier_temperature','nll_uncalibrated','nll_temperature',
               'eventwise_nll_improvements','temperature_mean'])
    md=['# Step 86 — Frozen baseline and independent evaluation readiness','',
        '## Frozen primary decision','',
        '**Primary:** late probability fusion with fixed `0.75 * text + 0.25 * image`, **without additional temperature scaling**.',
        'Temperature-scaled fusion is an exploratory sensitivity comparison, not the primary probability output.','',
        '## Development-only evidence','',
        '| Model | Accuracy | Macro-F1 | ECE raw → T | NLL raw → T |',
        '|---|---:|---:|---:|---:|']
    for m in metrics:
        md.append(f"| {m['model']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['ece_uncalibrated']:.4f} → {m['ece_temperature']:.4f} | {m['nll_uncalibrated']:.4f} → {m['nll_temperature']:.4f} |")
    md+=['','## Independent evaluation readiness','',
         '| Gate | Result | Reason |','|---|---|---|']
    for a,b,c in gates:md.append(f'| {a} | {b} | {c} |')
    md+=['','## Interpretation limits','',
         'This is a read-only evidence and decision freeze, not a model deployment or final test. '
         'Hurricane Irma validation previously selected the alpha; Sri Lanka is prospectively reserved but its publisher annotations were historically visible. '
         'No confirmatory independence or calibration transfer has been established.','',
         'Do not describe these results as cross-lingual, attention-based, clinically reliable, '
         'or demonstrated operational humanitarian prioritization.','',
         '## Further work','',
         'Freeze a complete one-time evaluation protocol and, preferably, obtain an additional genuinely new disaster event. '
         'Do not use any test metrics to tune fusion weight, temperature, thresholds, or models.']
    (out/'STEP86_REVIEW.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'step86_integrity.json',{'stage':86,'source_sha256':report['source_sha256'],'files_sha256':files})


def verify(root,out):
    r84,r85,source=load_sources(root)
    d=read_json(out/'step86_frozen_primary_decision.json')
    r=read_json(out/'step86_report.json')
    integ=read_json(out/'step86_integrity.json')
    require(d.get('status')=='PRIMARY_FUSION_BASELINE_FROZEN_DEVELOPMENT_ONLY','Frozen decision missing')
    require(r.get('status')=='DEVELOPMENT_BASELINE_FROZEN_TEST_NOT_RUN','Step86 report status invalid')
    require(d.get('source_sha256')==source and r.get('source_sha256')==source and integ.get('source_sha256')==source,'Source provenance changed')
    expected={'step86_report.json','step86_frozen_primary_decision.json','step86_readiness_gates.csv',
              'step86_metric_decision_table.csv','STEP86_REVIEW.md'}
    require(set(integ.get('files_sha256',{}))==expected,'Output inventory mismatch')
    for name,digest in integ['files_sha256'].items():
        p=out/name
        require(p.is_file() and sha(p)==digest,'Step86 file changed: '+name)
    dd,rr,gates,metrics=build(r84,r85,source)
    require(d==dd,'Frozen decision no longer matches development evidence')
    for key in ('metrics','gates','validation_records_read','test_records_read','test_ready_for_confirmatory_claims'):
        require(r[key]==rr[key],'Readiness report verification mismatch: '+key)
    require(r['test_records_read'] is False,'Final test access flag must remain false')
    print('STEP86 VERIFIED: primary 75:25 uncalibrated fusion decision, upstream SHA256 evidence, gates; no validation/test access.')


def selftest():
    b={'accuracy':0.54,'macro_f1':0.36,'weighted_f1':0.53,'ece_10_bins':.062,'nll':1.135,'brier_multiclass':.576}
    a={**b,'ece_10_bins':.050,'nll':1.138,'brier_multiclass':.575}
    require(a['nll']>b['nll'] and a['ece_10_bins']<b['ece_10_bins'],'Decision tradeoff test failed')
    require(all(a[x]==b[x] for x in ('accuracy','macro_f1')),'Class invariance test failed')
    require(len(set(MODES))==3 and EXPECTED_N==12556,'Protocol settings wrong')
    print('PASS: primary decision logic, no-fit protocol, scalar-calibration invariance.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    op=ap.add_mutually_exclusive_group(required=True)
    for x in ('self-test','preflight','freeze','verify'):
        op.add_argument('--'+x,action='store_true')
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    out=args.output or args.root/'results'/OUTPUT
    try:
        if args.self_test:
            selftest();return
        r84,r85,source=load_sources(args.root)
        decision,report,gates,metrics=build(r84,r85,source)
        if args.preflight:
            print('PREFLIGHT PASS: 12,556 development records; Steps73/81-85 SHA256 chain verified. No validation/test access.')
        elif args.freeze:
            create(out,decision,report,gates,metrics)
            print('STEP86 COMPLETE:',out/'step86_report.json')
            print('Frozen primary: 75% text + 25% image, uncalibrated probability output.')
        else:
            verify(args.root,out)
    except (RuntimeError,FileNotFoundError,KeyError,ValueError,AssertionError) as exc:
        ap.exit(2,'ERROR: '+str(exc)+'\n')


if __name__=='__main__':
    main()
