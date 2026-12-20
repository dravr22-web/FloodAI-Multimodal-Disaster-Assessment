#!/usr/bin/env python3
"""Step 57: immutable candidate protocol package (NO external test).

Usage (Anaconda Prompt):
    conda activate flood_ai
    cd /d E:\\Flood_AI
    python step57_protocol_freeze.py --preflight
    python step57_protocol_freeze.py --create
    python step57_protocol_freeze.py --verify

This audits local Step47/Step51/Step53/Step54/Step55/Step56 artifacts,
source code and checkpoint hashes. It NEVER loads Germany images, external test
manifests, or runs model inference. A candidate configuration is locked for
reproducibility; scientific/publication approval and external-test authorization
remain explicitly FALSE. The same Louisiana validation data selected the policy.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(r'E:\Flood_AI')
CLASSES = ('benchmark_nonflood_building', 'benchmark_flood_building',
           'benchmark_nonflood_road', 'benchmark_flood_road')
POLICY = 'perclass_flood_priority'
TOLERANCE = 2e-6


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Required file missing: {path}')
    with path.open('r',encoding='utf-8') as f:
        x=json.load(f)
    if not isinstance(x,dict):
        raise ValueError(f'Expected JSON object: {path}')
    return x


def must(condition: bool, explanation: str):
    if not condition:
        raise RuntimeError(explanation)


def close(a,b,context):
    must(math.isfinite(float(a)) and math.isfinite(float(b)) and
         abs(float(a)-float(b)) <= TOLERANCE,
         f'Numerical disagreement: {context}: {a} vs {b}')


def atomic_write(path: Path, content: bytes):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def json_bytes(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,
                       allow_nan=False)+'\n').encode('utf-8')


def paths(root: Path):
    r=root/'results'
    return {
        'protocol_report':r/'spacenet8_step47_protocol_lock'/'step47_protocol_report.json',
        'train_manifest':r/'spacenet8_step47_protocol_lock'/'step47_train_tiles.csv',
        'validation_manifest':r/'spacenet8_step47_protocol_lock'/'step47_validation_tiles.csv',
        'step51_report':r/'spacenet8_step51_balanced_dice'/'step51_report.json',
        'checkpoint':r/'spacenet8_step51_balanced_dice'/'best_step51_checkpoint.pt',
        'step53_report':r/'spacenet8_step53_full_validation'/'step53_report.json',
        'step54_report':r/'spacenet8_step54_paired_bootstrap'/'step54_report.json',
        'step55_report':r/'spacenet8_step55_conflicts'/'step55_report.json',
        'step56_report':r/'spacenet8_step56_status_aware'/'step56_report.json',
        'architecture_code':root/'step42_pretrained_512_gpu_test.py',
        'training_code':root/'step51_balanced_dice_train.py',
        'policy_code':root/'step56_status_aware.py',
    }


def audit(root: Path):
    p=paths(root)
    # Fail closed; all required artifacts exist, with known hashes.
    for name,path in p.items():
        must(path.is_file(),f'Missing required {name}: {path}')
    reports={name:load(p[name]) for name in (
        'protocol_report','step51_report','step53_report','step54_report',
        'step55_report','step56_report')}
    lock,s51,s53,s54,s55,s56=(reports[k] for k in reports)
    hashes={key:sha256(path) for key,path in p.items()}
    valhash=hashes['validation_manifest']
    trainhash=hashes['train_manifest']
    ckhash=hashes['checkpoint']

    must(lock.get('status')=='PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED',
         'Step47 geographic lock not as expected')
    must(lock.get('scientific_publication_split_approved') is False,
         'Unexpected publication approval state; independently review protocol')
    must(lock.get('acquisition_independence_verified') is not True,
         'Acquisition provenance status differs from documented unresolved state')
    must(lock.get('output_sha256',{}).get(p['validation_manifest'].name)==valhash,
         'Validation manifest hash mismatch versus Step47')
    must(lock.get('output_sha256',{}).get(p['train_manifest'].name)==trainhash,
         'Training manifest hash mismatch versus Step47')

    must(s51.get('status')=='PASS_EXPLORATORY_ONLY' and
         s51.get('external_test_loaded') is False,
         'Step51 is not confirmed exploratory-only / external-test-free')
    must(s51.get('training_subset_limited') is False and
         s51.get('validation_subset_limited') is False,
         'Step51 must be complete full dataset run')
    must(s51.get('train_tiles_used')==2676 and s51.get('validation_tiles_used')==1005,
         'Step51 dataset sizes inconsistent')
    must(s51.get('lock_hashes',{}).get('train')==trainhash and
         s51.get('lock_hashes',{}).get('validation')==valhash,
         'Step51 manifest hashes differ')
    history=s51.get('history',[])
    must(len(history)==int(s51.get('completed_epochs',-1)) and len(history)>=7,
         'Step51 training history incomplete')
    best_epoch=min(history,key=lambda x:x['validation_combined_loss'])['epoch']
    must(best_epoch==7,'Step51 minimum combined loss checkpoint not epoch 7')
    close(s51['best_val_loss'],min(x['validation_combined_loss'] for x in history),
          'Step51 best validation loss')

    must(s53.get('status')=='COMPLETE_FULL_VALIDATION_STEP51' and
         s53.get('external_test_accessed') is False and
         s53.get('training_performed') is False,
         'Step53 full validation not confirmed read-only')
    must(s53.get('scan',{}).get('used')==1005 and
         s53.get('crosscheck_flag')=='OK' and
         s53.get('inputs',{}).get('step51_best_epoch')==7,
         'Step53 checkpoint or validation crosscheck mismatch')
    must(s53.get('inputs',{}).get('validation_manifest_sha256')==valhash and
         s53.get('inputs',{}).get('best_checkpoint_sha256')==ckhash,
         'Step53 hashes differ from on-disk artifacts')

    must(s54.get('status')=='PAIRED_FULL_VALIDATION_COMPLETE' and
         s54.get('external_test_accessed') is False and
         s54.get('validation_tiles_processed')==1005 and
         s54.get('validation_sources_analyzed')==113 and
         s54.get('bootstrap_source_resamples_valid')==2000,
         'Step54 paired full source bootstrap incomplete')
    must(s54.get('validation_manifest_sha256')==valhash and
         s54.get('checkpoint_sha256',{}).get('step51_balanced_dice')==ckhash,
         'Step54 provenance/hash mismatch')
    must(float(s54['paired_bootstrap_differences']['macro_iou']['delta_pp'])>0,
         'Step54 improvement sign unexpected')

    must(s55.get('status')=='COMPLETE_FULL_LOUISIANA_CONFLICT_AUDIT' and
         s55.get('external_test_accessed') is False and
         s55.get('validation_tiles_processed')==1005 and
         s55.get('source_images_analyzed')==113,
         'Step55 full audit incomplete')
    must(s55.get('validation_manifest_sha256')==valhash and
         s55.get('checkpoint_sha256')==ckhash,
         'Step55 provenance/hash mismatch')

    must(s56.get('status')=='COMPLETE_FULL_VALIDATION_STATUS_AUDIT' and
         s56.get('external_test_accessed') is False and
         s56.get('training_performed') is False and
         s56.get('validation_tiles_processed')==1005 and
         s56.get('source_images_analyzed')==113,
         'Step56 full audit incomplete')
    must(s56.get('validation_manifest_sha256')==valhash and
         s56.get('checkpoint_sha256')==ckhash,
         'Step56 provenance/hash mismatch')
    must(s56.get('step53_fixed_050_reproduced') is True,
         'Step56 failed 0.50 reference crosscheck')
    must(s56.get('selection_status')==
         'EXPLORATORY_VALIDATION_SELECTION_ONLY_NOT_FROZEN',
         'Step56 policy selection status unexpectedly changed')
    must(s56.get('best_exclusive_policy_on_same_validation')==POLICY,
         'Selected policy does not match audited policy')
    selected=s56.get('policies',{}).get(POLICY)
    must(isinstance(selected,dict) and selected.get('rule')=='flood_priority' and
         selected.get('exclusive') is True,
         'Selected policy rules unexpectedly changed')
    thresholds=[float(t) for t in selected.get('thresholds',[])]
    must(len(thresholds)==4 and thresholds==[0.9,0.2,0.8,0.7],
         'Selected thresholds changed')
    must(int(selected.get('building_overlap_pixels',-1))==0 and
         int(selected.get('road_overlap_pixels',-1))==0,
         'Within-category predictions are not exclusive')
    close(selected['macro_iou'],s56['best_exclusive_macro_iou'],
          'Selected macro IoU')
    for key,t in zip(CLASSES,thresholds):
        close(s53['per_class_best_on_validation'][key]['threshold'],t,
              'Threshold from Step53 '+key)
    independent=s56['policies']['fixed_050_independent']
    close(independent['macro_iou'],s53['results'][next(i for i,v in enumerate(s53['results'])
         if abs(float(v['threshold'])-.5)<1e-9)]['macro_iou'],
          'Step53-Step56 reference IoU')
    close(independent['macro_iou'],s54['point_estimates']['step51_balanced_dice']['macro_iou'],
          'Step54-Step56 reference IoU')
    close(s56['best_exclusive_delta_vs_independent_pp'],
          (selected['macro_iou']-independent['macro_iou'])*100,
          'Policy comparison delta percentage points')
    for key in CLASSES:
        m=selected['class_metrics'][key]
        tp,fp,fn=(int(m[k]) for k in ('tp','fp','fn'))
        close(m['iou'],tp/(tp+fp+fn),'Confusion counts IoU '+key)
        close(m['dice'],2*tp/(2*tp+fp+fn),'Confusion counts Dice '+key)

    audit_info={
        'checked_at_utc':datetime.now(timezone.utc).isoformat(),
        'required_paths':{name:str(path) for name,path in p.items()},
        'sha256':hashes,
        'checkpoint_epoch':7,
        'validation_tiles':1005,'validation_sources':113,
        'source_bootstrap_resamples':2000,
        'candidate_policy':POLICY,
        'candidate_thresholds':thresholds,
        'candidate_macro_iou':selected['macro_iou'],
        'fixed_050_independent_macro_iou':independent['macro_iou'],
        'check_status':'PASS_ARTIFACT_CONSISTENCY_ONLY',
    }
    return audit_info,selected,s54


def create(root: Path, output: Path):
    # No overwrite of previous lock; immutability is the point of this stage.
    must(not output.exists(),f'Lock directory already exists: {output}. Run --verify.')
    a,selected,s54=audit(root)
    result={
        'stage':57,
        'status':'CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'immutable_candidate':True,
        'lock_type':'CHECKSUM_PINNED_REPRODUCIBILITY_CANDIDATE',
        'model':{
            'architecture':'SiameseSwin512 (shared Swin-T encoder; implementation pinned by source hash)',
            'checkpoint_epoch':7,
            'checkpoint_path':a['required_paths']['checkpoint'],
            'checkpoint_sha256':a['sha256']['checkpoint'],
            'training_loss':'class-balanced BCE plus foreground Soft Dice',
        },
        'predictor':{
            'input_channels':'as implemented in hashed step42_pretrained_512_gpu_test.py',
            'outputs':list(CLASSES),
            'sigmoid_independent_per_channel':True,
            'thresholds':dict(zip(CLASSES,a['candidate_thresholds'])),
            'threshold_comparator':'>=',
            'exclusive_pairs':[[CLASSES[0],CLASSES[1]],[CLASSES[2],CLASSES[3]]],
            'rule':'flood_priority',
            'rule_detail':('Within each pair, if flooded probability >= its threshold, output flooded only; '
                           'otherwise, if nonflood probability >= its threshold, output nonflood only; '
                           'otherwise output neither. Building and road category outputs are NOT cross-exclusive.'),
            'prediction_function_source':'step56_status_aware.predict_policy',
            'code_sha256':{'architecture':a['sha256']['architecture_code'],
                           'training':a['sha256']['training_code'],
                           'policy':a['sha256']['policy_code']},
        },
        'validation_evidence':{
            'geography':'Louisiana_East only',
            'locked_validation_tiles':1005,
            'source_images':113,
            'macro_iou_candidate_validation_only':selected['macro_iou'],
            'class_metrics_candidate_validation_only':selected['class_metrics'],
            'macro_iou_fixed050_independent_validation_only':a['fixed_050_independent_macro_iou'],
            'paired_step54_macro_iou_delta_pp_fixed050':s54['paired_bootstrap_differences']['macro_iou'],
            'within_pair_overlap_building_pixels':0,
            'within_pair_overlap_road_pixels':0,
            'selected_from_same_validation':True,
        },
        'provenance':{'sha256':a['sha256'],
                      'file_paths':a['required_paths'],
                      'test_manifest_listing_not_read':True,
                      'external_images_not_accessed':True},
        'limitations':[
            'Acquisition independence of Louisiana train/validation sources remains unverified.',
            'Benchmark nonflood class is a labeling convention, not verified-negative flood status.',
            'The checkpoint, thresholds and decision family were selected using Louisiana validation; scores are optimistic.',
            'Within-pair exclusivity does not resolve potential building-versus-road mask overlap.',
            'Training/inference code is SHA-256 pinned but full software-environment and input preprocessing equivalence need independent review.',
            'SpaceNet8 provides benchmark segmentation annotations, not direct causal proof of flood damage.',
        ],
        'authorization':{
            'publication_split_approved':False,
            'acquisition_independence_verified':False,
            'external_test_authorized':False,
            'germany_test_accessed':False,
            'model_selection_open':False,
            'release_only_after_independent_human_protocol_review':True,
        },
        'next_required_review':[
            'Confirm train/validation source grouping and available acquisition identifiers.',
            'Confirm label semantics: nonflood convention, unknown flood status, masks and ignore pixels.',
            'Review exact preprocessing, sample loading, inference and channel order from pinned source.',
            'Confirm model and policy are selected irrevocably before any external evaluation.',
            'Approve/deny one-time external-domain assessment in a separate signed record.',
        ],
    }
    # Audit report and lock are immutable; write in new directory only.
    output.mkdir(parents=True,exist_ok=False)
    atomic_write(output/'step57_audit.json',json_bytes(a))
    atomic_write(output/'step57_candidate_lock.json',json_bytes(result))
    file_hashes={'step57_audit.json':sha256(output/'step57_audit.json'),
                 'step57_candidate_lock.json':sha256(output/'step57_candidate_lock.json')}
    atomic_write(output/'step57_integrity.json',json_bytes({
        'stage':57,'status':'LOCK_FILE_HASHES', 'sha256':file_hashes,
        'external_test_authorized':False}))
    summary=f'''# Step 57 — Candidate configuration lock (NOT external-test approval)\n\nStatus: {result['status']}\n\nCheckpoint: epoch 7; SHA-256 {a['sha256']['checkpoint']}\nValidation: 1,005 Louisiana tiles / 113 source images.\nPolicy: per-class flood priority, thresholds {a['candidate_thresholds']}\nValidation macro IoU (candidate): {selected['macro_iou']:.6f}\nFixed-0.50 independent validation macro IoU: {a['fixed_050_independent_macro_iou']:.6f}\n\nThe chosen result has selection bias and is NOT an independent test result.\nAcquisition independence and verified-negative semantics are unresolved.\nGermany data has not been accessed; external testing is NOT authorized.\n\nVerification: python step57_protocol_freeze.py --verify\n'''
    atomic_write(output/'README_STEP57.md',summary.encode('utf-8'))
    print('STEP57 CANDIDATE LOCK CREATED; NOT APPROVED FOR EXTERNAL TEST')
    print('Macro IoU (validation-selected):',selected['macro_iou'])
    print('Location:',output)


def verify(root: Path, output: Path):
    a,_,_=audit(root)
    lock=load(output/'step57_candidate_lock.json')
    manifest=load(output/'step57_integrity.json')
    must(lock.get('status')=='CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST',
         'Unexpected lock status')
    must(lock.get('authorization',{}).get('external_test_authorized') is False,
         'External-test status not false')
    must(lock.get('provenance',{}).get('sha256')==a['sha256'],
         'Source/report/checkpoint/manifest modified since candidate lock')
    for name,expected in manifest.get('sha256',{}).items():
        must(name in ('step57_audit.json','step57_candidate_lock.json'),
             'Unexpected output file in integrity manifest')
        must(sha256(output/name)==expected,f'Candidate lock integrity failure: {name}')
    must(set(manifest.get('sha256',{}))=={'step57_audit.json','step57_candidate_lock.json'},
         'Integrity manifest incomplete')
    print('STEP57 VERIFIED: candidate configuration checksum locked; NO external test authorized')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--root',type=Path,default=BASE,help='E:\\Flood_AI project root')
    p.add_argument('--output-dir',type=Path,default=None)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--create',action='store_true')
    group.add_argument('--verify',action='store_true')
    args=p.parse_args(argv)
    output=args.output_dir or args.root/'results'/'spacenet8_step57_candidate_lock'
    if args.preflight:
        info,sel,_=audit(args.root)
        print('PREFLIGHT PASS — 6 reports, 2 manifests, checkpoint, 3 source files; no GPU, no Germany')
        print('Checkpoint epoch:',info['checkpoint_epoch'])
        print('Policy:',info['candidate_policy'],'thresholds:',info['candidate_thresholds'])
        print('Validation macro IoU:',sel['macro_iou'])
        print('Unresolved provenance and label semantics; NO external-test approval')
    elif args.create: create(args.root,output)
    else: verify(args.root,output)
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('STEP57 FAILED:',str(exc),file=sys.stderr)
        sys.exit(1)
