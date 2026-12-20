#!/usr/bin/env python3
"""Step 87: Read-only final evaluation protocol lock, without opening test/validation records.

Run: --self-test, --preflight, --lock, --verify.
Requires existing Step86 complete artifacts and frozen Step74/75 checkpoints.
Python standard library only. This script DOES NOT implement test inference.
"""
import argparse, csv, hashlib, json, math, sys
from datetime import datetime, timezone
from pathlib import Path

OUT_DIR='step87_crisismmd_one_time_protocol_lock'
LABELS=['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
        'missing_or_found_people','not_humanitarian','other_relevant_information',
        'rescue_volunteering_or_donation_effort','vehicle_damage']
EXPECTED={
 'step73_report.json':'c85f61066f6d63b35f56166313c637db13f5704ceaaec3eb147614a901191db8',
 'step74_report.json':'8bf0e062474bf6c46e341f7c1f2c13ea2830b900d0aa184b4c5caed26dbd7009',
 'step75_report.json':'b137b28ed19bb227a0485e167b2eb514be774e0d142f79fd3e5d500cf664c0c2',
 'image_checkpoint':'58aa63ced287582e8ce49fc7fa831eaec14f1108955770c9bc18335a23ea8da4',
 'text_config':'676724adfa1a2c5cebe7606bc3544d6dbdb2ffd035e8b29e2c1c1020f7dfdb6f',
}
PATHS={
 'step73_report.json':'results/step73_crisismmd_event_lock/step73_report.json',
 'step74_report.json':'results/step74_crisismmd_text_baseline/step74_report.json',
 'step75_report.json':'results/step75_crisismmd_image_baseline/step75_report.json',
 'image_checkpoint':'results/step75_crisismmd_image_baseline/best_checkpoint.pt',
 'text_config':'results/step74_crisismmd_text_baseline/best_checkpoint/config.json',
 'text_weights':'results/step74_crisismmd_text_baseline/best_checkpoint/model.safetensors',
 'tokenizer_config':'results/step74_crisismmd_text_baseline/tokenizer/tokenizer_config.json',
 'step86_report':'results/step86_crisismmd_frozen_fusion_readiness/step86_report.json',
 'step86_decision':'results/step86_crisismmd_frozen_fusion_readiness/step86_frozen_primary_decision.json',
 'step86_integrity':'results/step86_crisismmd_frozen_fusion_readiness/step86_integrity.json',
}
OUTPUT_FILES=('step87_report.json','step87_frozen_evaluation_protocol.json',
              'step87_checkpoint_inventory.csv','step87_metrics_spec.csv','step87_readiness_gates.csv','STEP87_PROTOCOL.md')

def ensure(ok,msg):
 if not ok: raise RuntimeError(msg)

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def read(path):return json.loads(path.read_text(encoding='utf-8'))

def save(path,obj):path.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def csv_write(path,rows,cols):
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='raise');w.writeheader();w.writerows(rows)

def get_inputs(root):
 # Explicit allowlist: NEVER construct, open, stat, or hash a validation/test manifest.
 files={key:root/relative for key,relative in PATHS.items()}
 for key,p in files.items():ensure(p.is_file(),'Required frozen source missing: '+key+' ('+str(p)+')')
 hashed={key:digest(p) for key,p in files.items()}
 for key,expected in EXPECTED.items():ensure(hashed[key]==expected,'SHA-256 mismatch for original locked artifact: '+key)
 r73=read(files['step73_report.json']);r74=read(files['step74_report.json']);r75=read(files['step75_report.json'])
 r86=read(files['step86_report']);d86=read(files['step86_decision']);i86=read(files['step86_integrity'])
 ensure(r73.get('status')=='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED','Step73 status invalid')
 ensure(r73.get('validation_event')=='hurricane_irma' and r73.get('test_event')=='srilanka_floods','Event lock changed')
 ensure(r74.get('status')==r75.get('status')=='TRAINING_COMPLETE','Training baseline status invalid')
 ensure(r74.get('reserved_test_accessed') is False and r75.get('reserved_test_accessed') is False,'Baseline test access flag unexpected')
 ensure(r86.get('status')=='DEVELOPMENT_BASELINE_FROZEN_TEST_NOT_RUN','Step86 audit not completed')
 ensure(r86.get('test_records_read') is False and r86.get('validation_records_read') is False,'Step86 read reserved records')
 ensure(d86.get('status')=='PRIMARY_FUSION_BASELINE_FROZEN_DEVELOPMENT_ONLY','Step86 decision invalid')
 ensure(d86.get('primary_output')=='uncalibrated_probabilities','Step86 primary rule changed')
 ensure(d86.get('primary_model')=='frozen_probability_late_fusion' and d86.get('text_weight')==.75 and d86.get('image_weight')==.25,'Step86 weights changed')
 ensure(d86.get('locked_test_event')=='srilanka_floods','Reserved test designation changed')
 ensure(d86.get('independent_final_test_performed') is False,'Test already performed per frozen decision')
 ensure(r74.get('labels')==LABELS and r75.get('labels')==LABELS,'Eight-class label order mismatch')
 ensure(r74.get('max_length')==128 and r75.get('image_size')==224,'Original preprocessing configuration mismatch')
 ensure(r75.get('architecture')=='swin_tiny_patch4_window7_224.ms_in1k','Original image architecture changed')
 ensure(r74.get('model_name')=='xlm-roberta-base','Original text architecture changed')
 ensure(r86.get('n_development_oof')==12556,'OOF record count changed')
 ensure(i86.get('source_sha256')==r86.get('source_sha256')==d86.get('source_sha256'),'Step86 source chain mismatch')
 expected_files={'step86_report.json','step86_frozen_primary_decision.json','step86_readiness_gates.csv','step86_metric_decision_table.csv','STEP86_REVIEW.md'}
 ensure(set(i86.get('files_sha256',{}))==expected_files,'Step86 output file inventory changed')
 frozen_dir=files['step86_report'].parent
 for name,hashval in i86['files_sha256'].items():
  p=frozen_dir/name
  ensure(p.is_file() and digest(p)==hashval,'Step86 integrity mismatch: '+name)
 # The original model weight checksum is established here and then frozen by Step87.
 inv=[{'asset':key,'relative_path':PATHS[key],'sha256':hashed[key], 'bytes':files[key].stat().st_size}
      for key in PATHS]
 return {'r73':r73,'r74':r74,'r75':r75,'r86':r86,'d86':d86,'inventory':inv}

def build(s):
 r74,r75,r86=s['r74'],s['r75'],s['r86']
 metrics=[
  ('accuracy','correct predictions / N','all records','percentage'),
  ('macro_f1','arithmetic mean of F1 across 8 fixed classes; zero_division=0','all records','fraction'),
  ('weighted_f1','support-weighted mean of 8 class F1 scores','all records','fraction'),
  ('per_class_precision_recall_f1','precision/recall/F1/support for each locked label','all 8 labels','fraction and count'),
  ('confusion_matrix','8x8 rows=true class, columns=predicted class','all 8 labels','counts'),
  ('nll','mean negative log of true-class probability, epsilon=1e-12','all records','nats'),
  ('multiclass_brier','mean sum_k(p_k - onehot(y)_k)^2','all records','score'),
  ('ece_10_bins','10 equal-width maximum-probability bins, count-weighted absolute gap','all records','fraction'),
  ('event_and_class_support','class proportions and zero-support flags; single-event limitation','all 8 labels','counts'),
  ('missing_failure_count','explicit count of unreadable images/absent text/inference errors','all records','counts'),
  ('paired_correctness','fused vs text and fused vs image; discordant counts','same sample identities','counts'),
  ('descriptive_bootstrap','identity-group resampling within event, predeclared 1000 draws, seed 42; NOT across-event CI','one event only','interval'),
 ]
 gates=[
  ('locked_development_decision','PASS','Step86 source chain and primary 75:25 uncalibrated rule verified'),
  ('model_artifact_sha256','PASS','Full-training text and image weight artifacts hashed and anchored to source evidence'),
  ('preprocessing_specification','PASS','XLM-R maxlen 128; Swin-T 224px ImageNet normalization documented'),
  ('single_event_validation_selection','CAUTION','Hurricane Irma selected the fusion alpha; its metrics are post-selection'),
  ('reserved_test_not_blind','CAUTION','Sri Lanka publisher labels were previously visible; one-time evaluation is not strictly blinded'),
  ('rare_class_support','NOT_ESTABLISHED','23 missing/found and 134 vehicle damage development examples, zero OOF fusion predictions'),
  ('near_duplicate_screening','NOT_ESTABLISHED','Semantic/text/image near-duplicate audit across event boundaries not complete'),
  ('calibration_transfer','NOT_ESTABLISHED','Fold-specific OOF calibrators not transferable by assumption; uncalibrated baseline selected'),
  ('cross_lingual_and_attention','NOT_ESTABLISHED','No genuine multilingual assessment or trainable attention fusion'),
  ('one_time_test_execution','BLOCKED','Step87 is a protocol lock only and never reads Sri Lanka data'),
 ]
 protocol={
  'stage':87,'protocol_name':'CrisisMMD frozen probability late fusion — one-time independent evaluation specification',
  'status':'FINAL_EVALUATION_PROTOCOL_LOCKED_TEST_NOT_RUN',
  'task':'eight-class humanitarian tweet/image classification',
  'model_configuration':{
   'text':'xlm-roberta-base, original Step74 best_checkpoint and tokenizer; max_length=128; deterministic eval',
   'image':'swin_tiny_patch4_window7_224.ms_in1k, original Step75 best_checkpoint.pt; evaluation transform: resize to 256 with bicubic, center crop 224, ImageNet RGB normalization',
   'image_mean':[.485,.456,.406],'image_sd':[.229,.224,.225],
   'labels':LABELS,'fusion_text_weight':.75,'fusion_image_weight':.25,
   'fusion_rule':'p_fusion = 0.75*p_text + 0.25*p_image',
   'probabilities':'softmax from both frozen checkpoints, then convex average; no temperature scaling',
   'classification':'argmax fused probability; no class thresholds, rejection, or class-weight adjustments',
   'model_weights_changed':False,'seed_for_deterministic_operations':42,
  },
  'source_artifacts':[x for x in s['inventory']],
  'candidate_external_event':'srilanka_floods',
  'historical_event_use':'hurricane_irma previously used to select alpha=0.75; cannot be independent fusion holdout',
  'blinding_status':'prospectively reserved but NOT strictly blinded (publisher annotations historically visible)',
  'protocol_only_no_test_access':True,
  'execution_guards':{
   'requires_separate_explicit_future_inference_script':True,
   'at_most_one_final_test_execution':'record a unique immutable run receipt and abort if receipt already exists',
   'pre_run_integrity':'re-verify Step87 outputs and every frozen checkpoint hash; preserve Step73 test manifest checksum without opening during protocol stage',
   'pre_run_checklist':'identify event/identity overlaps and possible near duplicates; document known publisher label exposure',
   'no_tuning':'no edits to checkpoints, class order, alpha, model selection, transforms, confidence thresholds, or temperatures after test results',
   'failure_policy':'record every input/preprocessing/inference failure and its reason; no silent dropping, model replacement, or relabeling; report denominators and incomplete cases; halt on source mismatch',
   'predictions_before_labels':'when separately implemented, record timestamped frozen prediction file and SHA-256 before joining labels for metrics',
   'error_analysis':'descriptive only; do not revise chosen model based on reserved test labels',
   'statistical_scope':'test event is one disaster, so within-event bootstrap does not measure between-disaster generalization',
   'test_code_included_here':False,
  },
  'prespecified_metrics':metrics,
  'planned_tables':['class support','accuracy/macro-F1/weighted-F1','per-class precision/recall/F1','confusion matrix',
                    'ECE/NLL/Brier','paired baseline comparisons','failure count','limitations'],
  'gates':[{'gate':a,'status':b,'detail':c} for a,b,c in gates],
  'limitations':s['d86']['scientific_limitations'],
  'primary_baseline_ready_for_confirmatory_claim':False,
  'no_external_evaluation_performed':True,
 }
 report={'stage':87,'status':'FINAL_EVALUATION_PROTOCOL_LOCKED_TEST_NOT_RUN',
         'created_utc':datetime.now(timezone.utc).isoformat(),
         'development_records':12556,'validation_event':'hurricane_irma','reserved_event':'srilanka_floods',
         'text_weight':.75,'image_weight':.25,'primary_probabilities':'uncalibrated',
         'frozen_text_checkpoint_sha256':next(x['sha256'] for x in s['inventory'] if x['asset']=='text_weights'),
         'frozen_image_checkpoint_sha256':next(x['sha256'] for x in s['inventory'] if x['asset']=='image_checkpoint'),
         'step86_report_sha256':next(x['sha256'] for x in s['inventory'] if x['asset']=='step86_report'),
         'gates':protocol['gates'],'test_records_read':False,'validation_records_read':False,
         'training_performed':False,'inference_performed':False,'calibration_fitted':False,
         'test_evaluation_performed':False,'confirmatory_generalization_established':False,
         'summary':'Evaluation design frozen; execution intentionally blocked. A new independent event with unseen annotations is preferable.'}
 return protocol,report,metrics,gates

def perform(root,out,preflight=False):
 s=get_inputs(root)
 p,r,m,g=build(s)
 if preflight:
  print('STEP87 PREFLIGHT PASS: original checkpoints + Step86 decision verified; NO validation/test access.')
  return
 ensure(not out.exists(),'Output already exists: '+str(out)+'; immutable protocol will not overwrite it. Run --verify instead.')
 out.mkdir(parents=True)
 save(out/OUTPUT_FILES[0],r);save(out/OUTPUT_FILES[1],p)
 csv_write(out/OUTPUT_FILES[2],s['inventory'],['asset','relative_path','sha256','bytes'])
 csv_write(out/OUTPUT_FILES[3],[dict(zip(('metric','definition','scope','unit'),x)) for x in m],['metric','definition','scope','unit'])
 csv_write(out/OUTPUT_FILES[4],[dict(zip(('gate','status','detail'),x)) for x in g],['gate','status','detail'])
 review='''# Step 87 — Frozen final-evaluation protocol (NOT test execution)\n\n**Primary**: frozen Step74 XLM-R plus Step75 Swin-T, softmax probabilities fused with 0.75 text and 0.25 image. No temperature scaling.\n\n**Status**: documentation and SHA-256 protocol lock only. No Sri Lanka/Irma records opened, and no test predictions produced.\n\n**Interpretation**: current development OOF macro-F1 is 0.3609 for fusion; alpha was selected earlier using Hurricane Irma. Therefore results are exploratory and do not establish new-event generalization. The Sri Lanka data is historically label-exposed, not strictly blind.\n\n**One-time future assessment**: a separately written execution tool must check all hashes, use the identical checkpoint and preprocessors, freeze predictions before reading evaluation labels, report the fixed 8-class metric plan and all failures, and prevent a repeat evaluation. No changes to weights or thresholds using test labels.\n\n**Claim restrictions**: do not claim a trained attention-fusion model, tested cross-lingual robustness, reliable rare-class recall, or calibrated certainty. Prefer a new label-blinded independent disaster event for confirmatory claims.\n'''
 (out/OUTPUT_FILES[5]).write_text(review,encoding='utf-8')
 integrity={'stage':87,'status':'FINAL_EVALUATION_PROTOCOL_LOCKED_TEST_NOT_RUN',
            'source_sha256':{x['asset']:x['sha256'] for x in s['inventory']},
            'files_sha256':{x:digest(out/x) for x in OUTPUT_FILES},
            'test_records_read':False}
 save(out/'step87_integrity.json',integrity)
 print('STEP87 PROTOCOL LOCKED:',out/'step87_report.json')
 print('NO TEST OR VALIDATION DATA ACCESSED.')

def verify(root,out):
 ensure(out.is_dir(),'Step87 output missing; run --lock first')
 integrity=read(out/'step87_integrity.json')
 ensure(integrity.get('stage')==87 and integrity.get('test_records_read') is False,'Step87 integrity invalid')
 ensure(set(integrity.get('files_sha256',{}))==set(OUTPUT_FILES),'Step87 inventory mismatch')
 for name,d in integrity['files_sha256'].items():
  ensure((out/name).is_file() and digest(out/name)==d,'Step87 modified output: '+name)
 s=get_inputs(root)
 ensure(integrity['source_sha256']=={x['asset']:x['sha256'] for x in s['inventory']},'Frozen sources have changed')
 protocol=read(out/'step87_frozen_evaluation_protocol.json')
 report=read(out/'step87_report.json')
 p,r,_,_=build(s)
 ensure(protocol==p,'Protocol no longer matches verified frozen decision')
 for key in ('stage','status','development_records','reserved_event','frozen_text_checkpoint_sha256','frozen_image_checkpoint_sha256','gates'):
  ensure(report.get(key)==r.get(key),'Step87 report mismatch: '+key)
 ensure(report['test_evaluation_performed'] is False and report['test_records_read'] is False,'Test execution flag changed')
 print('STEP87 VERIFIED: immutable protocol and checkpoint hashes, no reserved data access.')

def selftest():
 ensure(len(LABELS)==8 and len(set(LABELS))==8,'Bad class mapping')
 ensure(set(PATHS)=={'step73_report.json','step74_report.json','step75_report.json','image_checkpoint','text_config','text_weights','tokenizer_config','step86_report','step86_decision','step86_integrity'},'Unexpected input list')
 ensure(all('test' not in v.lower() and 'validation.csv' not in v.lower() for v in PATHS.values()),'Restricted source opened by design')
 ensure(math.isclose(.75+.25,1.),'Bad fusion weights')
 print('STEP87 SELF-TEST PASS: immutable design, eight labels, explicit safe input allowlist.')

def main():
 a=argparse.ArgumentParser(description=__doc__)
 group=a.add_mutually_exclusive_group(required=True)
 for flag in ('self-test','preflight','lock','verify'):group.add_argument('--'+flag,action='store_true')
 a.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
 a.add_argument('--output',type=Path)
 x=a.parse_args();o=x.output or x.root/'results'/OUT_DIR
 try:
  if x.self_test:selftest()
  elif x.preflight:perform(x.root,o,True)
  elif x.lock:perform(x.root,o)
  else:verify(x.root,o)
 except (RuntimeError,ValueError,KeyError,FileNotFoundError) as exc:a.exit(2,'ERROR: '+str(exc)+'\n')

if __name__=='__main__':main()
