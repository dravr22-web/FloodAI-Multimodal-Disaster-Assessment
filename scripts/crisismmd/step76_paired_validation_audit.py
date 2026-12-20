#!/usr/bin/env python3
"""Step 76: paired CrisisMMD validation predictions audit; NEVER reads reserved test.

Python 3.11 stdlib only. Inputs: locked Step73 humanitarian_validation.csv,
Step74 and Step75 validation prediction files and reports. No inference/training.
"""
import argparse, csv, hashlib, json, math, random, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS=['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
'missing_or_found_people','not_humanitarian','other_relevant_information',
'rescue_volunteering_or_donation_effort','vehicle_damage']
SPLIT='hurricane_irma'; TEST='srilanka_floods'; EXPECT_N=4504

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
 return h.hexdigest()
def readcsv(p):
 with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savejson(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8');t.replace(p)
def savecsv(p,rows,keys):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def ident(r):return (str(r['event']),str(r['tweet_id']),str(r['image_id']))
def index(rows,source):
 d={}
 for i,r in enumerate(rows):
  if not {'event','tweet_id','image_id','true_label','predicted_label'}<=r.keys():raise ValueError(f'{source}: required prediction column missing')
  k=ident(r)
  if k in d:raise ValueError(f'{source}: duplicate record identity {k}')
  if r['true_label'] not in LABELS or r['predicted_label'] not in LABELS:raise ValueError(f'{source}: unknown label at {i}')
  if k[0]!=SPLIT:raise ValueError(f'{source}: unexpected event {k[0]}')
  d[k]=r
 return d

def metrics(rows, predkey):
 n=len(rows);true=[r['true_label'] for r in rows];pred=[r[predkey] for r in rows]
 res=[]; f1s=[];weight=0
 for c in LABELS:
  tp=sum(a==c and b==c for a,b in zip(true,pred));fp=sum(a!=c and b==c for a,b in zip(true,pred));fn=sum(a==c and b!=c for a,b in zip(true,pred))
  s=tp+fn;p=tp/(tp+fp) if tp+fp else 0.;r=tp/s if s else 0.;f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
  res.append({'class':c,'support':s,'precision':p,'recall':r,'f1':f,'tp':tp,'fp':fp,'fn':fn});f1s.append(f);weight+=s*f
 return {'n':n,'accuracy':sum(a==b for a,b in zip(true,pred))/n,'macro_f1':sum(f1s)/len(LABELS),'weighted_f1':weight/n,'per_class':res}

def mcnemar(b,c):
 # Exact two-sided binomial sign test, conditional on discordant successes
 n=b+c
 if n==0:return 1.
 k=min(b,c)
 # Use stable binomial cumulative probability (Python math.comb arbitrary precision)
 p=min(1.,2*sum(math.comb(n,i) for i in range(k+1))/(2**n))
 return p

def bootstrap(rows,B,seed):
 # Group resampling: correlated same-tweet image records kept together.
 groups=defaultdict(list)
 for r in rows:groups[r['group_id']].append(r)
 keys=sorted(groups);rng=random.Random(seed);deltas=[]
 for _ in range(B):
  batch=[]
  for _ in keys:batch.extend(groups[keys[rng.randrange(len(keys))]])
  a=metrics(batch,'text_pred')['macro_f1'];b=metrics(batch,'image_pred')['macro_f1'];deltas.append(a-b)
 deltas.sort();lo=deltas[int(.025*(B-1))];hi=deltas[int(.975*(B-1))]
 return {'unit':'Step73 connected identity group, within the single Hurricane Irma event',
         'group_count':len(keys),'resamples':B,'seed':seed,
         'delta_text_minus_image_macro_f1':metrics(rows,'text_pred')['macro_f1']-metrics(rows,'image_pred')['macro_f1'],
         'percentile_95ci':[lo,hi],
         'limitation':'Within-event group bootstrap; does NOT quantify uncertainty across disaster events and does not establish generalizable superiority.'}

def loadinputs(root):
 lock=root/'results'/'step73_crisismmd_event_lock'
 txt=root/'results'/'step74_crisismmd_text_baseline'
 img=root/'results'/'step75_crisismmd_image_baseline'
 paths={'lock_report':lock/'step73_report.json','lock_integrity':lock/'step73_integrity.json','manifest':lock/'humanitarian_validation.csv',
  'text_report':txt/'step74_report.json','image_report':img/'step75_report.json',
  'text_predictions':txt/'best_validation_predictions.csv','image_predictions':img/'best_validation_predictions.csv'}
 for k,p in paths.items():
  if not p.is_file():raise FileNotFoundError(f'Missing {k}: {p}')
 lr=json.loads(paths['lock_report'].read_text(encoding='utf-8'));integ=json.loads(paths['lock_integrity'].read_text(encoding='utf-8'))
 tr=json.loads(paths['text_report'].read_text(encoding='utf-8'));ir=json.loads(paths['image_report'].read_text(encoding='utf-8'))
 if lr.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED' or lr.get('validation_event')!=SPLIT or lr.get('test_event')!=TEST:
  raise ValueError('Step73 lock or event protocol unexpected')
 locked=integ.get('locked_files_sha256',{})
 for name,path in (('step73_report.json',paths['lock_report']),('humanitarian_validation.csv',paths['manifest'])):
  if locked.get(name)!=sha(path):raise ValueError(f'Step73 SHA mismatch: {name}')
 if tr.get('stage')!=74 or tr.get('status')!='TRAINING_COMPLETE' or ir.get('stage')!=75 or ir.get('status')!='TRAINING_COMPLETE':
  raise ValueError('Baseline training reports are not completed Steps 74/75')
 for name,report in [('text',tr),('image',ir)]:
  prov=report.get('provenance',{})
  if prov.get('validation_csv_sha256')!=sha(paths['manifest']) or prov.get('step73_report_sha256')!=sha(paths['lock_report']):
   raise ValueError(f'{name}: baseline inputs differ from locked Step73 manifest')
  if report.get('reserved_test_accessed') is not False:raise ValueError(f'{name}: test-access status not false')
  if report.get('labels')!=LABELS:raise ValueError(f'{name}: label order mismatch')
 manifest=readcsv(paths['manifest']); t=index(readcsv(paths['text_predictions']),'Step74');v=index(readcsv(paths['image_predictions']),'Step75')
 if len(manifest)!=EXPECT_N:raise ValueError(f'Unexpected Step73 validation size: {len(manifest)}')
 if len(t)!=len(manifest) or len(v)!=len(manifest):raise ValueError('Prediction row counts do not match manifest')
 joined=[];seen=set()
 for m in manifest:
  k=ident(m)
  if k in seen:raise ValueError('Duplicate validation manifest identity')
  seen.add(k)
  if m.get('task')!='humanitarian' or m.get('split')!='validation' or m.get('event')!=SPLIT:raise ValueError('Invalid validation manifest event/task')
  if k not in t or k not in v:raise ValueError(f'Unmatched predictions for {k}')
  if t[k]['true_label']!=m['label'] or v[k]['true_label']!=m['label']:raise ValueError(f'Ground-truth mismatch for {k}')
  joined.append({'event':m['event'],'tweet_id':m['tweet_id'],'image_id':m['image_id'],'group_id':m['group_id'],
    'true_label':m['label'],'text_pred':t[k]['predicted_label'],'image_pred':v[k]['predicted_label']})
 if set(t)!=seen or set(v)!=seen:raise ValueError('Prediction files contain extra or missing record identities')
 mt=metrics(joined,'text_pred');mi=metrics(joined,'image_pred')
 for name,recomputed,rep in [('text',mt,tr),('image',mi,ir)]:
  claimed=rep['best_validation_metrics']
  for metric in ('accuracy','macro_f1','weighted_f1'):
   if abs(recomputed[metric]-claimed[metric])>1e-10:raise ValueError(f'{name}: recomputed {metric} does not match saved report')
 return paths,joined,mt,mi

def produce(root,B,seed):
 paths,rows,mt,mi=loadinputs(root)
 out=root/'results'/'step76_crisismmd_paired_validation'
 if (out/'step76_report.json').exists():raise FileExistsError('Existing Step76 report. Refusing to overwrite. Use --verify.')
 out.mkdir(parents=True,exist_ok=True)
 a=b=c=d=0;agreements=0
 joined=[]
 for r in rows:
  tc=r['text_pred']==r['true_label'];ic=r['image_pred']==r['true_label']
  if tc and ic:a+=1
  elif tc:b+=1
  elif ic:c+=1
  else:d+=1
  agreements+=r['text_pred']==r['image_pred']
  joined.append({**r,'text_correct':int(tc),'image_correct':int(ic),'agree':int(r['text_pred']==r['image_pred'])})
 boot=bootstrap(rows,B,seed)
 oracle_correct=a+b+c
 summary={'stage':76,'status':'PAIRED_VALIDATION_AUDIT_COMPLETE','created_utc':datetime.now(timezone.utc).isoformat(),
  'model_training_performed':False,'model_inference_performed':False,'test_manifest_or_records_accessed':False,
  'validation_event':SPLIT,'n':len(rows),'text_metrics':{k:v for k,v in mt.items() if k!='per_class'},
  'image_metrics':{k:v for k,v in mi.items() if k!='per_class'},
  'pair_outcomes':{'both_correct':a,'text_only_correct':b,'image_only_correct':c,'both_wrong':d,
                   'prediction_agreements':agreements,'prediction_disagreements':len(rows)-agreements},
  'mcnemar_exact_two_sided_p':mcnemar(b,c),'identity_group_bootstrap':boot,
  'oracle_upper_bound_validation_accuracy':oracle_correct/len(rows),
  'oracle_note':'UNATTAINABLE analysis-only upper bound: assumes oracle knows which modality is correct. NOT a trained fusion result.',
  'late_fusion_status':'NOT_EVALUATED: prior prediction files contain hard labels only, no logits/probabilities. A separate validation-only inference step is required for probability blending.',
  'limitations':['Only one validation disaster event; no across-event confidence interval',
  'Single seed per baseline','Rare-class macro-F1 unstable','No image/text near-duplicate clearance',
  'No probability calibration or fusion claim','Sri Lanka test remains unaccessed'],
  'input_sha256':{k:sha(p) for k,p in paths.items()}}
 savecsv(out/'step76_aligned_validation_predictions.csv',joined,list(joined[0]))
 classrows=[]
 for x,y in zip(mt['per_class'],mi['per_class']):classrows.append({'class':x['class'],'support':x['support'],
  'text_f1':x['f1'],'image_f1':y['f1'],'f1_delta_text_minus_image':x['f1']-y['f1'],
  'text_recall':x['recall'],'image_recall':y['recall']})
 savecsv(out/'step76_per_class_comparison.csv',classrows,list(classrows[0]))
 savejson(out/'step76_report.json',summary)
 doc=['# Step 76 — Paired validation error audit','','Hurricane Irma, validation only; 4,504 aligned records.','',
 f"Text macro-F1: {mt['macro_f1']:.6f}; image macro-F1: {mi['macro_f1']:.6f}.",
 f'Both correct: {a}; text-only correct: {b}; image-only correct: {c}; both wrong: {d}.',
 f'McNemar exact two-sided p-value: {summary["mcnemar_exact_two_sided_p"]:.6g}.',
 f'Identity-group bootstrap macro-F1 difference 95% CI: [{boot["percentile_95ci"][0]:.6f}, {boot["percentile_95ci"][1]:.6f}].',
 f'Oracle accuracy upper bound (NOT a fusion model): {oracle_correct/len(rows):.6f}.','',
 '## Interpretation','Paired correctness and a within-event identity-group bootstrap describe validation differences only.',
 'No model was trained; no image/text model inference or test-set access occurred.',
 'Best-checkpoint predictions have no calibrated probabilities. Do NOT report late-fusion performance from this step.',
 'Next: obtain matched validation logits using frozen checkpoints, fit/select fusion on development data only, and evaluate with a clearly documented protocol.']
 (out/'STEP76_REVIEW.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
 tracked=['step76_report.json','step76_aligned_validation_predictions.csv','step76_per_class_comparison.csv','STEP76_REVIEW.md']
 savejson(out/'step76_integrity.json',{'stage':76,'outputs_sha256':{n:sha(out/n) for n in tracked},'source_sha256':summary['input_sha256']})
 print('Step76 complete. Output:',out,'\nBoth correct:',a,'text only:',b,'image only:',c,'both wrong:',d,'\nMcNemar p:',summary['mcnemar_exact_two_sided_p'])

def verify(root):
 out=root/'results'/'step76_crisismmd_paired_validation';p=out/'step76_integrity.json'
 data=json.loads(p.read_text(encoding='utf-8'))
 for name,digest in data['outputs_sha256'].items():
  if sha(out/name)!=digest:raise ValueError('Step76 output modified: '+name)
 paths,rows,mt,mi=loadinputs(root)
 for name,digest in data['source_sha256'].items():
  if sha(paths[name])!=digest:raise ValueError('Step76 source changed: '+name)
 print('PASS: all Step76 output/source hashes match; matched rows:',len(rows))

def selftest():
 rows=[{'true_label':'not_humanitarian','text_pred':'not_humanitarian','image_pred':'not_humanitarian','group_id':'a'},
       {'true_label':'vehicle_damage','text_pred':'vehicle_damage','image_pred':'not_humanitarian','group_id':'b'},
       {'true_label':'vehicle_damage','text_pred':'not_humanitarian','image_pred':'vehicle_damage','group_id':'b'}]
 assert metrics(rows,'text_pred')['accuracy']==2/3
 assert mcnemar(1,1)==1 and mcnemar(0,4)==0.125
 assert bootstrap(rows,20,42)['group_count']==2
 print('PASS: paired metrics, exact McNemar and group-bootstrap self-tests')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',default=r'E:\Flood_AI');g=ap.add_mutually_exclusive_group(required=True)
 for k in ('preflight','audit','verify','self-test'):g.add_argument('--'+k,action='store_true')
 ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args();root=Path(args.root)
 if args.self_test:selftest()
 elif args.preflight:
  paths,rows,mt,mi=loadinputs(root);print('PASS: Step73 lock, Step74/75 evidence, matched validations:',len(rows));print('Text macro-F1',mt['macro_f1'],'Image macro-F1',mi['macro_f1'])
 elif args.audit:
  if args.bootstrap<100:raise ValueError('--bootstrap must be >=100')
  produce(root,args.bootstrap,args.seed)
 else:verify(root)
if __name__=='__main__':
 try:main()
 except Exception as e:
  print('STEP76 ERROR:',type(e).__name__,str(e),file=sys.stderr);sys.exit(1)
