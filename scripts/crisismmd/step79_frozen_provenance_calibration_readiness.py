#!/usr/bin/env python3
"""Step 79: read-only frozen-model replay and calibration readiness audit.

Requires ONLY existing Step 73/74/75/77/78 outputs in E:\\Flood_AI.
Never reads the Sri Lanka test manifest, retrains, runs inference, fits temperature,
retunes fusion weights, or changes previously locked artifacts.

Commands: --preflight, --audit, --verify, --self-test.
"""
import argparse, csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS=['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
        'missing_or_found_people','not_humanitarian','other_relevant_information',
        'rescue_volunteering_or_donation_effort','vehicle_damage']
N=4504
VAL='hurricane_irma'
TEST='srilanka_floods'
PCOLS=['p'+str(i) for i in range(8)]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def jread(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def cread(p):
    with Path(p).open('r',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def cwrite(p,rows,cols):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.partial')
    with t.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
    t.replace(p)

def jwrite(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.partial')
    t.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8');t.replace(p)

def key(r):return (r['event'],str(r['tweet_id']),str(r['image_id']))

def inputs(root):
    d=root/'results'
    lock=d/'step73_crisismmd_event_lock'
    text=d/'step74_crisismmd_text_baseline'
    image=d/'step75_crisismmd_image_baseline'
    fusion=d/'step77_crisismmd_frozen_fusion'
    rel=d/'step78_crisismmd_fusion_reliability'
    paths={
       'step73_report':lock/'step73_report.json','step73_integrity':lock/'step73_integrity.json',
       'manifest':lock/'humanitarian_validation.csv',
       'step74_report':text/'step74_report.json','step75_report':image/'step75_report.json',
       'text_original':text/'best_validation_predictions.csv','image_original':image/'best_validation_predictions.csv',
       'text_checkpoint_config':text/'best_checkpoint'/'config.json',
       'image_checkpoint':image/'best_checkpoint.pt',
       'step77_report':fusion/'step77_report.json','step77_integrity':fusion/'step77_integrity.json',
       'text_prob':fusion/'text_validation_probabilities.csv',
       'image_prob':fusion/'image_validation_probabilities.csv',
       'fusion_prob':fusion/'step77_selected_fusion_validation_predictions.csv',
       'fusion_grid':fusion/'step77_fusion_grid.csv',
       'step78_report':rel/'step78_report.json','step78_integrity':rel/'step78_integrity.json',
       'replay_disagreements':rel/'step78_checkpoint_replay_disagreements.csv'
    }
    for name,p in paths.items():
        if not p.is_file():raise RuntimeError('Missing required '+name+': '+str(p))
    lockr=jread(paths['step73_report']);locki=jread(paths['step73_integrity'])
    r77=jread(paths['step77_report']);i77=jread(paths['step77_integrity'])
    r78=jread(paths['step78_report']);i78=jread(paths['step78_integrity'])
    if lockr.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED' or lockr.get('validation_event')!=VAL or lockr.get('test_event')!=TEST or lockr.get('test_is_blind') is not False:
        raise RuntimeError('Step73 event lock provenance inconsistent')
    for filename,p in [('step73_report.json',paths['step73_report']),('humanitarian_validation.csv',paths['manifest'])]:
        if locki.get('locked_files_sha256',{}).get(filename)!=sha(p):raise RuntimeError('Step73 SHA mismatch: '+filename)
    if r77.get('status')!='VALIDATION_LATE_FUSION_COMPLETE' or r77.get('test_accessed') is not False or r77.get('selected_text_weight')!=0.75 or r77.get('n_validation')!=N:
        raise RuntimeError('Step77 provenance/selection mismatch')
    if r78.get('status')!='READ_ONLY_VALIDATION_RELIABILITY_AUDIT_COMPLETE' or r78.get('test_accessed') is not False or r78.get('calibration_fitted') is not False:
        raise RuntimeError('Step78 provenance mismatch')
    for meta,folder,expected_count in [(i77,fusion,6),(i78,rel,6)]:
        files=meta.get('files_sha256',{})
        if len(files)!=expected_count:raise RuntimeError('Incomplete integrity manifest')
        for name,h in files.items():
            p=folder/name
            if not p.is_file() or sha(p)!=h:raise RuntimeError('Integrity SHA failure: '+str(p))
    for name,expected in r78.get('source_sha256',{}).items():
        if name not in paths or sha(paths[name])!=expected:
            raise RuntimeError('Step78 provenance SHA changed: '+name)
    for prefix in ['text','image']:
        rep=jread(paths['step74_report' if prefix=='text' else 'step75_report'])
        if rep.get('status')!='TRAINING_COMPLETE' or rep.get('reserved_test_accessed') is not False or rep.get('labels')!=LABELS:
            raise RuntimeError(prefix+' original baseline mismatch')
        if rep.get('provenance',{}).get('validation_csv_sha256')!=sha(paths['manifest']):
            raise RuntimeError(prefix+' baseline manifest SHA mismatch')
    if r77.get('probability_files_sha256',{}).get('text')!=sha(paths['text_prob']) or r77.get('probability_files_sha256',{}).get('image')!=sha(paths['image_prob']):
        raise RuntimeError('Step77 probability source hashes changed')
    rows=cread(paths['manifest'])
    if len(rows)!=N or len(set(map(key,rows)))!=N:
        raise RuntimeError('Validation manifest count/unique keys mismatch')
    if any(r.get('event')!=VAL or r.get('task')!='humanitarian' or r.get('split')!='validation' or r.get('label') not in LABELS or not r.get('group_id') for r in rows):
        raise RuntimeError('Invalid validation manifest')
    return paths,rows,r77,r78

def align_csv(path,manifest,with_probs=False):
    raw=cread(path)
    if len(raw)!=N:raise RuntimeError('Wrong row count: '+str(path))
    idx={}
    for r in raw:
        k=key(r)
        if k in idx:raise RuntimeError('Duplicate identity: '+str(path))
        idx[k]=r
    out=[]
    for m in manifest:
        r=idx.get(key(m))
        if r is None or r.get('true_label')!=m['label']:
            raise RuntimeError('Identity/label mismatch in '+str(path))
        if with_probs:
            if r.get('group_id')!=m['group_id']:raise RuntimeError('Group ID mismatch')
            p=[float(r[c]) for c in PCOLS]
            if not all(math.isfinite(v) and 0<=v<=1.00001 for v in p) or abs(sum(p)-1)>2e-5:
                raise RuntimeError('Invalid probability vector: '+str(path))
            out.append(p)
        else:out.append(r)
    return out

def readiness_summary(y,probs):
    import numpy as np
    p=np.asarray(probs,dtype=np.float64)
    yr=np.asarray(y,dtype=np.int64)
    conf=p.max(1); pred=p.argmax(1)
    bins=[]
    for i in range(10):
        low=i/10;high=(i+1)/10
        mask=(conf>=low)&((conf<high) if i<9 else (conf<=high))
        n=int(mask.sum())
        bins.append({'bin':i+1,'low':low,'high':high,'n':n,
                     'mean_confidence':float(conf[mask].mean()) if n else None,
                     'accuracy':float((pred[mask]==yr[mask]).mean()) if n else None})
    classes=[]
    for i,label in enumerate(LABELS):
        pos=yr==i
        classes.append({'label':label,'validation_support':int(pos.sum()),
                        'predicted_count':int((pred==i).sum()),
                        'correct_count':int(((pred==i)&pos).sum()),
                        'rare_support_under_50':bool(pos.sum()<50)})
    return bins,classes

def audit(root):
    import numpy as np
    paths,rows,r77,r78=inputs(root)
    out=root/'results'/'step79_crisismmd_provenance_calibration'
    if (out/'step79_report.json').exists() or (out/'step79_integrity.json').exists():
        raise RuntimeError('Step79 output already exists. Run --verify; existing reports are never overwritten.')
    textp=np.asarray(align_csv(paths['text_prob'],rows,True))
    imagep=np.asarray(align_csv(paths['image_prob'],rows,True))
    fusionp=np.asarray(align_csv(paths['fusion_prob'],rows,True))
    original={'text':align_csv(paths['text_original'],rows),'image':align_csv(paths['image_original'],rows)}
    y=np.asarray([LABELS.index(r['label']) for r in rows])
    if not np.allclose(fusionp,0.75*textp+0.25*imagep,atol=3e-7):
        raise RuntimeError('Step77 selected fusion probabilities not equal to frozen 75/25 blend')
    models={'text':textp,'image':imagep,'fusion':fusionp}
    replay=[];counts={}
    for model in ['text','image']:
        probs=models[model]
        diffs=0
        for i,(m,orig) in enumerate(zip(rows,original[model])):
            pred=LABELS[int(np.argmax(probs[i]))]
            if pred!=orig['predicted_label']:
                diffs+=1
                sortedp=np.sort(probs[i]);margin=float(sortedp[-1]-sortedp[-2])
                replay.append({'model':model,'event':m['event'],'tweet_id':m['tweet_id'],
                  'image_id':m['image_id'],'group_id':m['group_id'],'true_label':m['label'],
                  'original_pred':orig['predicted_label'],'frozen_replay_pred':pred,
                  'replay_top_confidence':float(sortedp[-1]),
                  'replay_top_two_margin':margin,
                  'original_label_probability_in_replay':float(probs[i,LABELS.index(orig['predicted_label'])]),
                  'original_vs_replay_cause':'NOT_IDENTIFIABLE_WITHOUT_ORIGINAL_LOGITS_AND_CONTROLLED_INFERENCE_REPLAY'})
        counts[model]=diffs
        if diffs!=r78.get('original_vs_checkpoint_replay_disagreements',{}).get(model):
            raise RuntimeError('Replay difference count inconsistent with Step78 for '+model)
    expected=cread(paths['replay_disagreements'])
    expected_set={(r['model'],r['event'],r['tweet_id'],r['image_id']) for r in expected}
    observed_set={(r['model'],r['event'],r['tweet_id'],r['image_id']) for r in replay}
    if len(expected)!=len(replay) or expected_set!=observed_set:
        raise RuntimeError('Step78 replay discrepancy identities do not match')
    calrows=[];classrows=[]
    for name,prob in models.items():
        bins,classes=readiness_summary(y,prob)
        calrows.extend({'model':name,**v} for v in bins)
        classrows.extend({'model':name,**v} for v in classes)
    step78conf=r78.get('confidence_diagnostics',{})
    for name,prob in models.items():
        acc=float(np.mean(np.argmax(prob,axis=1)==y))
        ece=sum(v['n']/N*abs(v['accuracy']-v['mean_confidence']) for v in calrows if v['model']==name and v['n'])
        if abs(acc-step78conf[name]['mean_accuracy'])>1e-10 or abs(ece-step78conf[name]['ece_10_bins'])>1e-10:
            raise RuntimeError('Step78 ECE/accuracy cannot be reproduced from probabilities: '+name)
    report={'stage':79,'status':'READ_ONLY_PROVENANCE_AND_CALIBRATION_READINESS_COMPLETE',
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'validation_event':VAL,'validation_n':N,'test_event_reserved':TEST,
      'test_accessed':False,'model_training_performed':False,'model_inference_performed':False,
      'fusion_weight_tuned':False,'calibration_fitted':False,'frozen_fusion_text_weight':0.75,
      'baseline_replay_disagreements':counts,'replay_disagreement_rows':len(replay),
      'source_sha256':{name:sha(p) for name,p in paths.items()},
      'checkpoint_sha256':{'image_checkpoint':sha(paths['image_checkpoint']),
                           'text_checkpoint_config':sha(paths['text_checkpoint_config'])},
      'descriptive_validation_metrics':{
         name:{'accuracy':step78conf[name]['mean_accuracy'],
               'ece_10_bins':step78conf[name]['ece_10_bins'],
               'mean_top_confidence':step78conf[name]['mean_top_confidence'],
               'nll':r78['model_metrics'][name]['nll'],
               'brier_multiclass':r78['model_metrics'][name]['brier_multiclass']}
         for name in models},
      'readiness':{
        'frozen_probabilities_integrity_verified':True,
        'original_vs_replay_discrepancies_reproduced':True,
        'calibration_data_independent_of_alpha_selection':False,
        'calibration_ready_for_confirmatory_claim':False,
        'independent_calibration_event_available_in_current_validation':False,
        'holdout_test_remains_prospectively_reserved':True,
        'next_protocol':'Build calibration predictions from development-only training events via group-disjoint out-of-fold or a separately reserved calibration event, then freeze all choices before evaluating a new independent event. Existing validation is already used for fusion selection.'},
      'limitations':[
        'Original logits and full execution traces of initial Step74/75 evaluation are not present in these saved probability files; 6/2 replay discrepancies cannot be causally explained by this audit.',
        'The replay top-two probability margin is a diagnostic, not evidence that mixed precision or preprocessing caused the discrepancy.',
        'The Step77 fusion coefficient was selected on the SAME Hurricane Irma validation event: ECE, bootstrap and class results are descriptive/post-selection.',
        'No temperature scaling or other calibration fitting performed. Measuring ECE does not make probabilities calibrated.',
        'Calibration on Hurricane Irma would reuse the fusion-selection dataset; report it only as exploratory if ever performed.',
        'A separate calibration/development partition and a new genuinely independent event evaluation would be preferable for confirmatory claims.',
        'Sri Lanka test event remains unaccessed; visible publisher annotations make this a prospectively reserved, not blind, test.',
        'Single validation event, single model seeds, rare classes and untested semantic/perceptual near duplicates limit inference.',
        'English-dominant data do not establish cross-lingual performance.'
      ]}
    cwrite(out/'step79_replay_differences.csv',replay,
           ['model','event','tweet_id','image_id','group_id','true_label','original_pred','frozen_replay_pred',
            'replay_top_confidence','replay_top_two_margin','original_label_probability_in_replay','original_vs_replay_cause'])
    cwrite(out/'step79_confidence_bins.csv',calrows,
           ['model','bin','low','high','n','mean_confidence','accuracy'])
    cwrite(out/'step79_per_class_readiness.csv',classrows,
           ['model','label','validation_support','predicted_count','correct_count','rare_support_under_50'])
    jwrite(out/'step79_report.json',report)
    md=['# Step 79 — Frozen provenance and calibration readiness','',
      'Status: read-only completed; no inference, training, calibration fitting, or Sri Lanka test access.','',
      '## Replay findings',
      f"- Text original-vs-frozen replay label differences: {counts['text']} / {N}",
      f"- Image original-vs-frozen replay label differences: {counts['image']} / {N}",
      '- Margins and exact identities are recorded; **the cause is not established** from saved labels and replay probabilities.','',
      '## Calibration interpretation',
      '- Reported ECE/NLL/Brier are descriptive uncalibrated Hurricane Irma validation diagnostics.',
      '- The same validation event selected alpha=0.75. A calibration fit here would reuse selection data.',
      '- Prefer independent development-only calibration evidence (e.g. group-disjoint out-of-fold predictions),',
      '  with a genuinely independent event evaluation reserved for confirmatory claims.','',
      '## Scientific guardrails','- No positive claim of calibrated probability or predictive uncertainty is supported.',
      '- No Sri Lanka test access or optimization occurred.','- Reproducibility checks do not establish absence of near-duplicates.','']
    (out/'STEP79_REVIEW.md').write_text('\n'.join(md),encoding='utf-8')
    tracked=['step79_report.json','step79_replay_differences.csv','step79_confidence_bins.csv',
             'step79_per_class_readiness.csv','STEP79_REVIEW.md']
    jwrite(out/'step79_integrity.json',{'stage':79,'files_sha256':{name:sha(out/name) for name in tracked}})
    print('PASS: Step79 read-only audit complete:',out/'step79_report.json')
    print('Original vs replay disagreements:',counts,'; calibration fitted: NO; test accessed: NO')

def verify(root):
    paths,rows,_,_=inputs(root)
    out=root/'results'/'step79_crisismmd_provenance_calibration'
    report=jread(out/'step79_report.json');integrity=jread(out/'step79_integrity.json')
    if report.get('status')!='READ_ONLY_PROVENANCE_AND_CALIBRATION_READINESS_COMPLETE':raise RuntimeError('Step79 incomplete')
    for k in ['test_accessed','model_training_performed','model_inference_performed','fusion_weight_tuned','calibration_fitted']:
        if report.get(k) is not False:raise RuntimeError('Provenance flag invalid: '+k)
    if report.get('source_sha256')!={name:sha(p) for name,p in paths.items()}:
        raise RuntimeError('Source hash changed since Step79')
    tracked=integrity.get('files_sha256',{})
    if len(tracked)!=5:raise RuntimeError('Incomplete Step79 integrity manifest')
    for name,h in tracked.items():
        if not (out/name).is_file() or sha(out/name)!=h:raise RuntimeError('Step79 file SHA mismatch: '+name)
    if report.get('baseline_replay_disagreements')!={'text':6,'image':2}:raise RuntimeError('Unexpected replay count')
    print('PASS: Step79 output and frozen source hashes verified; no reserved test access')

def selftest():
    assert key({'event':'e','tweet_id':101,'image_id':'x'})==('e','101','x')
    assert abs(sum([0.1]*8+[0.2])-1)<1e-8
    h=hashlib.sha256(b'abc').hexdigest()
    assert h=='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    import numpy as np
    bins,classes=readiness_summary(np.array([0,1]),[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]])
    assert len(bins)==10 and len(classes)==8 and bins[-1]['n']==2
    print('PASS: Step79 checksum, identity and calibration-bin self-tests')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    g=p.add_mutually_exclusive_group(required=True)
    for k in ['preflight','audit','verify','self-test']:g.add_argument('--'+k,action='store_true')
    args=p.parse_args()
    if args.self_test:selftest();return
    if args.preflight:
        paths,rows,r77,r78=inputs(args.root)
        print('PASS: Step73/74/75/77/78 locked source hashes and',len(rows),'validation records')
        print('Read-only: no Sri Lanka access, training, inference or calibration fit')
    elif args.audit:audit(args.root)
    else:verify(args.root)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('STEP79 FAILED:',type(e).__name__,str(e),file=sys.stderr)
        sys.exit(1)
