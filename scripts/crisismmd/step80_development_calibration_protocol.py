#!/usr/bin/env python3
"""Step 80: development-only calibration feasibility and immutable OOF design.

Reads locked Step73 TRAIN manifests and Step73/79 reports. Does not read validation
or test CSVs, images, model logits, checkpoints, or change any existing file.
No calibration fitting or training is performed.

Commands: --self-test, --preflight, --create, --verify.
"""
import argparse, csv, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

TASKS=('humanitarian','informative','damage')
EVENTS=('california_wildfires','hurricane_harvey','hurricane_maria','iraq_iran_earthquake','mexico_earthquake')
VAL='hurricane_irma'; TEST='srilanka_floods'
EXPECTED={'humanitarian':12556,'informative':12556,'damage':2636}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def atomic_json(path, obj):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def atomic_csv(path, rows, fields):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def paths(root):
    base=root/'results'/'step73_crisismmd_event_lock'
    prev=root/'results'/'step79_crisismmd_provenance_calibration'
    d={'lock_report':base/'step73_report.json', 'lock_integrity':base/'step73_integrity.json',
       'step79_report':prev/'step79_report.json'}
    for task in TASKS: d[task+'_train']=base/(task+'_train.csv')
    return d

def read_rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    required={'split','task','event','tweet_id','image_id','group_id','image_path','label','tweet_text'}
    if not rows or not required.issubset(rows[0]): raise RuntimeError('Invalid training manifest columns or empty file: '+str(p))
    return rows

def inspect(root):
    p=paths(root)
    for key,x in p.items():
        if not x.is_file(): raise RuntimeError(f'Missing {key}: {x}')
    lock=load(p['lock_report']); integrity=load(p['lock_integrity']); last=load(p['step79_report'])
    if (lock.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED' or
        lock.get('test_event')!=TEST or lock.get('validation_event')!=VAL or
        set(lock.get('train_events',[]))!=set(EVENTS)):
        raise RuntimeError('Step73 lock differs from the established fixed event protocol')
    if (last.get('status')!='READ_ONLY_PROVENANCE_AND_CALIBRATION_READINESS_COMPLETE' or
        last.get('calibration_fitted') is not False or last.get('test_accessed') is not False or
        last.get('frozen_fusion_text_weight')!=0.75):
        raise RuntimeError('Step79 state does not match the frozen uncalibrated protocol')
    hashes=integrity.get('locked_files_sha256',{})
    for key in ['lock_report']+[task+'_train' for task in TASKS]:
        filename=p[key].name
        if hashes.get(filename)!=sha(p[key]): raise RuntimeError('SHA256 mismatch in Step73 locked file: '+filename)
    rows={task:read_rows(p[task+'_train']) for task in TASKS}
    groups=defaultdict(set); global_tweets=defaultdict(set); global_images=defaultdict(set)
    for task,rs in rows.items():
        if len(rs)!=EXPECTED[task]: raise RuntimeError(f'Unexpected {task} row count {len(rs)}')
        for r in rs:
            ev=r['event']
            if r['split']!='train' or r['task']!=task or ev not in EVENTS:
                raise RuntimeError('Unpermitted non-training record or unknown event in '+task)
            groups[r['group_id']].add(ev)
            global_tweets[(r['tweet_id'])].add(ev)
            global_images[(r['image_id'])].add(ev)
    if any(len(v)>1 for v in groups.values()): raise RuntimeError('Exact group spans multiple train events')
    if any(len(v)>1 for v in global_tweets.values()): raise RuntimeError('Tweet spans multiple train events')
    if any(len(v)>1 for v in global_images.values()): raise RuntimeError('Image spans multiple train events')
    return p,rows,lock,last

def make_report(root):
    paths_in,rows,lock,last=inspect(root)
    fold_rows=[]; label_rows=[]; fold_specs=[]; warnings=[]
    for ev in EVENTS:
        others=[v for v in EVENTS if v!=ev]
        for task in TASKS:
            train=[r for r in rows[task] if r['event']!=ev]
            held=[r for r in rows[task] if r['event']==ev]
            if not train or not held: raise RuntimeError(f'No data in {task} fold {ev}')
            tlabels=Counter(r['label'] for r in train); hlabels=Counter(r['label'] for r in held)
            tgroups={r['group_id'] for r in train};hgroups={r['group_id'] for r in held}
            if tgroups&hgroups: raise RuntimeError('OOF fold group overlap: '+ev+'/'+task)
            missing=[x for x in sorted(tlabels) if hlabels[x]==0]
            extra=[x for x in sorted(hlabels) if tlabels[x]==0]
            if extra: warnings.append('Held-out '+ev+' / '+task+' labels absent from fold training: '+str(extra))
            fold_rows.append({'fold_held_event':ev,'task':task,'model_train_n':len(train),'oof_prediction_n':len(held),
                'model_train_groups':len(tgroups),'oof_prediction_groups':len(hgroups),
                'train_classes':len(tlabels),'oof_classes':len(hlabels),
                'train_classes_absent_in_oof':';'.join(missing),
                'oof_classes_absent_in_train':';'.join(extra)})
            for label in sorted(set(tlabels)|set(hlabels)):
                label_rows.append({'fold_held_event':ev,'task':task,'label':label,
                   'train_support':tlabels[label],'oof_support':hlabels[label]})
        fold_specs.append({'held_out_event':ev,'training_events':others,'prediction_event':ev,
           'training_source':'only locked Step73 training manifests',
           'predictions_requiring_new_fold_models':['XLM-R text','Swin-T image'],
           'note':'Must retrain each model excluding held-out event. Existing Step74/75 full-train checkpoints are NOT valid OOF predictors.'})
    report={'stage':80,'status':'DEVELOPMENT_ONLY_OOF_CALIBRATION_PROTOCOL_CREATED',
       'created_utc':datetime.now(timezone.utc).isoformat(),
       'inputs_sha256':{k:sha(v) for k,v in paths_in.items()},
       'protocol':{'five_oof_event_folds':fold_specs,
         'candidate_estimands':['event-holdout classification metrics','calibration ECE/Brier/NLL'],
         'current_selected_fusion_text_weight':0.75,
         'fitting_plan':'Future: train 5 fold-specific models per modality; save fold-held-out probabilities only. Use those development-only OOF probabilities for a pre-specified low-capacity calibration fit, with group-aware checks. Do not use in-sample outputs of full-train checkpoints.',
         'evaluation_plan':'Keep original Step73 Hurricane Irma validation and Sri Lanka prospective test separate. Any assessment on Hurricane Irma remains tied to prior alpha selection; for confirmatory generalization collect a genuinely independently reserved event.',
         'deployment_caveat':'Calibrator fitted on OOF predictions from fold-specific models may not transfer perfectly to the original all-train checkpoints; independently verify it.',
         'do_not_read':['humanitarian_validation.csv','humanitarian_test.csv','informative_validation.csv','informative_test.csv','damage_validation.csv','damage_test.csv'],
         'do_not_modify':['Step73 event lock','Step74/75 checkpoints','Step77 fusion selection','Step78/79 reports']},
       'input_training_counts':{task:len(rs) for task,rs in rows.items()},
       'fold_count':len(EVENTS),'fitted_calibration':False,'model_training_performed':False,
       'model_inference_performed':False,'validation_records_read':False,'test_records_read':False,
       'recommended_next_step':'Step81 train fold-specific OOF model(s), starting with limited baseline feasibility, without any test access.',
       'warnings':sorted(set(warnings))+[
         'OOF partition structure only: not completed probability extraction or calibration.',
         'All five event folds are within the previously used development pool; event generalization remains limited.',
         'Some categories are very rare; fold-wise estimates may be unstable.',
         'Near-duplicate text/images not exhaustively ruled out.',
         'Do not claim cross-lingual results from English-dominant CrisisMMD.',
         'The Sri Lanka annotations were already visible historically; prospective reservation is not blind.',
         'The existing Hurricane Irma validation was used to choose alpha=0.75; its reuse is post-selection.']}
    return report,fold_rows,label_rows

def create(root,out):
    if out.exists() and any(out.iterdir()): raise RuntimeError('Refusing to overwrite Step80 output directory: '+str(out))
    report,folds,labels=make_report(root)
    out.mkdir(parents=True,exist_ok=False)
    atomic_csv(out/'step80_fold_feasibility.csv',folds,list(folds[0]))
    atomic_csv(out/'step80_label_support.csv',labels,list(labels[0]))
    atomic_json(out/'step80_report.json',report)
    readme=['# Step 80 — Development-only OOF calibration protocol','',
      'Status: protocol prepared. **No calibration or model training was performed.**','',
      'Five leave-one-training-event-out folds are proposed, using Step73 training manifests only.',
      'For each fold, both text and image model training must exclude that fold’s held-out event.',
      'Existing Step74/75 all-training-event checkpoints cannot produce out-of-fold calibration predictions.',
      'The fusion coefficient 0.75 stays frozen, but it was selected on Hurricane Irma validation.',
      'Neither Hurricane Irma validation nor Sri Lanka test CSV was read in this step.','',
      'Calibration metrics from fitted OOF calibrators will need independent assessment.',
      'A fitted calibrator on OOF model outputs need not transfer perfectly to full-train model outputs.','',
      'Next: Step81 implementation of the OOF prediction-producing experiment.','']
    (out/'STEP80_PROTOCOL.md').write_text('\n'.join(readme),encoding='utf-8')
    generated=['step80_fold_feasibility.csv','step80_label_support.csv','step80_report.json','STEP80_PROTOCOL.md']
    atomic_json(out/'step80_integrity.json',{'stage':80,'source_sha256':report['inputs_sha256'],
       'files_sha256':{name:sha(out/name) for name in generated}})
    print('STEP80 CREATED:',out)
    print('Five folds, fifteen task/fold rows. No training or calibration; no validation or test file read.')

def verify(root,out):
    p=out/'step80_integrity.json'
    if not p.is_file(): raise RuntimeError('Missing Step80 integrity file')
    ix=load(p)
    if ix.get('stage')!=80: raise RuntimeError('Stage mismatch')
    for k,h in ix.get('files_sha256',{}).items():
        f=out/k
        if not f.is_file() or sha(f)!=h: raise RuntimeError('Output integrity failure: '+k)
    inputs=paths(root)
    for k,h in ix.get('source_sha256',{}).items():
        if not inputs[k].is_file() or sha(inputs[k])!=h: raise RuntimeError('Source changed: '+k)
    report=load(out/'step80_report.json')
    if report['fitted_calibration'] or report['test_records_read'] or report['validation_records_read']:
        raise RuntimeError('Unsafe step80 report state')
    print('STEP80 VERIFIED: all source/output SHA256 values match. Test and validation not read by this tool.')

def self_test():
    x=[{'event':'a','group_id':'g1','label':'yes'},{'event':'b','group_id':'g2','label':'no'}]
    assert {r['group_id'] for r in x if r['event']=='a'}.isdisjoint({r['group_id'] for r in x if r['event']=='b'})
    assert Counter(r['label'] for r in x)=={'yes':1,'no':1}
    print('PASS: Step80 standard-library and fold-logic self-test')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--output',type=Path,default=None)
    group=ap.add_mutually_exclusive_group(required=True)
    for opt in ('self-test','preflight','create','verify'): group.add_argument('--'+opt,action='store_true')
    a=ap.parse_args(); root=a.root;out=a.output or root/'results'/'step80_crisismmd_calibration_protocol'
    try:
        if a.self_test:self_test()
        elif a.preflight:
            p,rs,lock,last=inspect(root)
            print('PREFLIGHT PASS: Step73 locked training and Step79 evidence verified')
            print('Training rows:',{k:len(v) for k,v in rs.items()}); print('Validation/test manifests not read')
        elif a.create:create(root,out)
        else:verify(root,out)
    except Exception as e:
        print('STEP80 FAILED:',type(e).__name__,str(e),file=sys.stderr);sys.exit(1)
if __name__=='__main__':main()
