#!/usr/bin/env python3
"""Step 56: validation-only status-aware conflict resolution policies.

Requires local E:\\Flood_AI\\step42_pretrained_512_gpu_test.py containing
SiameseSwin512 and SpaceNetTiles, and prior locked Step47/Step51/Step53 reports.

No training; no Germany data. Compare independent four-channel sigmoid masks
against within-structure winner-takes-higher-probability masks. Policy thresholds
are copied from Step53's *validation-selected* parameters, NOT test results.

Commands:
 python step56_status_aware.py --preflight
 python step56_status_aware.py --max-val-tiles 24
 python step56_status_aware.py --max-val-tiles 0 --amp fp16

Expected outputs: step56_report.json, step56_policy_metrics.csv,
step56_per_source_counts.csv in E:\\Flood_AI\\results\\spacenet8_step56_status_aware.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(r'E:\Flood_AI\results')
CLASSES=('benchmark_nonflood_building','benchmark_flood_building',
         'benchmark_nonflood_road','benchmark_flood_road')


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def load(path):
    with open(path,encoding='utf-8') as f: return json.load(f)


def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f: json.dump(obj,f,indent=2,allow_nan=False)
    os.replace(tmp,path)


def verify(a):
    lock=load(a.protocol_dir/'step47_protocol_report.json')
    step51=load(a.improved_dir/'step51_report.json')
    step53=load(a.step53_dir/'step53_report.json')
    manifest=a.protocol_dir/'step47_validation_tiles.csv'
    ckpt=a.improved_dir/'best_step51_checkpoint.pt'
    if lock.get('status')!='PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED':
        raise ValueError('Step47 provisional lock missing or different')
    if lock.get('scientific_publication_split_approved') is not False:
        raise ValueError('Step47 lock expected NOT publication-approved')
    manifest_hash=digest(manifest)
    if manifest_hash!=lock.get('output_sha256',{}).get(manifest.name):
        raise ValueError('Step47 validation manifest hash mismatch')
    if step51.get('status')!='PASS_EXPLORATORY_ONLY' or step51.get('external_test_loaded') is not False:
        raise ValueError('Step51 full exploratory run not verified')
    if step51.get('validation_subset_limited') is not False or step51.get('training_subset_limited') is not False:
        raise ValueError('Step51 report is from a limited run')
    if step51.get('train_tiles_used')!=2676 or step51.get('validation_tiles_used')!=1005:
        raise ValueError('Step51 full-run tile counts missing')
    if step51.get('lock_hashes',{}).get('validation')!=manifest_hash:
        raise ValueError('Step51 validation manifest differs')
    if step53.get('status')!='COMPLETE_FULL_VALIDATION_STEP51' or step53.get('external_test_accessed') is not False:
        raise ValueError('Step53 full validation is missing')
    if step53.get('scan',{}).get('used')!=1005 or step53.get('crosscheck_flag')!='OK':
        raise ValueError('Step53 full validation/checkpoint crosscheck failed')
    if step53.get('inputs',{}).get('validation_manifest_sha256')!=manifest_hash:
        raise ValueError('Step53 validation manifest hash differs')
    if not ckpt.is_file(): raise FileNotFoundError(ckpt)
    checkpoint_hash=digest(ckpt)
    if checkpoint_hash!=step53.get('inputs',{}).get('best_checkpoint_sha256'):
        raise ValueError('Step51 checkpoint changed after Step53')
    best=min(step51['history'],key=lambda e:e['validation_combined_loss'])
    epoch=int(best['epoch'])
    if epoch!=int(step53.get('inputs',{}).get('step51_best_epoch',-1)):
        raise ValueError('Step51 epoch differs from Step53')
    per_class=step53['per_class_best_on_validation']
    vals=[float(per_class[k]['threshold']) for k in CLASSES]
    shared=float(step53['best_shared_threshold_on_validation']['threshold'])
    with open(manifest,newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if len(rows)!=1005 or len({r['tile_path'] for r in rows})!=1005:
        raise ValueError('Expected 1005 distinct validation tiles')
    if any(r.get('region')!='Louisiana_East' or r.get('protocol_role')!='validation' for r in rows):
        raise ValueError('Manifest is not Louisiana-only validation')
    if len({r['source_label'] for r in rows})!=113:
        raise ValueError('Unexpected number of source images')
    ref50=next((r for r in step53['results'] if abs(float(r['threshold'])-0.5)<1e-8),None)
    if ref50 is None: raise ValueError('Step53 0.50 reference missing')
    return {'manifest':manifest,'rows':rows,'checkpoint':ckpt,'epoch':epoch,
            'manifest_sha256':manifest_hash,'checkpoint_sha256':checkpoint_hash,
            'per_class_thresholds':vals,'shared_threshold':shared,
            'step53_fixed_reference':ref50}


def policy_defs(cfg):
    """Predefined finite candidate family. All scores are validation exploratory."""
    cases = {
        'fixed_050_independent': ([.5]*4, 'independent', 'reference'),
        'fixed_050_raw_winner': ([.5]*4, 'raw_winner', 'step55_reference'),
        'fixed_050_flood_priority': ([.5]*4, 'flood_priority', 'candidate'),
        'fixed_050_relative_margin': ([.5]*4, 'relative_margin', 'candidate'),
        'fixed_050_logit_margin': ([.5]*4, 'logit_margin', 'candidate'),
        'shared_045_flood_priority': ([cfg['shared_threshold']]*4, 'flood_priority', 'candidate_validation_threshold'),
        'shared_045_relative_margin': ([cfg['shared_threshold']]*4, 'relative_margin', 'candidate_validation_threshold'),
        'perclass_raw_winner': (cfg['per_class_thresholds'], 'raw_winner', 'step55_reference'),
        'perclass_flood_priority': (cfg['per_class_thresholds'], 'flood_priority', 'candidate_validation_threshold'),
        'perclass_relative_margin': (cfg['per_class_thresholds'], 'relative_margin', 'candidate_validation_threshold'),
        'perclass_logit_margin': (cfg['per_class_thresholds'], 'logit_margin', 'candidate_validation_threshold'),
    }
    # Flood-status eligibility threshold candidates are explored as a separate,
    # small, explicitly validation-tuned family. Nonflood thresholds remain .50.
    for flood_t in (0.20,0.35,0.65,0.80):
        key='flood_priority_nf050_f'+str(flood_t).replace('.','p')
        cases[key]=([.5,flood_t,.5,flood_t], 'flood_priority', 'validation_tuned_candidate')
    return {k:{'thresholds':list(t),'rule':rule,'selection':sel,
               'exclusive':rule!='independent'} for k,(t,rule,sel) in cases.items()}


def predict_policy(prob, thresholds, rule):
    """Deterministic within-building/road exclusivity. No cross-category exclusivity.

    In each pair, each channel is eligible iff p >= its threshold.
    - flood_priority: flooded wins whenever eligible; otherwise nonflood.
    - relative_margin: compare (p-threshold)/(1-threshold), the fraction of
      probability range beyond threshold. THIS IS NOT a calibrated probability.
    - logit_margin: compare logit(p)-logit(threshold) when both eligible.
    - raw_winner: Step55 reference, compare raw probabilities.
    - independent: Step53 reference, intentionally permits overlap.
    Exact ties go to nonflood except flood_priority.
    """
    import numpy as np
    if prob.shape[0]!=4: raise ValueError('Expected [4,H,W] probabilities')
    t=np.asarray(thresholds,dtype=np.float64)
    if t.shape!=(4,) or np.any(t<=0) or np.any(t>=1):
        raise ValueError('All four thresholds must lie strictly within (0,1)')
    if not np.all(np.isfinite(prob)): raise ValueError('Non-finite model probabilities')
    eligible=prob>=t[:,None,None]
    if rule=='independent': return eligible
    output=eligible.copy()
    for n,f in ((0,1),(2,3)):
        both=eligible[n]&eligible[f]
        if rule=='flood_priority':
            flood_wins=np.ones_like(both,dtype=bool)
        elif rule=='raw_winner':
            flood_wins=prob[f]>prob[n]
        elif rule=='relative_margin':
            ns=(prob[n].astype(np.float64)-t[n])/(1.0-t[n])
            fs=(prob[f].astype(np.float64)-t[f])/(1.0-t[f])
            flood_wins=fs>ns
        elif rule=='logit_margin':
            epsilon=1e-7
            pn=np.clip(prob[n].astype(np.float64),epsilon,1-epsilon)
            pf=np.clip(prob[f].astype(np.float64),epsilon,1-epsilon)
            tn=np.log(t[n]/(1-t[n])); tf=np.log(t[f]/(1-t[f]))
            flood_wins=(np.log(pf/(1-pf))-tf)>(np.log(pn/(1-pn))-tn)
        else:
            raise ValueError('Unknown rule: '+str(rule))
        output[n,both & flood_wins]=False
        output[f,both & ~flood_wins]=False
    return output


def metrics(tp,fp,fn,tn):
    union=tp+fp+fn
    return {'tp':int(tp),'fp':int(fp),'fn':int(fn),'tn':int(tn),
            'iou':float(tp/union) if union else None,
            'dice':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,
            'precision':float(tp/(tp+fp)) if tp+fp else None,
            'recall':float(tp/(tp+fn)) if tp+fn else None}


def scan(a,cfg,policies):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    try:
        from step42_pretrained_512_gpu_test import SpaceNetTiles,SiameseSwin512
    except ImportError as exc:
        raise RuntimeError('Place step42_pretrained_512_gpu_test.py in E:\\Flood_AI') from exc
    if not torch.cuda.is_available():
        raise RuntimeError('GPU CUDA unavailable; use --preflight without CUDA')
    dataset=SpaceNetTiles(str(cfg['manifest']),a.max_val_tiles)
    selected=cfg['rows'][:len(dataset)]
    if len(selected)!=len(dataset.rows): raise ValueError('Dataset size mismatch')
    loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
    model=SiameseSwin512(pretrained=False).cuda().eval()
    # Checkpoints are trusted artifacts from this user's local training process.
    ck=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=False)
    if int(ck.get('epoch',-1))!=cfg['epoch'] or 'model' not in ck:
        raise ValueError('Checkpoint epoch/state mismatch')
    model.load_state_dict(ck['model'],strict=True)
    per_source=defaultdict(lambda:{p:{'counts':np.zeros((4,4),dtype=np.int64),
                                     'building_overlap':0,'road_overlap':0,'valid_pixels':0}
                                   for p in policies})
    for idx,(pre,post,target,valid) in enumerate(loader):
        row=selected[idx]
        if row['region']!='Louisiana_East' or row['protocol_role']!='validation':
            raise RuntimeError('Nonvalidation row encountered; aborting')
        with torch.inference_mode():
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=(a.amp=='fp16')):
                prob=model(pre.cuda(non_blocking=True),post.cuda(non_blocking=True)).float().sigmoid()
        if prob.shape!=target.shape or not bool(torch.isfinite(prob).all()):
            raise RuntimeError('Invalid prediction shape/numerics at tile %d'%idx)
        prob=prob.cpu().numpy()[0]
        truth=(target.numpy()[0]>.5)
        v=(valid.numpy()[0,0]>.5)
        key=(row['region'],row['source_label'])
        for pname,spec in policies.items():
            pr=predict_policy(prob,spec['thresholds'],spec['rule'])
            cell=per_source[key][pname]
            for c in range(4):
                cell['counts'][c,0]+=int(np.count_nonzero(pr[c]&truth[c]&v))
                cell['counts'][c,1]+=int(np.count_nonzero(pr[c]&~truth[c]&v))
                cell['counts'][c,2]+=int(np.count_nonzero(~pr[c]&truth[c]&v))
                cell['counts'][c,3]+=int(np.count_nonzero(~pr[c]&~truth[c]&v))
            cell['building_overlap']+=int(np.count_nonzero(pr[0]&pr[1]&v))
            cell['road_overlap']+=int(np.count_nonzero(pr[2]&pr[3]&v))
            cell['valid_pixels']+=int(v.sum())
        if (idx+1)%100==0 or idx+1==len(loader):
            print('Validated',idx+1,'/',len(loader),flush=True)
    del model
    return per_source,len(loader)


def summarize(per_source,policies):
    import numpy as np
    output={}
    for pname,spec in policies.items():
        totals=sum((r[pname]['counts'] for r in per_source.values()),np.zeros((4,4),dtype=np.int64))
        cl={k:metrics(*totals[c]) for c,k in enumerate(CLASSES)}
        ious=[cl[k]['iou'] for k in CLASSES]
        building=sum(r[pname]['building_overlap'] for r in per_source.values())
        road=sum(r[pname]['road_overlap'] for r in per_source.values())
        valid=sum(r[pname]['valid_pixels'] for r in per_source.values())
        output[pname]={'thresholds':spec['thresholds'],'selection':spec['selection'],
                       'exclusive':spec['exclusive'],'rule':spec['rule'],'class_metrics':cl,
                       'macro_iou':float(np.mean(ious)) if all(x is not None for x in ious) else None,
                       'building_overlap_pixels':int(building),'road_overlap_pixels':int(road),
                       'valid_pixels':int(valid)}
    return output


def write_tables(a,per_source,summary):
    a.output_dir.mkdir(parents=True,exist_ok=True)
    with open(a.output_dir/'step56_policy_metrics.csv','w',newline='',encoding='utf-8') as f:
        columns=['policy','selection','exclusive','rule','class','threshold','tp','fp','fn','tn','iou','dice','precision','recall','macro_iou','building_overlap_pixels','road_overlap_pixels']
        wr=csv.DictWriter(f,columns);wr.writeheader()
        for pname,s in summary.items():
            for c,k in enumerate(CLASSES):
                wr.writerow({'policy':pname,'selection':s['selection'],'exclusive':s['exclusive'],
                             'rule':s['rule'],'class':k,'threshold':s['thresholds'][c],**s['class_metrics'][k],
                             'macro_iou':s['macro_iou'],'building_overlap_pixels':s['building_overlap_pixels'],
                             'road_overlap_pixels':s['road_overlap_pixels']})
    with open(a.output_dir/'step56_per_source_counts.csv','w',newline='',encoding='utf-8') as f:
        columns=['region','source_label','policy','class','tp','fp','fn','tn',
                 'building_overlap_pixels','road_overlap_pixels','valid_pixels']
        wr=csv.DictWriter(f,columns);wr.writeheader()
        for (region,source),x in sorted(per_source.items()):
            for pname,cell in x.items():
                for c,k in enumerate(CLASSES):
                    wr.writerow({'region':region,'source_label':source,'policy':pname,'class':k,
                                 **dict(zip(('tp','fp','fn','tn'),map(int,cell['counts'][c]))),
                                 'building_overlap_pixels':cell['building_overlap'],
                                 'road_overlap_pixels':cell['road_overlap'],
                                 'valid_pixels':cell['valid_pixels']})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--protocol-dir',type=Path,default=ROOT/'spacenet8_step47_protocol_lock')
    p.add_argument('--improved-dir',type=Path,default=ROOT/'spacenet8_step51_balanced_dice')
    p.add_argument('--step53-dir',type=Path,default=ROOT/'spacenet8_step53_full_validation')
    p.add_argument('--output-dir',type=Path,default=ROOT/'spacenet8_step56_status_aware')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--max-val-tiles',type=int,default=0,help='0=all 1005 validation tiles')
    p.add_argument('--amp',choices=['fp16','off'],default='fp16')
    a=p.parse_args(argv)
    if a.max_val_tiles<0: p.error('max-val-tiles must be >=0')
    cfg=verify(a)
    policies=policy_defs(cfg)
    print('PREFLIGHT PASS: Louisiana 1005-tile lock, epoch',cfg['epoch'],
          'SHA-256 checkpoint and Step53 references verified')
    print('Policies:',[(k,v['rule'],v['thresholds']) for k,v in policies.items()])
    if a.preflight:
        print('Preflight read only metadata and hashes; NO GPU inference, NO Germany')
        return 0
    raw,n=scan(a,cfg,policies)
    summary=summarize(raw,policies)
    if not a.max_val_tiles:
        ref=cfg['step53_fixed_reference']
        for k in CLASSES:
            expected=float(ref['classes'][k]['iou'])
            actual=summary['fixed_050_independent']['class_metrics'][k]['iou']
            if actual is None or abs(actual-expected)>1e-5:
                raise RuntimeError('Step53 crosscheck failed for '+k+': '+str(actual)+' vs '+str(expected))
    if any(summary[n]['building_overlap_pixels'] or summary[n]['road_overlap_pixels']
           for n in summary if summary[n]['exclusive']):
        raise RuntimeError('Exclusive policy still produces contradictory labels')
    reference=summary['fixed_050_independent']['macro_iou']
    # Selection uses this same validation set. A policy must not be claimed as
    # independently verified, frozen or approved for external test.
    candidates={k:v for k,v in summary.items() if v['exclusive']}
    ranked=sorted(candidates, key=lambda name:(-candidates[name]['macro_iou'],name))
    best_name=ranked[0]
    report={'stage':56,'utc':datetime.now(timezone.utc).isoformat(),
            'status':'COMPLETE_FULL_VALIDATION_STATUS_AUDIT' if n==1005 else 'SUBSET_ENGINEERING_DIAGNOSTIC_ONLY',
            'training_performed':False,'external_test_accessed':False,
            'source_checkpoint_epoch':cfg['epoch'],
            'validation_manifest_sha256':cfg['manifest_sha256'],
            'checkpoint_sha256':cfg['checkpoint_sha256'],
            'validation_tiles_processed':n,'source_images_analyzed':len(raw),
            'policy_family':'Four sigmoid channels, independent baselines and mutually exclusive building/road rules; eligibility p >= threshold.',
            'policies':summary,
            'fixed_050_independent_macro_iou':reference,
            'best_exclusive_policy_on_same_validation':best_name,
            'best_exclusive_macro_iou':candidates[best_name]['macro_iou'],
            'best_exclusive_delta_vs_independent_pp':100*(candidates[best_name]['macro_iou']-reference),
            'selection_status':'EXPLORATORY_VALIDATION_SELECTION_ONLY_NOT_FROZEN',
            'step53_fixed_050_reproduced':n==1005,
            'warnings':[
                'Policy family compared and best policy selected on same Louisiana validation set: optimistic selection bias.',
                'No independent test or acquisition-independent evaluation performed.',
                'Benchmark-style nonflood masks are not verified-negative ground truth.',
                'Threshold-relative sigmoid scores are decision heuristics, not calibrated flood probabilities.',
                'No conflict within status pairs does NOT guarantee building-versus-road exclusivity.',
                'Germany dataset is not accessed; do not initiate external testing based solely on this report.'
            ]}
    write_tables(a,raw,summary)
    atomic(a.output_dir/'step56_report.json',report)
    print('Status:',report['status'])
    for name,metrics_ in summary.items():
        print(f"{name:30s} macro IoU={metrics_['macro_iou']:.6f} overlaps B={metrics_['building_overlap_pixels']} R={metrics_['road_overlap_pixels']}")
    print('Best exclusive policy on validation:',best_name,'macro IoU=',report['best_exclusive_macro_iou'])
    print('Report:',a.output_dir/'step56_report.json')
    return 0


if __name__=='__main__':
    try: sys.exit(main())
    except Exception as exc:
        print('Step56 FAILED:',type(exc).__name__,str(exc),file=sys.stderr)
        raise
