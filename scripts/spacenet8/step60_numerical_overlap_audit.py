#!/usr/bin/env python3
"""Step 60: locked Louisiana numerical-equivalence & building-road overlap audit.

Run in E:\\Flood_AI (conda environment flood_ai):
    python step60_numerical_overlap_audit.py --preflight
    python step60_numerical_overlap_audit.py --max-val-tiles 16 --amp fp16
    python step60_numerical_overlap_audit.py --max-val-tiles 0 --amp fp16

No training, model selection, threshold tuning, or Germany access. Never approves an external test.
The full run checks Step56's locked policy IoUs and independently recomputes
per-pixel building/road co-prediction on Louisiana. The numeric loader test checks
one or more deterministic sampled tiles against their NPZ contents. The optional
fp32-v-fp16 comparison on one tile is diagnostic, not a numerical identity claim.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r'E:\Flood_AI')
RESULTS = ROOT / 'results'
LOCK_PATH = RESULTS/'spacenet8_step57_candidate_lock'/'step57_candidate_lock.json'
STEP58_PATH = RESULTS/'spacenet8_step58_independent_audit'/'step58_report.json'
STEP59_PATH = RESULTS/'spacenet8_step59_readiness'/'step59_report.json'
STEP38_PATH = ROOT/'step38_prepare_tiles.py'
OUT = RESULTS/'spacenet8_step60_numerical_overlap'
NAMES = ('benchmark_nonflood_building','benchmark_flood_building',
         'benchmark_nonflood_road','benchmark_flood_road')
EXPECTED_STEP38_HASH = '207491e15fb32b4f7cdde3ecb1dec3fb00bbcc698374b0d6ae66d8309a966463'


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def read(path):
    with open(path, encoding='utf-8-sig') as f:return json.load(f)


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    os.replace(tmp,path)


def ensure(condition,message):
    if not condition: raise RuntimeError(message)


def verify_inputs(args):
    lock=read(args.lock); s58=read(args.step58); s59=read(args.step59)
    ensure(lock.get('stage')==57 and s58.get('stage')==58 and s59.get('stage')==59,'Incorrect prior stage')
    ensure(lock.get('status')=='CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST','Invalid candidate lock')
    ensure(lock['authorization'].get('external_test_authorized') is False,'External access authorization changed')
    ensure(s58.get('germany_test_accessed') is False and s59.get('germany_data_accessed') is False,
           'Previous report says external data were accessed')
    ensure(s58.get('candidate_lock_sha256')==sha(args.lock),'Step58 references a different lock')
    ensure(s59.get('input_sha256',{}).get('step57_lock')==sha(args.lock),'Step59 lock hash changed')
    ensure(s59.get('input_sha256',{}).get('step58_report')==sha(args.step58),'Step59 Step58 hash changed')
    ensure(s59.get('artifact_integrity_status')=='PASS','Step59 has integrity failures')
    source=lock['provenance']['file_paths']
    checks={}
    for name,digest in lock['provenance']['sha256'].items():
        p=Path(source[name]); ensure(p.is_file(),f'Missing pinned input {name}: {p}')
        actual=sha(p); ensure(actual==digest,f'SHA-256 changed: {name}')
        checks[name]=actual
    ensure(args.step38.is_file(),'Step38 source missing')
    tilehash=sha(args.step38)
    ensure(tilehash==EXPECTED_STEP38_HASH,'Step38 source differs from Step58/59')
    manifest=Path(source['validation_manifest'])
    with open(manifest,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ensure(len(rows)==1005 and len({r['tile_path'] for r in rows})==1005,'Expected 1005 unique validation tiles')
    ensure(len({r['source_label'] for r in rows})==113,'Expected 113 source images')
    ensure(all(r.get('region')=='Louisiana_East' and r.get('protocol_role')=='validation' for r in rows),
           'Manifest includes non-Louisiana or non-validation data')
    thresholds=[float(lock['predictor']['thresholds'][k]) for k in NAMES]
    ensure(lock['predictor']['rule']=='flood_priority','Rule differs from frozen candidate')
    ensure(thresholds==[.9,.2,.8,.7],'Thresholds differ from frozen candidate')
    ensure(int(lock['model']['checkpoint_epoch'])==7,'Checkpoint epoch changed')
    ensure(s59['locked_predictor']['rule']=='flood_priority','Step59 rule disagreement')
    ensure(s59['validation_only']['tiles']==1005,'Step59 validation coverage disagreement')
    return {'lock':lock,'rows':rows,'checks':checks,'step38_sha256':tilehash,
            'thresholds':thresholds,'manifest':manifest,
            'checkpoint':Path(source['checkpoint'])}


def independent_policy(prob,thresholds):
    """Separate implementation of locked within-pair flood-priority policy."""
    import numpy as np
    ensure(prob.shape[0]==4,'Need four class probability channels')
    answer=np.zeros(prob.shape,dtype=np.bool_)
    for normal,flood in ((0,1),(2,3)):
        answer[flood]=prob[flood]>=thresholds[flood]
        answer[normal]=(prob[normal]>=thresholds[normal]) & ~answer[flood]
    return answer


def loader_equivalence(ds,selected_rows,checks_count):
    """Compare Step42 loader against raw NPZ, independently converted to tensors."""
    import numpy as np
    checked=[]
    # Sample deterministic distinct positions in the actual engineering subset.
    ids=sorted(set(np.linspace(0,len(ds)-1,min(checks_count,len(ds)),dtype=int).tolist()))
    for idx in ids:
        a,b,y,v=ds[idx]
        row=selected_rows[idx]
        with np.load(row['tile_path'],allow_pickle=False) as z:
            pre=z['image_pre']; post=z['image_post']; label=z['baseline_4ch']
            valid=z['valid']; ambiguous=z['ambiguous']
        p_ref=pre.astype(np.float32)/float(np.iinfo(pre.dtype).max)
        q_ref=post.astype(np.float32)/float(np.iinfo(post.dtype).max)
        y_ref=label.astype(np.float32)
        v_ref=((valid>0)&(ambiguous==0)).astype(np.float32)[None]
        diffa=float(np.max(np.abs(a.numpy()-p_ref)))
        diffb=float(np.max(np.abs(b.numpy()-q_ref)))
        label_equal=bool(np.array_equal(y.numpy(),y_ref))
        mask_equal=bool(np.array_equal(v.numpy(),v_ref))
        ensure(diffa==0 and diffb==0 and label_equal and mask_equal,
               'Loader vs raw NPZ mismatch at '+str(row['tile_path']))
        checked.append({'tile_index':idx,'source':row['source_label'],
                        'pre_max_abs_difference':diffa,'post_max_abs_difference':diffb,
                        'labels_exact':label_equal,'valid_mask_exact':mask_equal,
                        'valid_pixels':int(v_ref.sum())})
    return checked


def full_scan(args,conf):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from step42_pretrained_512_gpu_test import SpaceNetTiles,SiameseSwin512
    from step56_status_aware import predict_policy
    ensure(torch.cuda.is_available(),'CUDA GPU unavailable; run --preflight instead')
    ds=SpaceNetTiles(str(conf['manifest']),args.max_val_tiles)
    ensure(len(ds)==(1005 if args.max_val_tiles==0 else min(1005,args.max_val_tiles)),
           'Unexpected dataset length')
    rows=conf['rows'][:len(ds)]
    loader_checks=loader_equivalence(ds,rows,args.sample_tiles)
    loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
    model=SiameseSwin512(pretrained=False).cuda().eval()
    # Only load the user's locally trained, hash-verified checkpoint.
    checkpoint=torch.load(conf['checkpoint'],map_location='cpu',weights_only=False)
    ensure(int(checkpoint.get('epoch',-1))==7 and 'model' in checkpoint,'Invalid checkpoint structure')
    model.load_state_dict(checkpoint['model'],strict=True)
    within={'building':0,'road':0}
    summary={'valid_pixels':0,'building_road_overlap_pixels':0,
             'building_road_flood_any_overlap_pixels':0,
             'building_road_nonflood_any_overlap_pixels':0,
             'building_only_pixels':0,'road_only_pixels':0,'neither_pixels':0,
             'both_flooded_building_and_flooded_road_pixels':0}
    counts=np.zeros((4,4),dtype=np.int64)
    groups=defaultdict(lambda:{'valid_pixels':0,'building_road_overlap_pixels':0,
                               'both_flooded_building_and_flooded_road_pixels':0})
    numeric={'fp32_vs_fp16_logits_max_abs':None,'fp32_vs_fp16_logits_mean_abs':None,
             'fp32_vs_fp16_policy_disagreement_valid_pixels':None,
             'policy_diagnostic':'Compared on first validation tile only; nonzero AMP differences can be expected'}
    for i,(pre,post,target,valid) in enumerate(loader):
        row=rows[i]
        ensure(row['region']=='Louisiana_East' and row['protocol_role']=='validation',
               'Refusing non-Louisiana evaluation')
        with torch.inference_mode():
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=args.amp=='fp16'):
                logits=model(pre.cuda(non_blocking=True),post.cuda(non_blocking=True)).float()
        ensure(tuple(logits.shape)==tuple(target.shape) and bool(torch.isfinite(logits).all()),
               'Invalid model logits at tile '+str(i))
        prob=logits.sigmoid().cpu().numpy()[0]
        locked=predict_policy(prob,conf['thresholds'],'flood_priority')
        independent=independent_policy(prob,conf['thresholds'])
        ensure(np.array_equal(locked,independent),'Locked policy disagrees with independent evaluator')
        truth=target.numpy()[0]>.5
        vm=valid.numpy()[0,0]>.5
        for c in range(4):
            p=locked[c]; t=truth[c]
            counts[c,0]+=np.count_nonzero(p&t&vm)
            counts[c,1]+=np.count_nonzero(p&~t&vm)
            counts[c,2]+=np.count_nonzero(~p&t&vm)
            counts[c,3]+=np.count_nonzero(~p&~t&vm)
        w0=int(np.count_nonzero(locked[0]&locked[1]&vm))
        w1=int(np.count_nonzero(locked[2]&locked[3]&vm))
        ensure(w0==0 and w1==0,'Within-category predictions conflict')
        within['building']+=w0; within['road']+=w1
        building=locked[0]|locked[1]
        road=locked[2]|locked[3]
        common=building&road&vm
        both_flood=locked[1]&locked[3]&vm
        summary['valid_pixels']+=int(vm.sum())
        summary['building_road_overlap_pixels']+=int(common.sum())
        summary['both_flooded_building_and_flooded_road_pixels']+=int(both_flood.sum())
        summary['building_road_flood_any_overlap_pixels']+=int(np.count_nonzero(common&(locked[1]|locked[3])))
        summary['building_road_nonflood_any_overlap_pixels']+=int(np.count_nonzero(common&(locked[0]|locked[2])))
        summary['building_only_pixels']+=int(np.count_nonzero(building&~road&vm))
        summary['road_only_pixels']+=int(np.count_nonzero(road&~building&vm))
        summary['neither_pixels']+=int(np.count_nonzero(~building&~road&vm))
        g=groups[row['source_label']]
        g['valid_pixels']+=int(vm.sum())
        g['building_road_overlap_pixels']+=int(common.sum())
        g['both_flooded_building_and_flooded_road_pixels']+=int(both_flood.sum())
        if i==0 and args.amp=='fp16':
            with torch.inference_mode():
                with torch.autocast(device_type='cuda',enabled=False):
                    fp32=model(pre.cuda(non_blocking=True),post.cuda(non_blocking=True)).float()
            delta=np.abs(fp32.cpu().numpy()[0]-logits.cpu().numpy()[0])
            p32=independent_policy(fp32.sigmoid().cpu().numpy()[0],conf['thresholds'])
            numeric['fp32_vs_fp16_logits_max_abs']=float(delta.max())
            numeric['fp32_vs_fp16_logits_mean_abs']=float(delta.mean())
            numeric['fp32_vs_fp16_policy_disagreement_valid_pixels']=int(np.count_nonzero(np.any(p32!=locked,axis=0)&vm))
        if (i+1)%100==0 or i+1==len(ds):
            print('Step60 processed',i+1,'/',len(ds),flush=True)
    result_metrics={}
    ious=[]
    for c,name in enumerate(NAMES):
        tp,fp,fn,tn=(int(n) for n in counts[c]); union=tp+fp+fn
        iou=(tp/union) if union else None
        result_metrics[name]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'iou':iou}
        ious.append(iou)
    macro=sum(ious)/4 if all(v is not None for v in ious) else None
    if len(ds)==1005:
        expected=conf['lock']['validation_evidence']['class_metrics_candidate_validation_only']
        for name in NAMES:
            got=result_metrics[name]; target=expected[name]
            ensure(all(got[k]==int(target[k]) for k in ('tp','fp','fn','tn')),
                   'Step56 count cross-check failed for '+name)
        ensure(abs(macro-conf['lock']['validation_evidence']['macro_iou_candidate_validation_only'])<1e-10,
               'Locked validation macro IoU was not reproduced')
    ensure(summary['valid_pixels']==summary['building_only_pixels']+summary['road_only_pixels']+
           summary['building_road_overlap_pixels']+summary['neither_pixels'],'Pixel partition accounting mismatch')
    summary['building_road_overlap_fraction_of_valid']=summary['building_road_overlap_pixels']/max(1,summary['valid_pixels'])
    report={'stage':60,'utc':datetime.now(timezone.utc).isoformat(),
            'status':'FULL_LOUISIANA_NUMERICAL_AUDIT_COMPLETE' if len(ds)==1005 else 'SUBSET_ENGINEERING_ONLY',
            'training_performed':False,'external_test_accessed':False,'external_test_authorized':False,
            'scientific_publication_split_approved':False,
            'locked_model_checkpoint_epoch':7,'locked_predictor_rule':'flood_priority',
            'locked_thresholds':dict(zip(NAMES,conf['thresholds'])),
            'validation_tiles_processed':len(ds),'validation_sources_analyzed':len(groups),
            'integrity_sha256':conf['checks'],'step38_source_sha256':conf['step38_sha256'],
            'loader_vs_npz_numeric_equivalence':loader_checks,
            'amp_vs_fp32_first_tile_diagnostic':numeric,
            'within_pair_conflicts':within,
            'cross_category_overlap':summary,
            'per_class_metrics':result_metrics,'macro_iou':macro,
            'step57_validation_reproduced':len(ds)==1005,
            'interpretation':{'building_road_overlap':'Multilabel category overlap; not automatically a data error or evidence of distinct physical structures',
               'acquisition_independence':'UNVERIFIED','benchmark_negative_semantics':'UNVERIFIED','selection_bias':'Validation-selected policy',
               'fp32_amp':'Engineering sensitivity only; no requirement of identical FP16 and FP32 logits'},
            'human_protocol_review_required':True}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with open(args.output_dir/'step60_per_source_overlap.csv','w',encoding='utf-8',newline='') as f:
        columns=['source_label','valid_pixels','building_road_overlap_pixels','both_flooded_building_and_flooded_road_pixels']
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for source,record in sorted(groups.items()):w.writerow({'source_label':source,**record})
    save(args.output_dir/'step60_report.json',report)
    with open(args.output_dir/'STEP60_REVIEW.md','w',encoding='utf-8') as f:
        f.write('# Step 60: numerical & cross-category overlap audit\n\n')
        f.write('Status: '+report['status']+'\n\n')
        f.write('Macro IoU: '+str(macro)+' (Louisiana validation only, selection-biased)\n\n')
        f.write('Building-road overlap pixels: '+str(summary['building_road_overlap_pixels'])+' / '+str(summary['valid_pixels'])+'\n\n')
        f.write('Germany untouched; acquisition independence unverified; nonflood negatives not verified.\n')
    print('Report:',args.output_dir/'step60_report.json')
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--lock',type=Path,default=LOCK_PATH)
    p.add_argument('--step58',type=Path,default=STEP58_PATH)
    p.add_argument('--step59',type=Path,default=STEP59_PATH)
    p.add_argument('--step38',type=Path,default=STEP38_PATH)
    p.add_argument('--output-dir',type=Path,default=OUT)
    p.add_argument('--max-val-tiles',type=int,default=0,help='0 for entire 1005-tile validation set')
    p.add_argument('--sample-tiles',type=int,default=8,help='Loader/NPZ equivalence sample count')
    p.add_argument('--amp',choices=['fp16','off'],default='fp16')
    p.add_argument('--preflight',action='store_true')
    args=p.parse_args(argv)
    if args.max_val_tiles<0 or args.sample_tiles<1:p.error('Must have max-val-tiles >= 0, sample-tiles >= 1')
    conf=verify_inputs(args)
    print('PASS: locked code, Step38, checkpoint, Step57-59 provenance, 1005 Louisiana tiles')
    print('Germany will NOT be opened. Lock remains candidate-only.')
    if args.preflight:return 0
    return full_scan(args,conf)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print('STEP60 FAILED: '+str(exc),file=sys.stderr)
        raise
