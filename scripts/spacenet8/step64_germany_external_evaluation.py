#!/usr/bin/env python3
"""Step 64: ONE-TIME Germany external-domain benchmark evaluation.

Expected project: E:\\Flood_AI; conda env flood_ai with torch/CUDA/timm.
No training, checkpoint selection, calibration, Germany-based tuning, or
independent-review signature gate (none required for this public benchmark).
The immutable attempt marker is created before Germany manifests/images are read.
An interrupted evaluation is still recorded as a used attempt: investigate
rather than silently restarting/cherry-picking another run.

Commands:
    python step64_germany_external_evaluation.py --preflight
    python step64_germany_external_evaluation.py --run

DO NOT run --run more than once. Do not use a Germany subset as a smoke test.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, sys, traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path(r'E:\Flood_AI')
NAMES = ('benchmark_nonflood_building','benchmark_flood_building',
         'benchmark_nonflood_road','benchmark_flood_road')
THRESHOLDS = (.9,.2,.8,.7)
GERMANY_MANIFEST_SHA256 = '92bf785d63724c5421d50a1e49a5b5ba73a3b5c287abcdc65686e17b8f03835e'
STEP38_SHA256 = '207491e15fb32b4f7cdde3ecb1dec3fb00bbcc698374b0d6ae66d8309a966463'


def now(): return datetime.now(timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as fh:
        for block in iter(lambda:fh.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load(path):
    with open(path,encoding='utf-8-sig') as f:return json.load(f)
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    os.replace(tmp,path)
def require(ok,reason):
    if not ok:raise RuntimeError(reason)


def preflight(root):
    results=root/'results'
    lock_path=results/'spacenet8_step57_candidate_lock'/'step57_candidate_lock.json'
    report60_path=results/'spacenet8_step60_numerical_overlap'/'step60_report.json'
    lock=load(lock_path); report60=load(report60_path)
    require(lock.get('stage')==57,'Step57 lock missing')
    require(lock.get('status')=='CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST',
            'Unexpected Step57 original lock status; do not modify historical file')
    require(report60.get('stage')==60 and report60.get('step57_validation_reproduced') is True,
            'Step60 complete full numerical reproduction required')
    require(report60.get('validation_tiles_processed')==1005,'Step60 must be full Louisiana run')
    require(report60.get('external_test_accessed') is False,'Previous report indicates Germany already accessed')
    require(lock['model']['checkpoint_epoch']==7,'Checkpoint epoch not frozen')
    require(lock['predictor']['rule']=='flood_priority','Unexpected decision rule')
    th=tuple(float(lock['predictor']['thresholds'][n]) for n in NAMES)
    require(th==THRESHOLDS,'Frozen thresholds changed')
    require(report60['locked_thresholds']==lock['predictor']['thresholds'],
            'Step60 and Step57 predictor thresholds differ')
    require(abs(report60['macro_iou']-lock['validation_evidence']['macro_iou_candidate_validation_only'])<1e-12,
            'Louisiana reference score changed')
    require(report60['locked_predictor_rule']=='flood_priority','Step60 rule mismatch')
    require(report60['within_pair_conflicts']=={'building':0,'road':0},'Step60 conflicts not zero')
    paths=lock['provenance']['file_paths']
    hashes=lock['provenance']['sha256']
    for k,expected in hashes.items():
        f=Path(paths[k])
        require(f.is_file(),f'Frozen file missing: {k} -> {f}')
        require(digest(f)==expected,f'Frozen artifact SHA mismatch: {k}')
        if k in report60.get('integrity_sha256',{}):
            require(report60['integrity_sha256'][k]==expected,f'Step60 SHA differs for {k}')
    require(digest(root/'step38_prepare_tiles.py')==STEP38_SHA256,'Step38 source SHA mismatch')
    src42=root/'step42_pretrained_512_gpu_test.py'
    src56=root/'step56_status_aware.py'
    require(digest(src42)==lock['predictor']['code_sha256']['architecture'], 'Step42 hash mismatch')
    require(digest(src56)==lock['predictor']['code_sha256']['policy'], 'Step56 hash mismatch')
    # INTENTIONALLY neither read nor hash external manifest, nor open Germany tiles here.
    test_manifest=results/'spacenet8_step47_protocol_lock'/'step47_external_test_tiles.csv'
    require(test_manifest.is_file(),'Germany manifest file missing; not read during preflight')
    out=results/'spacenet8_step64_germany_one_time'
    require(not (out/'step64_attempt_started.json').exists(),
            'One-time attempt already started. Do NOT silently rerun Germany!')
    require(not (out/'step64_report.json').exists(),
            'Germany results already exist; do NOT rerun')
    return {'root':root,'lock':lock,'lock_sha256':digest(lock_path),'step60_sha256':digest(report60_path),
            'checkpoint':Path(paths['checkpoint']),'manifest':test_manifest,'output_dir':out,
            'thresholds':th, 'louisiana_macro_iou':report60['macro_iou'],
            'sha256':hashes}


def measures(row):
    tp,fp,fn,tn=[int(x) for x in row]
    def div(a,b):return a/b if b else None
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,
            'iou':div(tp,tp+fp+fn),
            'dice':div(2*tp,2*tp+fp+fn),
            'precision':div(tp,tp+fp),
            'recall':div(tp,tp+fn)}


def evaluate(cfg, marker):
    import numpy as np
    import torch
    import timm
    from torch.utils.data import DataLoader
    # Imports kept inside evaluation phase, not used in preflight.
    from step42_pretrained_512_gpu_test import SpaceNetTiles,SiameseSwin512
    from step56_status_aware import predict_policy
    require(torch.cuda.is_available(),'CUDA unavailable; cannot execute frozen FP16 evaluation')
    # The manifest is first read AFTER the one-time marker has been created.
    with open(cfg['manifest'],newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    require(digest(cfg['manifest'])==GERMANY_MANIFEST_SHA256,'Germany manifest SHA mismatch')
    require(len(rows)==1272 and len({r['tile_path'] for r in rows})==1272,
            'Expected exactly 1272 unique Germany tiles')
    require(len({r['source_label'] for r in rows})==202,
            'Expected exactly 202 Germany sources')
    require(all(r.get('region')=='Germany' and r.get('protocol_role')=='external_test' for r in rows),
            'External test manifest contains unexpected region or role')
    require(all(Path(r['tile_path']).is_file() for r in rows),'Germany tile file(s) missing')
    dataset=SpaceNetTiles(str(cfg['manifest']),0)
    require(len(dataset)==1272 and len(dataset.rows)==len(rows),'Loader size mismatch')
    require(all(x['tile_path']==y['tile_path'] for x,y in zip(dataset.rows,rows)),
            'Dataset manifest ordering mismatch')
    loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
    model=SiameseSwin512(pretrained=False).cuda().eval()
    # Checkpoint is a previously trained, SHA-verified local user artifact.
    ckpt=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=False)
    require(ckpt.get('epoch')==7 and 'model' in ckpt,'Checkpoint structure differs')
    model.load_state_dict(ckpt['model'],strict=True)
    totals=np.zeros((4,4),dtype=np.int64)
    per_source=defaultdict(lambda:{'counts':np.zeros((4,4),dtype=np.int64),'tiles':0,'valid_pixels':0,
                                   'building_road_overlap_pixels':0,'both_flooded_overlap_pixels':0})
    valid_total=0; within_b=within_r=0; overlap=both_flooded=0
    for idx,(pre,post,target,valid) in enumerate(loader):
        row=rows[idx]
        require(row['region']=='Germany','Non-Germany tile in external loader')
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
            logits=model(pre.cuda(non_blocking=True),post.cuda(non_blocking=True)).float()
        require(tuple(logits.shape)==tuple(target.shape),'Prediction/target shapes do not match')
        require(bool(torch.isfinite(logits).all()),f'Nonfinite logits at tile {idx}')
        probs=logits.sigmoid().cpu().numpy()[0]
        preds=predict_policy(probs,cfg['thresholds'],'flood_priority')
        # Independently verify the frozen decision rule.
        separate=np.zeros_like(preds,dtype=bool)
        for nonflood,flood in ((0,1),(2,3)):
            separate[flood]=probs[flood]>=cfg['thresholds'][flood]
            separate[nonflood]=(probs[nonflood]>=cfg['thresholds'][nonflood]) & ~separate[flood]
        require(np.array_equal(preds,separate),'Frozen rule and independent policy disagree')
        truth=(target.numpy()[0]>.5)
        v=(valid.numpy()[0,0]>.5)
        key=row['source_label']; s=per_source[key]
        s['tiles']+=1; vnum=int(v.sum());s['valid_pixels']+=vnum;valid_total+=vnum
        for c in range(4):
            p=preds[c];t=truth[c]
            cell=np.array([np.count_nonzero(p&t&v),np.count_nonzero(p&~t&v),
                           np.count_nonzero(~p&t&v),np.count_nonzero(~p&~t&v)],dtype=np.int64)
            totals[c]+=cell;s['counts'][c]+=cell
        b=int(np.count_nonzero(preds[0]&preds[1]&v))
        r=int(np.count_nonzero(preds[2]&preds[3]&v))
        require(b==0 and r==0,'Flood/non-flood exclusivity violated')
        within_b+=b;within_r+=r
        both=(preds[0]|preds[1])&(preds[2]|preds[3])&v
        all_flood=preds[1]&preds[3]&v
        bo=int(np.count_nonzero(both));bf=int(np.count_nonzero(all_flood))
        overlap+=bo;both_flooded+=bf
        s['building_road_overlap_pixels']+=bo;s['both_flooded_overlap_pixels']+=bf
        if (idx+1)%100==0 or idx+1==1272:
            print(f'Germany external evaluation: {idx+1}/1272 tiles',flush=True)
    require(len(per_source)==202,'External source count changed during scan')
    require(all(int(totals[c].sum())==valid_total for c in range(4)),
            'Per-channel confusion counts do not cover valid pixels')
    cls={n:measures(totals[i]) for i,n in enumerate(NAMES)}
    macro=sum(cls[n]['iou'] for n in NAMES)/4 if all(cls[n]['iou'] is not None for n in NAMES) else None
    # Source-bootstrap uncertainty is conditional on observed source IDs and
    # should NOT be called acquisition-independent evidence.
    mats=np.stack([per_source[k]['counts'] for k in sorted(per_source)])
    rng=np.random.default_rng(42); nsrc=len(mats)
    boot=[]
    for _ in range(2000):
        cc=mats[rng.integers(0,nsrc,size=nsrc)].sum(axis=0)
        un=cc[:,0]+cc[:,1]+cc[:,2]
        if np.all(un>0):boot.append(float(np.mean(cc[:,0]/un)))
    ci=[float(x) for x in np.percentile(boot,[2.5,97.5])] if boot else None
    result={'stage':64,'utc':now(),'status':'COMPLETE_ONE_TIME_GERMANY_EXTERNAL_DOMAIN',
            'training_performed':False,'germany_based_tuning_performed':False,
            'external_test_accessed':True,'attempt_marker_path':str(marker),
            'checkpoint_epoch':7,'checkpoint_sha256':digest(cfg['checkpoint']),
            'policy':'flood_priority','thresholds':dict(zip(NAMES,cfg['thresholds'])),
            'amp':'cuda_fp16_autocast','torch_version':torch.__version__,
            'timm_version':timm.__version__,'python_version':platform.python_version(),
            'cuda_device':torch.cuda.get_device_name(0),'germany_manifest_sha256':GERMANY_MANIFEST_SHA256,
            'louisiana_validation_macro_iou_reference':cfg['louisiana_macro_iou'],
            'germany_tiles_processed':1272,'germany_sources_analyzed':nsrc,
            'valid_pixels':int(valid_total),'per_class_metrics':cls,
            'macro_iou':macro,'delta_vs_louisiana_validation_pp':
               100*(macro-cfg['louisiana_macro_iou']) if macro is not None else None,
            'source_bootstrap_resamples_requested':2000,'source_bootstrap_resamples_valid':len(boot),
            'source_bootstrap_percentile_95_ci_macro_iou':ci,
            'within_pair_conflicts':{'building':within_b,'road':within_r},
            'cross_category_overlap':{'building_road_overlap_pixels':overlap,
                'both_flooded_building_and_road_pixels':both_flooded,
                'fraction_of_valid_pixels':overlap/valid_total if valid_total else None},
            'protocol_evidence':{'step57_lock_sha256':cfg['lock_sha256'],
                                 'step60_report_sha256':cfg['step60_sha256'],
                                 'architecture_code_sha256':cfg['sha256']['architecture_code'],
                                 'policy_code_sha256':cfg['sha256']['policy_code'],
                                 'step38_source_sha256':STEP38_SHA256},
            'reporting_limitations':[
                'External-domain SpaceNet8 benchmark segmentation, not verified real-world causal flood damage.',
                'Benchmark nonflood denotes label convention, not verified-negative flood-status observation.',
                'Louisiana checkpoint and policy were selected on Louisiana validation.',
                'Louisiana train/validation satellite acquisition independence remains unverified.',
                'Source bootstrap assumes source units; distinct acquisition independence not established.',
                'Do not change checkpoint, preprocessing or thresholds based on Germany performance.',
                'The comparison of Louisiana and Germany IoU is descriptive, not a paired controlled comparison.'
            ]}
    return result,per_source


def write_sources(out, per_source):
    with open(out/'step64_per_source_counts.csv','w',newline='',encoding='utf-8') as f:
        cols=['region','source_label','tiles','valid_pixels','class','tp','fp','fn','tn',
              'iou','dice','precision','recall','building_road_overlap_pixels',
              'both_flooded_overlap_pixels']
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for name,src in sorted(per_source.items()):
            for c,cl in enumerate(NAMES):
                writer.writerow({'region':'Germany','source_label':name,'tiles':src['tiles'],
                                 'valid_pixels':src['valid_pixels'],'class':cl,
                                 **measures(src['counts'][c]),
                                 'building_road_overlap_pixels':src['building_road_overlap_pixels'],
                                 'both_flooded_overlap_pixels':src['both_flooded_overlap_pixels']})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true',help='Check frozen files; do not read Germany manifest/images')
    group.add_argument('--run',action='store_true',help='Begin one-time complete 1272-tile Germany evaluation')
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    a=ap.parse_args()
    cfg=preflight(a.root)
    print('PASS: checkpoint, code, policy, Louisiana reproduction and source hashes verified')
    print('Frozen Germany evaluation: FP16; flood priority; thresholds',THRESHOLDS)
    if a.preflight:
        print('NO Germany manifest content or image accessed. One-time marker not created.')
        return 0
    out=cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    marker=out/'step64_attempt_started.json'
    # Atomic exclusive creation prevents re-running a one-time external experiment.
    attempt={'stage':64,'started_utc':now(),'state':'STARTED_NO_RESTART',
             'germany_test_access_expected':True,'step57_lock_sha256':cfg['lock_sha256'],
             'step60_report_sha256':cfg['step60_sha256'],
             'manifest_expected_sha256':GERMANY_MANIFEST_SHA256,
             'frozen_policy':'flood_priority','frozen_thresholds':list(THRESHOLDS),
             'purpose':'Single predeclared Germany external-domain evaluation; not a review signature gate'}
    with open(marker,'x',encoding='utf-8') as f:
        json.dump(attempt,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    try:
        report,per_source=evaluate(cfg,marker)
        write_sources(out,per_source)
        save(out/'step64_report.json',report)
        save(out/'step64_integrity.json',{
            'stage':64,'timestamp':now(),'report_sha256':digest(out/'step64_report.json'),
            'per_source_csv_sha256':digest(out/'step64_per_source_counts.csv'),
            'attempt_marker_sha256':digest(marker)})
        print('COMPLETE: Germany external macro IoU:',report['macro_iou'])
        print('Germany results:',out/'step64_report.json')
        return 0
    except Exception as exc:
        save(out/'step64_failure.json',{'stage':64,'utc':now(),'status':'ONE_TIME_ATTEMPT_FAILED',
             'error_type':type(exc).__name__,'error':str(exc),
             'warning':'Do not retry or delete the marker without documenting reasons; Germany may have been accessed.'})
        raise


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print('Step64 error:',type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)
