#!/usr/bin/env python3
"""Step54: paired source-level bootstrap comparing frozen Step48 and Step51 checkpoints.

No training and NO Germany data. Uses only the SHA-256 locked Step47 Louisiana
validation manifest. Primary comparison uses the PREDECLARED fixed 0.50 threshold
for both models. Also checks per-pixel logically contradictory class channels.
Source-level bootstrap is an uncertainty analysis of geographic validation, NOT
independent acquisition-level inference or publication-grade evidence.

Usage:
  python step54_paired_source_bootstrap.py --preflight
  python step54_paired_source_bootstrap.py --max-val-tiles 24 --bootstraps 200  # engineering-only
  python step54_paired_source_bootstrap.py --max-val-tiles 0 --bootstraps 2000

Requires step42_pretrained_512_gpu_test.py in the same folder (or E:\\Flood_AI).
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

ROOT = Path(r'E:\Flood_AI\results')
CLASS_NAMES = ('benchmark_nonflood_building', 'benchmark_flood_building',
               'benchmark_nonflood_road', 'benchmark_flood_road')
METHODS = ('step48_bce', 'step51_balanced_dice')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    with open(path,encoding='utf-8') as f:
        return json.load(f)


def atomic_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.json.tmp')
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(data,f,indent=2,allow_nan=False)
    os.replace(tmp,path)


def verify(args):
    lock=load_json(args.protocol_dir/'step47_protocol_report.json')
    if lock.get('status')!='PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED':
        raise ValueError('Missing Step47 provisional lock')
    manifest=args.protocol_dir/'step47_validation_tiles.csv'
    digest=sha256(manifest)
    if digest!=lock.get('output_sha256',{}).get(manifest.name):
        raise ValueError('Validation manifest SHA-256 mismatch')
    with open(manifest,newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=1005:
        raise ValueError('Expected exactly 1005 locked validation tiles')
    if any(r.get('region')!='Louisiana_East' or r.get('protocol_role')!='validation' for r in rows):
        raise ValueError('Non-validation or non-Louisiana tile: refusing scan')
    if len({r['tile_path'] for r in rows})!=1005:
        raise ValueError('Duplicate tile paths')
    paths={
      'step48_bce':args.baseline_dir/'best_exploratory_checkpoint.pt',
      'step51_balanced_dice':args.improved_dir/'best_step51_checkpoint.pt'
    }
    reports={
      'step48_bce':load_json(args.baseline_dir/'step48_report.json'),
      'step51_balanced_dice':load_json(args.improved_dir/'step51_report.json')
    }
    epochs={}
    for method,report in reports.items():
        if report.get('status')!='PASS_EXPLORATORY_ONLY' or report.get('external_test_loaded') is not False:
            raise ValueError(method+': unverified completed run or external protection')
        if report.get('validation_subset_limited') is not False or report.get('training_subset_limited') is not False:
            raise ValueError(method+': subset engineering run cannot be compared')
        if report.get('lock_hashes',{}).get('validation')!=digest:
            raise ValueError(method+': report uses different validation manifest')
        if report.get('train_tiles_used')!=2676 or report.get('validation_tiles_used')!=1005:
            raise ValueError(method+': non-full training or validation counts')
        field='validation_bce' if method=='step48_bce' else 'validation_combined_loss'
        best=min(report['history'],key=lambda r:r[field])
        epochs[method]=int(best['epoch'])
        if not paths[method].is_file():
            raise FileNotFoundError(paths[method])
    if epochs!={'step48_bce':8,'step51_balanced_dice':7}:
        raise ValueError('Unexpected best checkpoint selection epoch; inspect runs')
    return manifest,rows,paths,reports,epochs,digest


def metrics(tp,fp,fn):
    denom=tp+fp+fn
    return float(tp/denom) if denom else None


def aggregate_per_source(raw):
    import numpy as np
    keys=sorted(raw)
    counts={m:{} for m in METHODS}
    for method in METHODS:
        for field in ('tp','fp','fn'):
            counts[method][field]=np.stack([raw[s][method][field] for s in keys],axis=0)
    return keys,counts


def summarize(counts,indices=None):
    import numpy as np
    result={}
    for method in METHODS:
        tp=counts[method]['tp'] if indices is None else counts[method]['tp'][indices]
        fp=counts[method]['fp'] if indices is None else counts[method]['fp'][indices]
        fn=counts[method]['fn'] if indices is None else counts[method]['fn'][indices]
        tp,fp,fn=tp.sum(axis=0),fp.sum(axis=0),fn.sum(axis=0)
        ious=[metrics(int(tp[i]),int(fp[i]),int(fn[i])) for i in range(4)]
        result[method]={'class_ious':ious,'macro_iou':float(np.mean(ious)) if all(x is not None for x in ious) else None}
    return result


def bootstrap(counts,n,seed):
    import numpy as np
    n_sources=len(counts[METHODS[0]]['tp'])
    rng=np.random.default_rng(seed)
    observed=summarize(counts)
    arrays=[]
    for _ in range(n):
        idx=rng.integers(0,n_sources,size=n_sources)
        r=summarize(counts,idx)
        if any(r[m]['macro_iou'] is None for m in METHODS):
            continue
        a=r[METHODS[0]]['class_ious']; b=r[METHODS[1]]['class_ious']
        arrays.append([r[METHODS[1]]['macro_iou']-r[METHODS[0]]['macro_iou']] + [b[i]-a[i] for i in range(4)])
    if len(arrays)<max(50,int(n*.70)):
        raise RuntimeError('Too many undefined bootstrap draws; inspect source support')
    draws=np.asarray(arrays,dtype=np.float64)
    names=('macro_iou',)+CLASS_NAMES
    intervals={}
    for j,name in enumerate(names):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        intervals[name]={'delta_pp':float((observed[METHODS[1]]['macro_iou']-observed[METHODS[0]]['macro_iou'] if j==0 else observed[METHODS[1]]['class_ious'][j-1]-observed[METHODS[0]]['class_ious'][j-1])*100),
                         'percentile_95_ci_delta_pp':[float(lo*100),float(hi*100)],
                         'fraction_draws_delta_le_zero':float(np.mean(draws[:,j]<=0))}
    return intervals,len(arrays)


def collect(args,rows,paths,epochs):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    try:
        from step42_pretrained_512_gpu_test import SpaceNetTiles,SiameseSwin512
    except ImportError as exc:
        raise RuntimeError('Put step42_pretrained_512_gpu_test.py in E:\\Flood_AI alongside this script') from exc
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --preflight on non-GPU machines')
    # Never load anything except the locked validation manifest. No Germany data.
    dataset=SpaceNetTiles(str(args.protocol_dir/'step47_validation_tiles.csv'),args.max_val_tiles)
    if len(dataset.rows)!=len(rows[:args.max_val_tiles] if args.max_val_tiles else rows):
        raise RuntimeError('Manifest dataset size mismatch')
    loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
    selected=rows[:len(dataset)]
    raw=defaultdict(lambda:{m:{k:np.zeros(4,dtype=np.int64) for k in ('tp','fp','fn')} for m in METHODS})
    per_source_conflicts=defaultdict(lambda:{m:{'building':0,'road':0,'valid_pixels':0} for m in METHODS})
    sample_tiles=[]
    for m in METHODS:
        torch.cuda.empty_cache()
        model=SiameseSwin512(pretrained=False).cuda().eval()
        # Only load checkpoints generated locally by this project and trusted by user.
        ck=torch.load(paths[m],map_location='cpu',weights_only=False)
        if int(ck.get('epoch',-1))!=epochs[m]:
            raise ValueError(m+': saved checkpoint epoch differs from selected best-loss epoch')
        if 'model' not in ck:
            raise ValueError(m+': model state missing')
        model.load_state_dict(ck['model'],strict=True)
        with torch.inference_mode():
            for i,(pre,post,y,valid) in enumerate(loader):
                row=selected[i]
                key=(row['region'],row['source_label'])
                if not bool((valid>.5).any()):
                    continue
                with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=args.amp=='fp16'):
                    p=model(pre.cuda(non_blocking=True),post.cuda(non_blocking=True)).float().sigmoid()
                if p.shape!=y.shape or not bool(torch.isfinite(p).all()):
                    raise ValueError(f'{m}: invalid prediction on tile {i}')
                pred=(p>=0.5).cpu().numpy()[0]
                target=(y>.5).numpy()[0]
                v=(valid>.5).numpy()[0,0]
                for c in range(4):
                    raw[key][m]['tp'][c]+=np.count_nonzero(pred[c]&target[c]&v)
                    raw[key][m]['fp'][c]+=np.count_nonzero(pred[c]&~target[c]&v)
                    raw[key][m]['fn'][c]+=np.count_nonzero(~pred[c]&target[c]&v)
                per_source_conflicts[key][m]['building']+=int(np.count_nonzero(pred[0]&pred[1]&v))
                per_source_conflicts[key][m]['road']+=int(np.count_nonzero(pred[2]&pred[3]&v))
                per_source_conflicts[key][m]['valid_pixels']+=int(np.count_nonzero(v))
                if args.examples and m==METHODS[1] and len(sample_tiles)<args.examples:
                    # Actual qualitative examples: source image, reference mask and prediction overlays.
                    # Keep small in memory; write PNG immediately after batch.
                    save_overlay(args.output_dir/'overlays',str(i+1),pre.numpy()[0],post.numpy()[0],target,pred,v,row)
                    sample_tiles.append({'source':row['source_label'],'tile_path':row['tile_path']})
                if (i+1)%100==0 or i+1==len(loader):
                    print(m, 'validation tiles', i+1,'/',len(loader),flush=True)
        del model
        torch.cuda.empty_cache()
    return raw,per_source_conflicts,sample_tiles


def save_overlay(folder,index,pre,post,gt,pred,valid,row):
    import numpy as np
    from PIL import Image,ImageDraw
    folder.mkdir(parents=True,exist_ok=True)
    rgb=(np.clip(post.transpose(1,2,0),0,1)*255).astype(np.uint8)
    # Colors: cyan non-flood building, magenta flood building,
    # yellow non-flood road, red flood road; independent channel overlays.
    palette=np.array([[0,225,225],[255,0,200],[255,200,0],[245,40,40]],dtype=np.float32)
    def render(mask):
        f=rgb.astype(np.float32).copy()
        for c in range(4):
            active=mask[c] & valid
            f[active]=0.55*f[active]+0.45*palette[c]
        f[~valid]=0
        return np.uint8(np.clip(f,0,255))
    gt_vis=render(gt); pred_vis=render(pred)
    base=np.concatenate([rgb,gt_vis,pred_vis],axis=1)
    top=28
    canvas=Image.new('RGB',(base.shape[1],base.shape[0]+top),(255,255,255))
    canvas.paste(Image.fromarray(base),(0,top))
    d=ImageDraw.Draw(canvas)
    for k,title in enumerate(('POST IMAGE','BENCHMARK TARGET','STEP51 PRED @ 0.50')):
        d.text((k*512+12,7),title,fill=(0,0,0))
    canvas.save(folder/f'validation_tile_{int(index):04d}.png')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--protocol-dir',type=Path,default=ROOT/'spacenet8_step47_protocol_lock')
    ap.add_argument('--baseline-dir',type=Path,default=ROOT/'spacenet8_step48_full')
    ap.add_argument('--improved-dir',type=Path,default=ROOT/'spacenet8_step51_balanced_dice')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'spacenet8_step54_paired_bootstrap')
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--max-val-tiles',type=int,default=0,help='0=full 1005 validation tiles')
    ap.add_argument('--bootstraps',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--amp',choices=['fp16','off'],default='fp16')
    ap.add_argument('--examples',type=int,default=4,help='Save this many Step51 sample overlays')
    args=ap.parse_args(argv)
    if args.max_val_tiles<0 or args.bootstraps<50 or args.examples<0:
        ap.error('Invalid max-val-tiles, bootstraps or examples')
    manifest,rows,paths,reports,epochs,digest=verify(args)
    print('PREFLIGHT PASS: validated 1005 Louisiana-only tiles, checkpoint reports and locked manifests.')
    print('Checkpoint selection:',epochs)
    print('Unique source images:',len({r['source_label'] for r in rows}))
    if args.preflight:
        print('No pixel arrays or external Germany test accessed.')
        return 0
    import numpy as np
    args.output_dir.mkdir(parents=True,exist_ok=True)
    subset=args.max_val_tiles>0
    raw,conflicts,examples=collect(args,rows,paths,epochs)
    keys,counts=aggregate_per_source(raw)
    observed=summarize(counts)
    intervals,valid_draws=bootstrap(counts,args.bootstraps,args.seed)
    with open(args.output_dir/'step54_per_source_counts.csv','w',newline='',encoding='utf-8') as f:
        header=['region','source_label','method','tp_b0','tp_b1','tp_r0','tp_r1',
                'fp_b0','fp_b1','fp_r0','fp_r1','fn_b0','fn_b1','fn_r0','fn_r1',
                'contradictory_building_pixels','contradictory_road_pixels','valid_pixels']
        writer=csv.DictWriter(f,fieldnames=header);writer.writeheader()
        for region,source in keys:
            for m in METHODS:
                r=raw[(region,source)][m]
                cr=conflicts[(region,source)][m]
                writer.writerow(dict(zip(header,[region,source,m,*r['tp'].tolist(),*r['fp'].tolist(),*r['fn'].tolist(),
                                                cr['building'],cr['road'],cr['valid_pixels']])))
    totals={}
    for method in METHODS:
        totals[method]={field:int(sum(conflicts[s][method][field] for s in keys)) for field in ('building','road','valid_pixels')}
    report={'stage':54,'utc':datetime.now(timezone.utc).isoformat(),
            'status':'PAIRED_FULL_VALIDATION_COMPLETE' if not subset else 'SUBSET_ENGINEERING_DIAGNOSTIC_ONLY',
            'mode':'READ_ONLY_TWO_FROZEN_CHECKPOINTS_PAIRED_SOURCE_BOOTSTRAP',
            'training_performed':False,'external_test_accessed':False,
            'predeclared_common_threshold':0.5,'checkpoint_selection_epochs':epochs,
            'validation_manifest_sha256':digest,
            'checkpoint_sha256':{m:sha256(p) for m,p in paths.items()},
            'validation_tiles_processed':args.max_val_tiles if subset else 1005,
            'validation_sources_analyzed':len(keys),'bootstrap_source_resamples_requested':args.bootstraps,
            'bootstrap_source_resamples_valid':valid_draws,'bootstrap_seed':args.seed,
            'point_estimates':observed,'paired_bootstrap_differences':intervals,
            'contradictory_predictions_by_method':totals,'example_overlays':examples,
            'warnings':['Louisiana validation is geographically blocked but acquisition independence is unverified.',
                        'Bootstrap resamples 113 source images, not independent acquisitions.',
                        'Bootstrap CI is descriptive conditional on selected checkpoints and validation set; not independent generalization.',
                        'Benchmark nonflood convention is not verified negative truth.',
                        'Overlap of nonflood and flooded predicted channels is a contradiction; do not deploy without resolution.',
                        'Qualitative overlays use deterministic first tiles, not cherry-picked examples.',
                        'Germany external test has not been accessed.']}
    atomic_json(args.output_dir/'step54_report.json',report)
    print('Status:',report['status'])
    print('Source-level point IoU:',{m:observed[m]['macro_iou'] for m in METHODS})
    print('Paired macro delta (pp) and 95% CI:',intervals['macro_iou'])
    print('Contradictory predictions:',totals)
    print('Report:',args.output_dir/'step54_report.json')
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'Step54 failed: {type(exc).__name__}: {exc}',file=sys.stderr)
        raise
