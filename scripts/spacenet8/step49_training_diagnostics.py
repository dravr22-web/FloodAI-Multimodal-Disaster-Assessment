#!/usr/bin/env python3
"""Step 49: leakage-safe Step48 training diagnostics and optional validation threshold audit.

Default is a read-only CPU report inspection; NO GPU or test tile access.
Use --threshold-sweep ONLY after Step48 status is PASS_EXPLORATORY_ONLY,
and with --output-dir pointing to the matching full training run.

    python step49_training_diagnostics.py --output-dir E:\\Flood_AI\\results\\spacenet8_step48_full
    python step49_training_diagnostics.py --output-dir E:\\Flood_AI\\results\\spacenet8_step48_full --threshold-sweep --max-val-tiles 100

Validation threshold results are exploratory and MUST NOT be used as independent-test estimates.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

CLASSES = ['benchmark_nonflood_building', 'benchmark_flood_building', 'benchmark_nonflood_road', 'benchmark_flood_road']
THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def diagnose(report):
    history = report.get('history') or []
    records = []
    for h in history:
        metric = h.get('validation_class_metrics', {})
        entries = {c:{'iou': metric.get(c,{}).get('iou'), 'tp':metric.get(c,{}).get('tp'),
                      'fp':metric.get(c,{}).get('fp'), 'fn':metric.get(c,{}).get('fn')}
                   for c in CLASSES}
        records.append({'epoch':h.get('epoch'), 'train_bce':h.get('train_bce'),
                        'validation_bce':h.get('validation_bce'), 'macro_iou':h.get('validation_macro_iou'),
                        'flood_building_iou':entries[CLASSES[1]]['iou'],
                        'flood_road_iou':entries[CLASSES[3]]['iou'],
                        'skipped_training_batches':h.get('training_batches_skipped_no_valid'),
                        'classes':entries})
    flooded_zero = bool(records and all((e['classes'][c]['tp'] or 0) == 0 for e in records for c in (CLASSES[1], CLASSES[3])))
    return {'recorded_epochs':len(records), 'requested_epochs':report.get('epochs_requested'),
            'latest_status':report.get('status'), 'records':records,
            'flooded_classes_zero_tp_across_recorded_epochs':flooded_zero,
            'interpretation':('No flooded-class true positives at fixed 0.5 decision threshold. '
                              'This does NOT show whether lower thresholds recover the classes.' if flooded_zero else
                              'At least one flooded-class true positive has been recorded at threshold 0.5.'),
            'best_reported_validation_bce':report.get('best_val_loss')}


def compute_sweep(model, manifest, max_tiles, output, amp):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from step42_pretrained_512_gpu_test import SiameseSwin512, SpaceNetTiles
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for threshold sweep; default report audit can run on CPU')
    # Create an uninitialized backbone, then load the exact trained checkpoint.
    net = SiameseSwin512(pretrained=False).cuda().eval()
    checkpoint = torch.load(output/'best_exploratory_checkpoint.pt', map_location='cpu', weights_only=False)
    if 'model' not in checkpoint:
        raise RuntimeError('Checkpoint has no model state')
    net.load_state_dict(checkpoint['model'], strict=True)
    data = SpaceNetTiles(str(manifest), max_tiles)
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    sums = {t:{k:np.zeros(4,dtype=np.int64) for k in ('tp','fp','fn')} for t in THRESHOLDS}
    probability_summary = np.zeros((4, 5), dtype=np.int64)
    processed = skipped = 0
    with torch.inference_mode():
        for idx,(pre, post, mask, valid) in enumerate(loader):
            if valid.sum().item() == 0:
                skipped += 1
                continue
            pre,post,mask,valid = [v.cuda(non_blocking=True) for v in (pre,post,mask,valid)]
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                p = net(pre,post).float().sigmoid()
            if not torch.isfinite(p).all():
                raise RuntimeError(f'Nonfinite predictions for tile {idx}')
            truth = mask > 0.5
            support = valid > 0.5
            for t in THRESHOLDS:
                pred = p >= t
                v = support.expand_as(truth)
                axes = (0,2,3)
                sums[t]['tp'] += (pred & truth & v).sum(dim=axes).cpu().numpy()
                sums[t]['fp'] += (pred & ~truth & v).sum(dim=axes).cpu().numpy()
                sums[t]['fn'] += (~pred & truth & v).sum(dim=axes).cpu().numpy()
            processed += 1
            if processed % 25 == 0:
                print(f'Validation tiles scanned: {processed}/{len(data)}', flush=True)
    results = []
    for t in THRESHOLDS:
        scores = {}
        for c, name in enumerate(CLASSES):
            tp, fp, fn = [int(sums[t][k][c]) for k in ('tp','fp','fn')]
            union = tp+fp+fn
            scores[name] = {'tp':tp,'fp':fp,'fn':fn,'iou':round(tp/union,6) if union else None,
                            'dice':round(2*tp/(2*tp+fp+fn),6) if union else None}
        results.append({'threshold':t,'classes':scores})
    return {'evaluated_tiles':processed, 'skipped_empty_tiles':skipped,
            'total_selected_tiles':len(data), 'checkpoint_epoch':checkpoint.get('epoch'),
            'results':results,
            'caution':'Threshold comparison uses the same provisional Louisiana validation groups. Not independent test performance.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,default=Path(r'E:\Flood_AI\results\spacenet8_step48_full'))
    ap.add_argument('--protocol-dir',type=Path,default=Path(r'E:\Flood_AI\results\spacenet8_step47_protocol_lock'))
    ap.add_argument('--threshold-sweep',action='store_true',help='GPU: only after completed Step48 run')
    ap.add_argument('--max-val-tiles',type=int,default=100,help='Number of validation tiles for diagnostic sweep; 0=all')
    ap.add_argument('--amp',choices=['fp16','off'],default='fp16')
    args=ap.parse_args()
    if args.max_val_tiles < 0: ap.error('--max-val-tiles must be >= 0')
    report_path=args.output_dir/'step48_report.json'
    report=load_json(report_path)
    if report.get('external_test_loaded') is not False:
        raise RuntimeError('Step48 report does not confirm external-test isolation')
    lock=load_json(args.protocol_dir/'step47_protocol_report.json')
    if lock.get('status') != 'PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED':
        raise RuntimeError('Step47 provisional lock is invalid')
    for split, file in (('train','step47_train_tiles.csv'),('validation','step47_validation_tiles.csv')):
        actual=sha256(args.protocol_dir/file)
        if actual != lock.get('output_sha256',{}).get(file) or actual != report.get('lock_hashes',{}).get(split):
            raise RuntimeError(f'Manifest SHA-256 mismatch for {split}')
    result={'stage':49, 'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'status':'READ_ONLY_DIAGNOSTICS_COMPLETE', 'external_test_accessed':False,
            'training_report':str(report_path), 'protocol_status':'PROVISIONAL',
            'analysis':diagnose(report)}
    if args.threshold_sweep:
        if report.get('status') != 'PASS_EXPLORATORY_ONLY':
            raise RuntimeError('Threshold sweep is blocked until Step48 report status is PASS_EXPLORATORY_ONLY. Do not run concurrently with training.')
        path=args.output_dir/'best_exploratory_checkpoint.pt'
        if not path.is_file(): raise FileNotFoundError(path)
        manifest=args.protocol_dir/'step47_validation_tiles.csv'
        # Import Step42 only after confirming all previous guards.
        result['sweep']=compute_sweep(None,manifest,args.max_val_tiles,args.output_dir,args.amp=='fp16')
        result['status']='VALIDATION_THRESHOLD_SWEEP_COMPLETE'
    output=args.output_dir/'step49_diagnostics_report.json'
    atomic_json(output,result)
    print('Step49:',result['status'])
    print('Recorded epochs:',result['analysis']['recorded_epochs'])
    print('Flood classes zero TP across recorded epochs:',result['analysis']['flooded_classes_zero_tp_across_recorded_epochs'])
    print('Germany external test accessed: NO')
    print('Report:',output)

if __name__=='__main__': main()
