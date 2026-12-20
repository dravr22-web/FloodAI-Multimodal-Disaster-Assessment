#!/usr/bin/env python3
"""Step 53: Full Louisiana-validation threshold evaluation of the frozen Step51 best-loss checkpoint.

NO TRAINING. NO GERMANY. Reads only Step47 validation CSV and Step51 best checkpoint.
Reports IoU, Dice, precision, recall, TP/FP/FN/TN, predicted-positive fraction
at common thresholds and channel-specific oracle-on-validation thresholds.
Thresholds MUST NOT be described as independent test performance.

Commands (Anaconda Prompt, E:\\Flood_AI):
    python step53_full_validation.py --preflight
    python step53_full_validation.py --max-val-tiles 0 --amp fp16

Requires step42_pretrained_512_gpu_test.py alongside this script, plus torch,
timm, numpy. Checkpoint must match the Step42 SiameseSwin512 architecture.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CLASSES = ('benchmark_nonflood_building', 'benchmark_flood_building',
           'benchmark_nonflood_road', 'benchmark_flood_road')
DEFAULT_THRESHOLDS = (0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3,
                      0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9)
ROOT = Path(r'E:\Flood_AI\results')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with open(temp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(temp, path)


def validate_inputs(protocol_dir, training_dir):
    lock_path = protocol_dir/'step47_protocol_report.json'
    train_report_path = training_dir/'step51_report.json'
    lock = read_json(lock_path)
    run = read_json(train_report_path)
    if lock.get('status') != 'PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED':
        raise ValueError('Step47 protocol lock is not valid')
    if lock.get('scientific_publication_split_approved') is not False:
        raise ValueError('Unexpected publication approval state')
    if run.get('status') != 'PASS_EXPLORATORY_ONLY':
        raise ValueError('Step51 full training is incomplete; run this after training finishes')
    if run.get('external_test_loaded') is not False:
        raise ValueError('Step51 does not affirm external-test protection')
    if run.get('training_subset_limited') is not False or run.get('validation_subset_limited') is not False:
        raise ValueError('Step51 report is subset/engineering-only')
    if run.get('train_tiles_used') != 2676 or run.get('validation_tiles_used') != 1005:
        raise ValueError('Step51 full-run tile counts not verified')
    if run.get('changed_factor') != 'loss_only':
        raise ValueError('Step51 run is not the isolated loss experiment')
    manifest = protocol_dir/'step47_validation_tiles.csv'
    digest = sha256(manifest)
    if digest != lock.get('output_sha256', {}).get(manifest.name):
        raise ValueError('Step47 validation manifest hash differs from protocol lock')
    if digest != run.get('lock_hashes', {}).get('validation'):
        raise ValueError('Step51 validation hash differs from Step47 lock')
    with open(manifest, 'r', newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1005 or not rows:
        raise ValueError(f'Expected 1005 validation tile entries; found {len(rows)}')
    for row in rows:
        if row.get('region') != 'Louisiana_East' or row.get('protocol_role') != 'validation':
            raise ValueError('Non-Louisiana / non-validation item in locked manifest')
    best_epoch = min(run.get('history', []), key=lambda e: e['validation_combined_loss']) if run.get('history') else None
    if not best_epoch:
        raise ValueError('Step51 history is absent')
    ckpt_path = training_dir/'best_step51_checkpoint.pt'
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    return {'manifest': manifest, 'manifest_sha256': digest, 'checkpoint': ckpt_path,
            'checkpoint_sha256': sha256(ckpt_path), 'best_epoch': best_epoch,
            'step51_report': train_report_path, 'row_count': len(rows),
            'unique_sources': len({(r['region'], r['source_label']) for r in rows})}


def calculate_metrics(tp, fp, fn, tn):
    union = tp + fp + fn
    denom_dice = 2*tp + fp + fn
    return {'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
            'iou': tp/union if union else None,
            'dice': 2*tp/denom_dice if denom_dice else None,
            'precision': tp/(tp+fp) if (tp+fp) else None,
            'recall': tp/(tp+fn) if (tp+fn) else None,
            'actual_positive_fraction': (tp+fn)/(tp+fp+fn+tn) if (tp+fp+fn+tn) else None,
            'predicted_positive_fraction': (tp+fp)/(tp+fp+fn+tn) if (tp+fp+fn+tn) else None}


def summarize_counts(counts, thresholds):
    result = []
    for t in thresholds:
        entries = {}
        for k, name in enumerate(CLASSES):
            tp, fp, fn, tn = [int(counts[t][kind][k]) for kind in ('tp','fp','fn','tn')]
            entries[name] = calculate_metrics(tp, fp, fn, tn)
        valid = [r['iou'] for r in entries.values() if r['iou'] is not None]
        result.append({'threshold':t, 'classes':entries, 'macro_iou':sum(valid)/len(valid) if valid else None})
    maxima = {}
    for name in CLASSES:
        eligible = [r for r in result if r['classes'][name]['iou'] is not None]
        winner = max(eligible, key=lambda r: (r['classes'][name]['iou'], -r['threshold'])) if eligible else None
        maxima[name] = {'threshold':winner['threshold'], **winner['classes'][name]} if winner else None
    common = max((r for r in result if r['macro_iou'] is not None),
                 key=lambda r:(r['macro_iou'], -r['threshold']), default=None)
    return result, maxima, {'threshold':common['threshold'], 'macro_iou':common['macro_iou']} if common else None


def evaluate_gpu(manifest, checkpoint_path, limit, amp, thresholds):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    try:
        from step42_pretrained_512_gpu_test import SiameseSwin512, SpaceNetTiles
    except ImportError as e:
        raise RuntimeError('Place step42_pretrained_512_gpu_test.py alongside Step53') from e
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU; --preflight is available without one')
    model = SiameseSwin512(pretrained=False).cuda().eval()
    # Compatible with PyTorch 2.3.1; never load third-party untrusted checkpoints.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'model' not in checkpoint:
        raise ValueError('Step51 checkpoint missing model state dictionary')
    model.load_state_dict(checkpoint['model'], strict=True)
    epoch = int(checkpoint.get('epoch', -1))
    data = SpaceNetTiles(str(manifest), limit)
    dl = DataLoader(data, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    counts = {t: {k: np.zeros(4, dtype=np.int64) for k in ('tp','fp','fn','tn')} for t in thresholds}
    skipped = 0
    valid_pixel_count = 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i, (pre, post, y, valid) in enumerate(dl, 1):
            if not torch.any(valid > 0.5):
                skipped += 1
                continue
            pre, post, y, valid = [a.cuda(non_blocking=True) for a in (pre, post, y, valid)]
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(amp == 'fp16')):
                p = model(pre, post).float().sigmoid()
            if p.shape != y.shape or not bool(torch.isfinite(p).all()):
                raise RuntimeError(f'Nonfinite or wrong-shape predictions on validation index {i}')
            gt = y > .5
            support = (valid > .5).expand_as(gt)
            valid_pixel_count += int((valid > .5).sum())
            axes = (0,2,3)
            for t in thresholds:
                predicted = p >= t
                counts[t]['tp'] += (predicted & gt & support).sum(axes).cpu().numpy()
                counts[t]['fp'] += (predicted & ~gt & support).sum(axes).cpu().numpy()
                counts[t]['fn'] += (~predicted & gt & support).sum(axes).cpu().numpy()
                counts[t]['tn'] += (~predicted & ~gt & support).sum(axes).cpu().numpy()
            if i % 50 == 0 or i == len(dl):
                print(f'Validation tiles: {i}/{len(dl)} (skipped={skipped})', flush=True)
    return {'counts': counts, 'used':len(data)-skipped, 'skipped':skipped,
            'total_selected':len(data), 'source_checkpoint_epoch':epoch,
            'valid_pixels_per_channel':valid_pixel_count,
            'peak_gpu_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,
            'gpu':torch.cuda.get_device_name(0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--protocol-dir', type=Path, default=ROOT/'spacenet8_step47_protocol_lock')
    ap.add_argument('--training-dir', type=Path, default=ROOT/'spacenet8_step51_balanced_dice')
    ap.add_argument('--output-dir', type=Path, default=ROOT/'spacenet8_step53_full_validation')
    ap.add_argument('--preflight', action='store_true', help='Only verify locked manifests, checkpoint and training report')
    ap.add_argument('--max-val-tiles', type=int, default=0, help='0=all 1005 validation tiles; subsets are diagnostics ONLY')
    ap.add_argument('--amp', choices=('fp16','off'), default='fp16')
    args = ap.parse_args(argv)
    if args.max_val_tiles < 0:
        ap.error('--max-val-tiles cannot be negative')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = validate_inputs(args.protocol_dir, args.training_dir)
    print('Step53 inputs verified. Validation:', inputs['row_count'], 'tiles from', inputs['unique_sources'], 'sources')
    print('Best Step51 epoch:', inputs['best_epoch']['epoch'], '| checkpoint:', inputs['checkpoint'].name)
    if args.preflight:
        print('PREFLIGHT PASS. No image pixels, model or Germany tiles loaded.')
        return 0
    start=time.time()
    gpu = evaluate_gpu(inputs['manifest'], inputs['checkpoint'], args.max_val_tiles, args.amp, DEFAULT_THRESHOLDS)
    if gpu['source_checkpoint_epoch'] != int(inputs['best_epoch']['epoch']):
        raise RuntimeError('Checkpoint epoch does not match lowest validation combined-loss epoch')
    results, winners, best_common = summarize_counts(gpu['counts'], DEFAULT_THRESHOLDS)
    reference = inputs['best_epoch']['validation_class_metrics']
    check = {}
    for name in CLASSES:
        observed = next(r for r in results if r['threshold']==0.5)['classes'][name]
        baseline = reference[name]
        check[name] = {'recorded_full_validation_iou':baseline['iou'],
                       'new_iou_at_0_5':observed['iou'],
                       'absolute_difference':abs(baseline['iou']-observed['iou']) if observed['iou'] is not None else None}
    complete = (gpu['total_selected']==1005)
    large_delta = complete and any(v['absolute_difference'] is not None and v['absolute_difference']>0.005 for v in check.values())
    report = {'stage':53, 'utc':datetime.now(timezone.utc).isoformat(),
              'status':'COMPLETE_FULL_VALIDATION_STEP51' if complete else 'SUBSET_DIAGNOSTIC_ONLY',
              'scientific_publication_split_approved':False, 'external_test_accessed':False,
              'training_performed':False, 'thresholds_selected_using_validation':True, 'checkpoint_selection':'MINIMUM_STEP51_VALIDATION_COMBINED_LOSS',
              'warnings':['Louisiana validation is geographically blocked but acquisition independence is not established.',
                          'Benchmark nonflood status is not independently verified negative.',
                          'Threshold optima are validation-optimized estimates and NOT independent generalization results.',
                          'Class-specific thresholds can yield contradictory multilabel channels; inspect overlapping predictions before downstream use.',
                          'Germany external test was neither loaded nor used in threshold selection.'],
              'inputs':{'step51_report':str(inputs['step51_report']),
                        'best_checkpoint':str(inputs['checkpoint']),
                        'best_checkpoint_sha256':inputs['checkpoint_sha256'],
                        'validation_manifest':str(inputs['manifest']),
                        'validation_manifest_sha256':inputs['manifest_sha256'],
                        'step51_best_epoch':int(inputs['best_epoch']['epoch'])},
              'scan':{k:v for k,v in gpu.items() if k!='counts'},
              'thresholds':list(DEFAULT_THRESHOLDS),
              'results':results, 'per_class_best_on_validation':winners,
              'best_shared_threshold_on_validation':best_common,
              'crosscheck_0_5_vs_step51_epoch':check,
              'crosscheck_flag': 'REVIEW_DIFFERENCES' if large_delta else ('OK' if complete else 'NOT_APPLICABLE_SUBSET'),
              'elapsed_seconds':round(time.time()-start,2)}
    report_path = args.output_dir/'step53_report.json'
    write_json_atomic(report_path,report)
    csv_path = args.output_dir/'step53_threshold_metrics.csv'
    with open(csv_path,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=['threshold','class','tp','fp','fn','tn','iou','dice','precision','recall','actual_positive_fraction','predicted_positive_fraction'])
        writer.writeheader()
        for row in results:
            for name, data in row['classes'].items():
                writer.writerow({'threshold':row['threshold'], 'class':name, **data})
    print('Status:', report['status'])
    print('Model checkpoint epoch:', gpu['source_checkpoint_epoch'])
    print('Selected tiles:', gpu['total_selected'], '| scanned:', gpu['used'], '| skipped:', gpu['skipped'])
    print('Best shared validation threshold:', best_common)
    for name, item in winners.items():
        print(name, 'best threshold:', None if item is None else item['threshold'],
              'IoU:', None if item is None else round(item['iou'], 4))
    if large_delta:
        print('WARNING: Step51 vs Step53 full-validation IoU mismatch; inspect crosscheck before decisions!')
    print('External Germany test accessed: NO')
    print('Report:', report_path)
    print('Table:', csv_path)
    return 0 if not large_delta else 2


if __name__ == '__main__':
    sys.exit(main())
