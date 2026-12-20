#!/usr/bin/env python3
"""Step 51: class-balanced BCE + foreground Soft Dice controlled exploratory training.

NO German external-test file or manifest is opened. This is geographically blocked
and potentially same-acquisition validation, NOT publication-grade independent testing.
Targets are four benchmark-style binary channels; missing flooded status is mapped
by benchmark convention, NOT independently verified non-flooded ground truth.

Requirements: numpy, torch, timm and step42_pretrained_512_gpu_test.py alongside this script.

Preflight only (no GPU or tile reads):
    python step51_balanced_dice_train.py

Explicit exploratory training:
    python step51_balanced_dice_train.py --train --epochs 30 --batch-size 1 --accum 4

Safe short validation of workflow:
    python step51_balanced_dice_train.py --train --epochs 1 --max-train-tiles 24 --max-val-tiles 12

Resume an interrupted same-configuration experiment:
    python step51_balanced_dice_train.py --train --resume --epochs 30
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path(r'E:\Flood_AI\results')
CHANNELS = ['benchmark_nonflood_building','benchmark_flood_building',
            'benchmark_nonflood_road','benchmark_flood_road']


def csv_rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)


def positive_int(s):
    x = int(s)
    if x < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return x


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--dice-weight', type=float, default=1.0, help='weight of foreground Soft Dice relative to weighted BCE')
    p.add_argument('--max-pos-weight', type=float, default=10.0, help='cap on training-only sqrt negative/positive class weighting')
    p.add_argument('--protocol-dir', type=Path, default=DEFAULT_ROOT/'spacenet8_step47_protocol_lock')
    p.add_argument('--output-dir', type=Path, default=DEFAULT_ROOT/'spacenet8_step51_balanced_dice')
    p.add_argument('--train', action='store_true', help='EXPLICITLY start exploratory training; default is preflight only')
    p.add_argument('--resume', action='store_true', help='Restore LAST checkpoint from this output directory')
    p.add_argument('--epochs', type=positive_int, default=30)
    p.add_argument('--batch-size', type=positive_int, default=1)
    p.add_argument('--accum', type=positive_int, default=4, help='Optimizer update every N batches')
    p.add_argument('--patience', type=positive_int, default=8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--amp', choices=['fp16','off'], default='fp16')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-train-tiles', type=int, default=0, help='0=all; positive limit for engineering checks')
    p.add_argument('--max-val-tiles', type=int, default=0, help='0=all; positive limit for engineering checks')
    p.add_argument('--num-workers', type=int, default=0, help='0 is most reliable on Windows')
    p.add_argument('--clip-grad', type=float, default=1.0)
    p.add_argument('--max-empty-fraction', type=float, default=0.95, help='Abort if most training batches lack valid supervised pixels')
    a = p.parse_args(argv)
    if a.dice_weight < 0 or a.max_pos_weight < 1 or a.lr <= 0 or a.weight_decay < 0 or a.max_train_tiles < 0 or a.max_val_tiles < 0 or a.num_workers < 0 or a.clip_grad <= 0 or not 0 <= a.max_empty_fraction <= 1:
        p.error('invalid numeric argument')
    if a.resume and not a.train:
        p.error('--resume requires --train')
    return a


def verified_manifests(protocol_dir):
    """Refuse to train when the manifest hashes diverge from Step47 lock.

    Deliberately never loads step47_external_test_tiles.csv or German pixels.
    """
    report_path = protocol_dir/'step47_protocol_report.json'
    j = json_read(report_path)
    if j.get('status') != 'PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED':
        raise RuntimeError('Step47 protocol lock status is not valid')
    if j.get('scientific_publication_split_approved') is not False:
        raise RuntimeError('Unexpected protocol approval flag; manual review required')
    if j.get('tile_counts', {}).get('development_train_candidate') != 2676 or j.get('tile_counts', {}).get('development_validation_candidate') != 1005:
        raise RuntimeError('Step47 counts changed unexpectedly')
    expected_hash = j.get('output_sha256', {})
    paths = {'train':protocol_dir/'step47_train_tiles.csv',
             'validation':protocol_dir/'step47_validation_tiles.csv'}
    result = {}
    for split, path in paths.items():
        actual_hash = sha256(path)
        if actual_hash != expected_hash.get(path.name):
            raise RuntimeError(f'{split} CSV SHA-256 differs from Step47 lock: {path}')
        rows = csv_rows(path)
        if len(rows) != (2676 if split=='train' else 1005):
            raise RuntimeError(f'Unexpected row count in {path}')
        needed = {'tile_path', 'region', 'source_label', 'protocol_role'}
        if not rows or not needed.issubset(rows[0]):
            raise RuntimeError(f'Missing columns in {path}: {needed}')
        keys = set()
        for r in rows:
            if r['region'] != 'Louisiana_East' or r['protocol_role'] != split:
                raise RuntimeError(f'Non-Louisiana or wrong role row in {path}: {r}')
            if not r['tile_path'].lower().endswith('.npz'):
                raise RuntimeError('Unexpected tile filename extension')
            keys.add((r['region'],r['source_label']))
        result[split] = {'path':path, 'rows':rows, 'source_keys':keys, 'sha256':actual_hash}
    if result['train']['source_keys'] & result['validation']['source_keys']:
        raise RuntimeError('Source-level train-validation overlap')
    if len(result['train']['source_keys']) != 482 or len(result['validation']['source_keys']) != 113:
        raise RuntimeError('Unexpected unique source counts')
    return result


def make_subset_csv(rows, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose_rows(rows, limit, seed):
    if limit == 0 or limit >= len(rows):
        return rows
    # Group-aware tile sampling, with repeatable source diversity.
    groups = {}
    for row in rows:
        groups.setdefault((row['region'],row['source_label']),[]).append(row)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    out = []
    while len(out) < limit:
        added = False
        for k in keys:
            if groups[k] and len(out) < limit:
                out.append(groups[k].pop())
                added = True
        if not added:
            break
    return out


def training_only_weights(train_rows, max_pos_weight):
    """Estimate capped class weights from locked TRAIN tile manifest only.

    Use the ENTIRE locked 2,676-tile training partition, never a tiny engineering
    subset, to avoid zero-positive rare classes in the subset. All four positive
    counts are from the Step38 benchmark mask manifest. Denominator
    uses each original tile's actual unpadded HxW. Ambiguous pixels are not tabulated
    in the CSV; approximate weights are a declared fixed training heuristic, while
    actual losses always apply the exact NPZ valid/ambiguous mask.
    """
    import math
    fields=['baseline_nonflood_building','baseline_flood_building',
            'baseline_nonflood_road','baseline_flood_road']
    positive=[0]*4
    n_pixels=0
    for row in train_rows:
        n_pixels += int(row['source_h'])*int(row['source_w'])
        for k,key in enumerate(fields):
            positive[k] += int(row[key])
    if n_pixels <= 0:
        raise RuntimeError('Locked training manifest has no valid source pixels')
    if any(x <= 0 for x in positive):
        absent = [key for key, count in zip(fields, positive) if count <= 0]
        raise RuntimeError('Locked FULL training manifest lacks positive pixels for these channels: ' + ', '.join(absent))
    weights=[min(float(max_pos_weight),max(1.0,math.sqrt(max(0,n_pixels-x)/x))) for x in positive]
    return weights, {'unpadded_pixels_in_training_tiles':n_pixels,
                     'positive_counts_training_only':dict(zip(fields,positive)),
                     'approximate_pos_weights':dict(zip(fields,weights)),
                     'note':'Weights are train-only manifest-derived heuristics; overlap/ambiguous pixels are masked precisely in loss.'}


def balanced_bce_and_dice(logits, y, valid, F, pos_weight, dice_weight):
    import torch
    """Exact validity masked loss; Dice only scored on channels present in a batch."""
    z=logits.float()
    mask=valid.float()
    if float(mask.sum().detach()) <= 0:
        raise RuntimeError('No valid pixels in batch')
    weights=pos_weight.to(device=z.device, dtype=z.dtype).view(1,-1,1,1)
    bce_map=F.binary_cross_entropy_with_logits(z,y.float(),reduction='none')
    weighted_map=bce_map * (1.0 + y.float()*(weights-1.0))
    bce=(weighted_map*mask).sum()/(mask.sum()*z.shape[1])
    probs=torch.sigmoid(z)*mask
    target=y.float()*mask
    dims=(0,2,3)
    gt=target.sum(dim=dims)
    active=gt>0
    if bool(active.any()):
        intersection=(probs*target).sum(dim=dims)
        pred=probs.sum(dim=dims)
        # smooth=1 avoids undefined empty unions and stabilizes tiny positive masks.
        dice=(1.0-(2.0*intersection[active]+1.0)/(pred[active]+gt[active]+1.0)).mean()
    else:
        dice=z.sum()*0.0
    loss=bce+dice_weight*dice
    return loss,bce.detach(),dice.detach(),int(active.sum().item())

def sum_counts(logits, y, valid, totals):
    """Multilabel benchmark IoU/Dice at fixed 0.5 threshold, within valid unambiguous pixels."""
    import torch
    with torch.no_grad():
        pred = (logits.float() >= 0).to(torch.int64)
        truth = (y > 0.5).to(torch.int64)
        v = (valid > 0.5).expand_as(y)
        axes = (0, 2, 3)
        totals['tp'] += ((pred == 1) & (truth == 1) & v).sum(axes).cpu().numpy()
        totals['fp'] += ((pred == 1) & (truth == 0) & v).sum(axes).cpu().numpy()
        totals['fn'] += ((pred == 0) & (truth == 1) & v).sum(axes).cpu().numpy()


def metrics_from_counts(totals):
    data = {}
    for i,name in enumerate(CHANNELS):
        tp,fp,fn = (int(totals[k][i]) for k in ('tp','fp','fn'))
        # Undefined (rather than perfect) if union is zero.
        union = tp+fp+fn
        data[name] = {'tp':tp, 'fp':fp, 'fn':fn,
                      'iou':round(tp/union, 6) if union else None,
                      'dice':round(2*tp/(2*tp+fp+fn), 6) if union else None}
    defined = [v['iou'] for v in data.values() if v['iou'] is not None]
    return data, round(sum(defined)/len(defined), 6) if defined else None


def main(argv=None):
    args = parse_args(argv)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    report = {'stage':51, 'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'mode':'CONTROLLED_CLASS_BALANCED_BCE_PLUS_SOFT_DICE' if args.train else 'PREFLIGHT_ONLY',
        'status':'FAIL', 'scientific_publication_split_approved':False, 'changed_factor':'loss_only',
        'external_test_loaded':False,
        'warnings':['Louisiana validation is geographically blocked but acquisition independence is unverified.',
                    'Benchmark-style null-to-nonflood labels are not verified negatives.',
                    'Germany must not be accessed before model, threshold and protocol are frozen.',
                    'Metrics here are exploratory benchmark-convention metrics, not independent generalization evidence.'],
        'errors':[], 'history':[]}
    try:
        partitions = verified_manifests(args.protocol_dir)
        report['lock_hashes'] = {s:v['sha256'] for s,v in partitions.items()}
        report['train_tiles_locked'] = len(partitions['train']['rows'])
        report['validation_tiles_locked'] = len(partitions['validation']['rows'])
        report['train_sources_locked'] = len(partitions['train']['source_keys'])
        report['validation_sources_locked'] = len(partitions['validation']['source_keys'])
        if not args.train:
            report['status'] = 'PREFLIGHT_PASS'
            print('Step51 preflight PASS: train 2676 tiles / 482 sources; validation 1005 tiles / 113 sources')
            print('Germany external test was not opened. To train add --train.')
            return 0
        import numpy as np
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader
        from step42_pretrained_512_gpu_test import SpaceNetTiles, SiameseSwin512
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; full training requires GPU')
        torch.backends.cudnn.benchmark = False
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        train_rows = choose_rows(partitions['train']['rows'],args.max_train_tiles,args.seed)
        val_rows = choose_rows(partitions['validation']['rows'],args.max_val_tiles,args.seed+1)
        train_csv = output/'selected_train_tiles.csv'
        val_csv = output/'selected_validation_tiles.csv'
        make_subset_csv(train_rows,train_csv)
        make_subset_csv(val_rows,val_csv)
        report.update(train_tiles_used=len(train_rows),validation_tiles_used=len(val_rows),
                      epochs_requested=args.epochs,batch_size=args.batch_size,
                      accumulation_steps=args.accum,amp=args.amp,seed=args.seed,
                      training_subset_limited=args.max_train_tiles>0,
                      validation_subset_limited=args.max_val_tiles>0,
                      gpu_name=torch.cuda.get_device_name(0))
        # Derive class weights from ALL locked TRAIN rows, even when a small
        # development subset is selected. A 24-tile subset can legitimately
        # contain zero pixels for a rare class; that must not make the
        # engineering run fail or change the experiment's class weights.
        weights, weight_audit = training_only_weights(partitions['train']['rows'],args.max_pos_weight)
        weight_audit['weight_source'] = 'ALL_2676_LOCKED_LOUISIANA_TRAIN_TILES'
        weight_audit['selected_training_tiles'] = len(train_rows)
        pos_weight = torch.tensor(weights,dtype=torch.float32,device='cuda')
        report['training_only_class_weight_audit']=weight_audit
        report['dice_weight']=args.dice_weight
        report['max_pos_weight']=args.max_pos_weight
        print('Training-derived positive weights:',weights,flush=True)
        train_ds = SpaceNetTiles(str(train_csv),0)
        val_ds = SpaceNetTiles(str(val_csv),0)
        g = torch.Generator()
        g.manual_seed(args.seed)
        train_dl = DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,
              generator=g,num_workers=args.num_workers,pin_memory=True)
        val_dl = DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,
              num_workers=args.num_workers,pin_memory=True)
        last_path = output/'last_step51_checkpoint.pt'
        best_path = output/'best_step51_checkpoint.pt'
        if args.resume and not last_path.is_file():
            raise FileNotFoundError(f'--resume requested but checkpoint missing: {last_path}')
        # Resume model does not need to re-download pretrained weights.
        model = SiameseSwin512(pretrained=not args.resume).cuda()
        optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
        amp_enabled = args.amp=='fp16'
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        start_epoch, best_loss, stale = 1, float('inf'), 0
        history = []
        signature = {'train_sha256':partitions['train']['sha256'],
                     'validation_sha256':partitions['validation']['sha256'],
                     'selection_train_sha256':sha256(train_csv),
                     'selection_val_sha256':sha256(val_csv),
                     'batch_size':args.batch_size,'accum':args.accum,'lr':args.lr,
                     'weight_decay':args.weight_decay,'amp':args.amp,'seed':args.seed,
                     'epochs':args.epochs,'dice_weight':args.dice_weight,'max_pos_weight':args.max_pos_weight,
                     'loss':'TRAIN_ONLY_CLASS_BALANCED_BCE_PLUS_FOREGROUND_SOFT_DICE_V1'}
        if args.resume:
            ckpt = torch.load(last_path,map_location='cpu',weights_only=False)
            if ckpt.get('signature') != signature:
                raise RuntimeError('Resume configuration or tile CSV hashes differ from checkpoint. Refusing to resume.')
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            scaler.load_state_dict(ckpt['scaler'])
            start_epoch = int(ckpt['epoch'])+1
            best_loss, stale = float(ckpt['best_val_loss']),int(ckpt['stale'])
            history = list(ckpt['history'])
            g.set_state(ckpt['loader_rng'])
            random.setstate(ckpt['python_rng'])
            np.random.set_state(ckpt['numpy_rng'])
            torch.set_rng_state(ckpt['torch_rng'])
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
            print(f'Resumed from completed epoch {start_epoch-1}.')
        report['pretrained_initialized'] = not args.resume
        report['resume'] = args.resume
        torch.cuda.reset_peak_memory_stats()
        if start_epoch > args.epochs:
            print('Checkpoint already at requested total epochs; nothing to train.')
            report['status']='TRAINING_COMPLETE_NO_NEW_EPOCHS'
            report['history']=history
            return 0
        for epoch in range(start_epoch,args.epochs+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss_numerator, train_valid_total = 0.0, 0.0
            train_bce_sum,train_dice_sum=0.0,0.0
            num_batches = len(train_dl)
            skipped_train_batches = 0
            usable_train_batches = 0
            optimizer_steps = 0
            pending_valid_pixels = 0.0
            pending_batches = 0
            # Weight each batch contribution by valid pixel count. Empty tiles
            # never produce gradients, and a final partial accumulation window
            # is normalized by its own valid-pixel total.
            def finish_accumulation():
                nonlocal pending_valid_pixels, pending_batches, optimizer_steps
                if pending_batches == 0:
                    return
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(pending_valid_pixels)
                torch.nn.utils.clip_grad_norm_(model.parameters(),args.clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                pending_valid_pixels = 0.0
                pending_batches = 0
            for idx,(pre,post,y,valid) in enumerate(train_dl):
                # Check the actual valid/ambiguous mask BEFORE invoking Swin.
                # This also avoids wasting GPU compute on fully padded tiles.
                nvalid = float(valid.sum().item())
                if nvalid <= 0:
                    skipped_train_batches += 1
                    continue
                pre,post,y,valid = (t.cuda(non_blocking=True) for t in (pre,post,y,valid))
                with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp_enabled):
                    logits = model(pre,post)
                    loss,bce_term,dice_term,active_classes = balanced_bce_and_dice(logits,y,valid,F,pos_weight,args.dice_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                # Each channel has the same spatial validity mask, so weighting
                # the mean loss by nvalid yields a correct pixel-weighted mean.
                scaler.scale(loss*nvalid).backward()
                pending_valid_pixels += nvalid
                pending_batches += 1
                usable_train_batches += 1
                train_loss_numerator += float(loss.detach().item())*nvalid
                train_bce_sum += float(bce_term.item())*nvalid
                train_dice_sum += float(dice_term.item())*nvalid
                train_valid_total += nvalid
                if pending_batches == args.accum:
                    finish_accumulation()
                if (idx+1)%100==0 or idx+1==num_batches:
                    print(f'Epoch {epoch}/{args.epochs}: scanned {idx+1}/{num_batches}, '
                          f'usable={usable_train_batches}, empty={skipped_train_batches}',flush=True)
            finish_accumulation()
            if usable_train_batches == 0:
                raise RuntimeError('Every training batch is fully masked: check NPZ valid and ambiguous arrays')
            if skipped_train_batches / num_batches > args.max_empty_fraction:
                raise RuntimeError(f'Excessive empty supervision: {skipped_train_batches}/{num_batches} training batches; inspect tile masks')
            model.eval()
            val_loss_numerator, val_valid_total = 0.0, 0.0
            val_bce_sum,val_dice_sum=0.0,0.0
            totals = {k:np.zeros(4,dtype=np.int64) for k in ('tp','fp','fn')}
            skipped_val_batches = 0
            usable_val_batches = 0
            with torch.inference_mode():
                for pre,post,y,valid in val_dl:
                    if float(valid.sum().item()) <= 0:
                        skipped_val_batches += 1
                        continue
                    usable_val_batches += 1
                    pre,post,y,valid = (t.cuda(non_blocking=True) for t in (pre,post,y,valid))
                    with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp_enabled):
                        logits = model(pre,post)
                        loss,bce_term,dice_term,active_classes = balanced_bce_and_dice(logits,y,valid,F,pos_weight,args.dice_weight)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite validation loss')
                    nvalid = float(valid.sum().item())
                    val_loss_numerator += float(loss.item())*nvalid
                    val_bce_sum += float(bce_term.item())*nvalid
                    val_dice_sum += float(dice_term.item())*nvalid
                    val_valid_total += nvalid
                    sum_counts(logits,y,valid,totals)
            if not train_valid_total or not val_valid_total:
                raise RuntimeError('No usable supervised pixels in training or validation. Check mask generation.')
            train_loss=train_loss_numerator/train_valid_total
            val_loss=val_loss_numerator/val_valid_total
            class_metrics,macro_iou=metrics_from_counts(totals)
            scheduler.step()
            improved=val_loss<best_loss-1e-6
            if improved:
                best_loss=val_loss
                stale=0
            else:
                stale+=1
            record={'epoch':epoch,'train_combined_loss':round(train_loss,6),
                    'validation_combined_loss':round(val_loss,6),
                    'train_weighted_bce':round(train_bce_sum/train_valid_total,6),
                    'train_foreground_soft_dice_loss':round(train_dice_sum/train_valid_total,6),
                    'validation_weighted_bce':round(val_bce_sum/val_valid_total,6),
                    'validation_foreground_soft_dice_loss':round(val_dice_sum/val_valid_total,6),'validation_macro_iou':macro_iou,
                    'validation_class_metrics':class_metrics,'lr':optimizer.param_groups[0]['lr'],
                    'best_checkpoint_updated':improved,
                    'training_batches_usable':usable_train_batches,
                    'training_batches_skipped_no_valid':skipped_train_batches,
                    'validation_batches_usable':usable_val_batches,
                    'validation_batches_skipped_no_valid':skipped_val_batches,
                    'optimizer_steps':optimizer_steps}
            history.append(record)
            checkpoint = {
                'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                'best_val_loss':best_loss,'stale':stale,'history':history,
                'signature':signature,'engineering_only':False,'controlled_loss_experiment':True,
                'scientific_publication_split_approved':False,
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'loader_rng':g.get_state()}
            def save_checkpoint(path):
                tmp=path.with_name(path.name+'.tmp')
                torch.save(checkpoint,tmp)
                os.replace(tmp,path)
            save_checkpoint(last_path)
            if improved:
                save_checkpoint(best_path)
            report['history']=history
            report['best_val_loss']=round(best_loss,6)
            report['peak_gpu_allocated_gb']=round(torch.cuda.max_memory_allocated()/1024**3,3)
            report['status']='TRAINING_IN_PROGRESS'
            atomic_json(output/'step51_report.json',report)
            print(f'Epoch {epoch}: train balancedBCE+Dice={train_loss:.6f}, val balancedBCE+Dice={val_loss:.6f}, '
                  f'val benchmark macro IoU={macro_iou}, best={improved}; '
                  f'empty train={skipped_train_batches}, empty val={skipped_val_batches}',flush=True)
            if stale>=args.patience:
                print(f'Early stopping: no validation loss improvement for {stale} epochs.',flush=True)
                break
        report['completed_epochs']=len(history)
        report['status']='PASS_EXPLORATORY_ONLY'
        return 0
    except Exception as e:
        report['errors'].append(f'{type(e).__name__}: {e}')
        traceback.print_exc()
        return 1
    finally:
        report['elapsed_seconds']=round(time.time()-start_time,2)
        atomic_json(output/'step51_report.json',report)
        print(f"Status: {report['status']} | report: {output/'step51_report.json'}",flush=True)


if __name__=='__main__':
    sys.exit(main())
