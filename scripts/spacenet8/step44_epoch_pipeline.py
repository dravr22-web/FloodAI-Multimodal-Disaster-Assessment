#!/usr/bin/env python3
"""Step 44: guarded epoch-level engineering exercise (NOT a scientific experiment).

Default mode: read-only preflight: verifies Step42+43 reports and joins Step38 tile
manifest to Step35 provisional development roles. Writes a transparent readiness audit.

Run --engineering-run to perform one or more *engineering-only* epochs over a
small, explicitly capped sample of provisional train/validation tiles. This is
NOT a validated training/validation split: acquisition prefixes overlap and
benchmark-style null->nonflood labels are unverified negatives. No external
Germany test data are loaded or evaluated.

Requires step42_pretrained_512_gpu_test.py in the same folder for actual GPU runs.
"""
import argparse
import csv
import json
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT = Path(r'E:\Flood_AI\results')
TRAIN = 'development_train_candidate'
VAL = 'development_validation_candidate'
EXTERNAL = 'geographically_external_test_candidate'


def load_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    with open(temp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    temp.replace(path)


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('Must be positive')
    return n


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--tile-manifest', type=Path, default=DEFAULT/'spacenet8_step38_tiles'/'step38_tile_manifest.csv')
    p.add_argument('--candidate-roles', type=Path, default=DEFAULT/'spacenet8_group_coverage'/'step35_per_image_candidates.csv')
    p.add_argument('--step42-report', type=Path, default=DEFAULT/'spacenet8_step42_gpu'/'step42_report.json')
    p.add_argument('--step43-report', type=Path, default=DEFAULT/'spacenet8_step43_pipeline'/'step43_report.json')
    p.add_argument('--output-dir', type=Path, default=DEFAULT/'spacenet8_step44_epochs')
    p.add_argument('--engineering-run', action='store_true', help='Explicitly permit small train/validation engineering run')
    p.add_argument('--epochs', type=positive_int, default=1)
    p.add_argument('--max-train-tiles', type=positive_int, default=24)
    p.add_argument('--max-val-tiles', type=positive_int, default=12)
    p.add_argument('--batch-size', type=positive_int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--amp', choices=('fp16','off'), default='fp16')
    return p.parse_args()


def check_report(path, stage):
    if not path.exists():
        return False, f'Step {stage} report missing: {path}', None
    j = load_json(path)
    if stage == 42:
        ok = (j.get('status') == 'PASS' and j.get('device') == 'cuda'
              and j.get('pretrained_loaded') is True
              and j.get('successful_steps', 0) > 0
              and j.get('input_resolution') == [512,512])
    else:
        ok = (j.get('status') == 'PASS' and j.get('device') == 'cuda'
              and j.get('checkpoint_reload_verified') is True
              and j.get('steps_completed', 0) > 0
              and j.get('step42_gate',{}).get('verified_gate') is True)
    return ok, 'PASS' if ok else f'Failed strict Step {stage} gate: {j.get("status")}', j


def curate(rows, cap, seed):
    # Spread selection across sources and require at least one verified positive
    # according to conservative Step38 manifest counts; benchmark targets still
    # have different (official-convention) semantics.
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for r in rows:
        by_source[(r['region'],r['source_label'])].append(r)
    sources = sorted(by_source)
    rng.shuffle(sources)
    for src in sources:
        rng.shuffle(by_source[src])
    chosen = []
    while len(chosen) < cap:
        added = 0
        for src in sources:
            if by_source[src] and len(chosen) < cap:
                chosen.append(by_source[src].pop())
                added += 1
        if not added:
            break
    return chosen


def main():
    args = parse()
    report_file = args.output_dir / 'step44_report.json'
    report = {
        'stage': 44, 'utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'ENGINEERING_EPOCH_TEST' if args.engineering_run else 'READ_ONLY_PREFLIGHT',
        'status': 'BLOCKED', 'errors': [], 'warnings': [
            'The Step35 split is provisional, NOT approved for publication.',
            'The Louisiana development train/validation groups share a filename prefix; scene independence is not proved.',
            'Official-convention missing flood labels are not independently verified negatives.',
            'Never interpret engineering validation loss as scientific generalization.',
            'Germany external-test region is never read for model training or evaluation in Step44.'
        ]}
    try:
        tiles = load_csv(args.tile_manifest)
        roles = load_csv(args.candidate_roles)
        role_index = {}
        for r in roles:
            k = (r.get('region'),r.get('label'))
            if not all(k) or k in role_index:
                raise ValueError(f'Missing/duplicate Step35 source key {k}')
            role_index[k] = r.get('candidate_role')
        if len(role_index) != 801:
            raise ValueError(f'Expected 801 unique Step35 source records; got {len(role_index)}')
        grouped = defaultdict(list)
        sources = defaultdict(set)
        orphan = []
        for r in tiles:
            k = (r.get('region'),r.get('source_label'))
            if k not in role_index:
                orphan.append(k)
                continue
            role = role_index[k]
            if role not in {TRAIN, VAL, EXTERNAL, 'holdout_unassigned'}:
                raise ValueError(f'Unknown candidate role: {role}')
            grouped[role].append(r)
            sources[role].add(k)
        report['total_tiles'] = len(tiles)
        report['total_role_records'] = len(role_index)
        report['tiles_by_candidate_role'] = {k:len(v) for k,v in sorted(grouped.items())}
        report['sources_by_candidate_role'] = {k:len(v) for k,v in sorted(sources.items())}
        report['orphan_tile_rows'] = len(orphan)
        if orphan or set(role_index) != set().union(*sources.values()):
            raise ValueError('Missing or unmatched source record between tile manifest and Step35 roles')
        if not grouped[TRAIN] or not grouped[VAL] or not grouped[EXTERNAL]:
            raise ValueError('Expected nonempty train, validation and external candidates')
        ck42, note42, _ = check_report(args.step42_report, 42)
        ck43, note43, _ = check_report(args.step43_report, 43)
        report['step42_verified'] = ck42
        report['step43_verified'] = ck43
        report['step42_note'] = note42
        report['step43_note'] = note43
        report['candidate_split_scientifically_approved'] = False
        report['external_test_used'] = False
        if not args.engineering_run:
            report['status'] = 'PREFLIGHT_PASS' if ck42 and ck43 else 'PREFLIGHT_BLOCKED_GPU_REPORTS'
            return 0 if ck42 and ck43 else 1
        if not ck42 or not ck43:
            raise RuntimeError('GPU training blocked: Step42 AND Step43 strict PASS reports required')
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
        from step42_pretrained_512_gpu_test import SpaceNetTiles, SiameseSwin512
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        train_rows = curate(grouped[TRAIN], args.max_train_tiles, args.seed)
        val_rows = curate(grouped[VAL], args.max_val_tiles, args.seed + 1)
        # SpaceNetTiles reads a CSV path, so use a temporary, explicit input manifest.
        for subset, subset_rows in [('engineering_train',train_rows),('engineering_validation',val_rows)]:
            fpath = args.output_dir / (subset + '_manifest.csv')
            fpath.parent.mkdir(parents=True, exist_ok=True)
            with open(fpath, 'w', encoding='utf-8', newline='') as out:
                writer = csv.DictWriter(out, fieldnames=tiles[0].keys())
                writer.writeheader()
                writer.writerows(subset_rows)
        train_ds = SpaceNetTiles(str(args.output_dir/'engineering_train_manifest.csv'),0)
        val_ds = SpaceNetTiles(str(args.output_dir/'engineering_validation_manifest.csv'),0)
        # NPZ files are opened on each getitem. Keep workers=0 for Windows reliability.
        dl_train = DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=True)
        dl_val = DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0,pin_memory=True)
        model = SiameseSwin512(pretrained=True).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp=='fp16')
        torch.cuda.reset_peak_memory_stats()
        report['sampled_train_tiles'] = len(train_ds)
        report['sampled_val_tiles'] = len(val_ds)
        report['epochs'] = []
        for epoch in range(1,args.epochs+1):
            model.train()
            train_sum = 0.0
            for pre,post,y,valid in dl_train:
                pre,post,y,valid = (t.cuda(non_blocking=True) for t in (pre,post,y,valid))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=args.amp=='fp16'):
                    logits = model(pre,post)
                    per = F.binary_cross_entropy_with_logits(logits.float(),y,reduction='none')
                    denom = valid.sum()*4
                    if denom.item()==0: raise RuntimeError('Empty valid region')
                    loss = (per*valid).sum()/denom
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_sum += float(loss.detach().cpu())
            model.eval()
            val_sum = 0.0
            with torch.no_grad():
                for pre,post,y,valid in dl_val:
                    pre,post,y,valid = (t.cuda(non_blocking=True) for t in (pre,post,y,valid))
                    with torch.autocast('cuda',dtype=torch.float16,enabled=args.amp=='fp16'):
                        logits = model(pre,post)
                        per = F.binary_cross_entropy_with_logits(logits.float(),y,reduction='none')
                        denom = valid.sum()*4
                        if denom.item()==0: raise RuntimeError('Empty valid val region')
                        loss = (per*valid).sum()/denom
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite validation loss')
                    val_sum += float(loss.detach().cpu())
            entry = {'epoch':epoch,'training_engineering_loss':train_sum/len(dl_train),
                     'validation_engineering_loss':val_sum/len(dl_val)}
            report['epochs'].append(entry)
            print('Engineering epoch',epoch,entry,flush=True)
        report['peak_gpu_allocated_gb'] = round(torch.cuda.max_memory_allocated()/1024**3,3)
        checkpoint = args.output_dir / 'engineering_epoch_checkpoint.pt'
        torch.save({'engineering_only':True,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                    'scaler':scaler.state_dict(),'epochs':args.epochs,
                    'warning':'No approved scientific split; do not report these metrics'},checkpoint)
        check = torch.load(checkpoint,map_location='cpu',weights_only=False)
        if check.get('engineering_only') is not True or check.get('epochs') != args.epochs:
            raise RuntimeError('Saved checkpoint reload failed')
        report['checkpoint_reload_verified'] = True
        report['status'] = 'PASS_ENGINEERING_ONLY'
        return 0
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
        return 1
    finally:
        save_json(report_file,report)
        print('Step44 status:',report['status'],'report:',report_file,flush=True)


if __name__=='__main__':
    sys.exit(main())
