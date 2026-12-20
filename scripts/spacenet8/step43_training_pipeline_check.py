#!/usr/bin/env python3
"""Step 43: gated engineering validation of SpaceNet8 training plumbing.

Requires step42_pretrained_512_gpu_test.py in the same folder and a successful
Step42 512x512 pretrained CUDA report. Runs optimizer updates on a handful of
real Step38 tiles, saves a resumable ENGINEERING checkpoint, and validates
checkpoint reload. NO scientific training or held-out evaluation is performed.
"""
import argparse
import csv
import json
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from step42_pretrained_512_gpu_test import SpaceNetTiles, SiameseSwin512
except ImportError as exc:
    raise SystemExit('Copy step42_pretrained_512_gpu_test.py into the same E:\\Flood_AI folder first.') from exc


def atomically_save_json(obj, path):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    temp.replace(path)


def check_report(path, allow_unverified):
    if not path.exists():
        if not allow_unverified:
            raise RuntimeError(f'Step42 report not found: {path}. Run Step42 and check status=PASS first.')
        return {'unverified': True}
    d = json.loads(path.read_text(encoding='utf-8'))
    required = (d.get('status') == 'PASS' and d.get('device') == 'cuda'
                and d.get('pretrained_loaded') is True
                and d.get('successful_steps', 0) >= 1
                and d.get('input_resolution') == [512, 512])
    if not required and not allow_unverified:
        raise RuntimeError('Step42 report does not confirm a successful pretrained 512x512 CUDA test. '
                           f"status={d.get('status')} pretrained_loaded={d.get('pretrained_loaded')} "
                           f"steps={d.get('successful_steps')} errors={d.get('errors')}")
    return {'status': d.get('status'), 'pretrained_loaded': d.get('pretrained_loaded'),
            'successful_steps': d.get('successful_steps'), 'verified_gate': required}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--manifest', default=r'E:\Flood_AI\results\spacenet8_step38_tiles\step38_tile_manifest.csv')
    p.add_argument('--step42-report', default=r'E:\Flood_AI\results\spacenet8_step42_gpu\step42_report.json')
    p.add_argument('--output-dir', default=r'E:\Flood_AI\results\spacenet8_step43_pipeline')
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--max-tiles', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--amp', choices=['fp16', 'off'], default='fp16')
    p.add_argument('--resume', action='store_true', help='Resume engineering checkpoint if present')
    p.add_argument('--allow-unverified-step42', action='store_true', help='Debug only; disables readiness approval')
    p.add_argument('--no-pretrained', action='store_true', help='Debug-only random encoder; never mark pretrained')
    return p.parse_args()


def main():
    a = parse_args()
    if a.steps < 1 or a.batch_size < 1 or a.max_tiles < a.batch_size:
        raise SystemExit('steps and batch-size must be >= 1; max-tiles must be >= batch-size')
    output = Path(a.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / 'step43_report.json'
    checkpoint_path = output / 'engineering_checkpoint.pt'
    report = {'stage': 43, 'mode': 'ENGINEERING_PIPELINE_CHECK_NOT_SCIENTIFIC_TRAINING',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'FAIL',
              'device': 'cuda' if torch.cuda.is_available() else 'cpu',
              'pretrained_requested': not a.no_pretrained, 'steps_requested': a.steps,
              'steps_completed': 0, 'losses': [], 'checkpoint': None,
              'checkpoint_reload_verified': False, 'errors': [],
              'limitations': ['No scientifically approved geographic train/validation/test partition.',
                              'Uses official-convention labels; null flood status is not a verified negative.',
                              'No experimental performance metrics or test evaluation.',
                              'Model must be separately validated for registration, label semantics and acquisition independence.']}
    start = time.perf_counter()
    try:
        report['step42_gate'] = check_report(Path(a.step42_report), a.allow_unverified_step42)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; Step43 requires GPU')
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.reset_peak_memory_stats()
        ds = SpaceNetTiles(a.manifest, a.max_tiles)
        # Deterministic order to keep this engineering verification reproducible.
        loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0, pin_memory=True)
        if len(loader) == 0:
            raise RuntimeError('No tiles available')
        report['tile_samples'] = len(ds)
        report['model_source'] = 'step42_pretrained_512_gpu_test.SiameseSwin512'
        model = SiameseSwin512(pretrained=not a.no_pretrained).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        amp_enabled = a.amp == 'fp16'
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        offset = 0
        if a.resume:
            if not checkpoint_path.exists():
                raise FileNotFoundError(f'Cannot --resume: {checkpoint_path} missing')
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if ckpt.get('engineering_only') is not True:
                raise RuntimeError('Refusing to resume unknown checkpoint')
            model.load_state_dict(ckpt['model_state'])
            optimizer.load_state_dict(ckpt['optimizer_state'])
            scaler.load_state_dict(ckpt['scaler_state'])
            offset = int(ckpt['completed_steps'])
            report['resumed_from_steps'] = offset
        it = iter(loader)
        for i in range(a.steps):
            try:
                pre, post, target, valid = next(it)
            except StopIteration:
                it = iter(loader)
                pre, post, target, valid = next(it)
            pre, post = pre.cuda(non_blocking=True), post.cuda(non_blocking=True)
            target, valid = target.cuda(non_blocking=True), valid.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp_enabled):
                logits = model(pre, post)
                if logits.shape != target.shape or target.shape[1:] != (4, 512, 512):
                    raise ValueError(f'Unexpected output/target shapes: {logits.shape} {target.shape}')
                per_pixel = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='none')
                denom = valid.sum() * 4
                if denom.item() <= 0:
                    raise ValueError('No unambiguous valid pixels in batch')
                loss = (per_pixel * valid).sum() / denom
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            report['steps_completed'] += 1
            report['losses'].append(float(loss.detach().cpu()))
            print(f"Engineering step {i+1}/{a.steps}: loss={loss.item():.5f}", flush=True)
        checkpoint = {'engineering_only': True, 'model_state': model.state_dict(),
                      'optimizer_state': optimizer.state_dict(), 'scaler_state': scaler.state_dict(),
                      'completed_steps': offset + report['steps_completed'],
                      'config': {'model': 'SiameseSwin512', 'input': 512, 'channels': 4,
                                 'pretrained': not a.no_pretrained, 'lr': a.lr,
                                 'amp': a.amp, 'batch_size': a.batch_size}}
        torch.save(checkpoint, checkpoint_path)
        # Verify checkpoint is readable and has matching parameter structure.
        loaded = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if loaded.get('engineering_only') is not True or loaded['completed_steps'] != checkpoint['completed_steps']:
            raise RuntimeError('Checkpoint reload audit failed')
        for key in model.state_dict().keys():
            if key not in loaded['model_state'] or loaded['model_state'][key].shape != model.state_dict()[key].shape:
                raise RuntimeError(f'Checkpoint parameter mismatch: {key}')
        report['checkpoint_reload_verified'] = True
        report['checkpoint'] = str(checkpoint_path)
        report['status'] = 'PASS'
        if a.allow_unverified_step42 or a.no_pretrained:
            report['status'] = 'PASS_ENGINEERING_ONLY_UNVERIFIED_PRETRAINED_GATE'
    except Exception as e:
        report['errors'].append(f'{type(e).__name__}: {e}')
        traceback.print_exc()
    finally:
        report['elapsed_seconds'] = round(time.perf_counter() - start, 2)
        if torch.cuda.is_available():
            report['peak_allocated_gb'] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            report['peak_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
        atomically_save_json(report, result_path)
        print('Status:', report['status'], '| report:', result_path, flush=True)
    return 0 if report['status'].startswith('PASS') else 1


if __name__ == '__main__':
    sys.exit(main())
