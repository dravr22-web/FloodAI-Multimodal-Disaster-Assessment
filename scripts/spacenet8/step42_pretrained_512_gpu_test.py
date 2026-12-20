#!/usr/bin/env python3
"""Step 42: 512x512 pretrained shared-weight Siamese Swin-T GPU readiness.

One or more optimizer updates on REAL Step38 tiles as an engineering-only test.
Not a scientific model evaluation; geographic split and final labels remain unapproved.

Example:
  python step42_pretrained_512_gpu_test.py --steps 1 --batch-size 1 --amp fp16
  python step42_pretrained_512_gpu_test.py --steps 1 --batch-size 1 --amp off
  python step42_pretrained_512_gpu_test.py --steps 1 --no-pretrained

Pretrained=True attempts an internet download if weights are not cached.
Use --no-pretrained only to debug architecture, never to claim pretrained testing.
"""
import argparse
import csv
import json
import os
import platform
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import timm
except ImportError as exc:
    raise SystemExit('Missing timm. Run: python -m pip install timm') from exc

MODEL = 'swin_tiny_patch4_window7_224'


class SpaceNetTiles(Dataset):
    def __init__(self, manifest: str, max_tiles: int):
        with open(manifest, newline='', encoding='utf-8-sig') as fd:
            rows = list(csv.DictReader(fd))
        if not rows or 'tile_path' not in rows[0]:
            raise ValueError('Step38 CSV missing rows or tile_path column')
        self.rows = rows[:max_tiles] if max_tiles else rows
        if not self.rows:
            raise ValueError('No tile rows')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path = Path(self.rows[idx]['tile_path'])
        with np.load(path, allow_pickle=False) as z:
            keys = ('image_pre', 'image_post', 'baseline_4ch', 'ambiguous', 'valid')
            if not all(k in z for k in keys):
                raise ValueError(f'{path}: missing NPZ keys, require {keys}')
            pre, post, mask, ambiguous, valid = (z[k].copy() for k in keys)
        if pre.shape != (3, 512, 512) or post.shape != pre.shape:
            raise ValueError(f'{path}: RGB shapes {pre.shape}, {post.shape}')
        if mask.shape != (4, 512, 512) or ambiguous.shape != (512, 512) or valid.shape != (512, 512):
            raise ValueError(f'{path}: mask shapes {mask.shape}, {ambiguous.shape}, {valid.shape}')
        if pre.dtype.kind != 'u' or post.dtype.kind != 'u':
            raise ValueError(f'{path}: expected unsigned integer RGB tiles')
        if not np.isin(mask, [0, 1]).all():
            raise ValueError(f'{path}: baseline_4ch must be binary')
        a = torch.from_numpy(pre.astype(np.float32) / float(np.iinfo(pre.dtype).max))
        b = torch.from_numpy(post.astype(np.float32) / float(np.iinfo(post.dtype).max))
        y = torch.from_numpy(mask.astype(np.float32))
        v = torch.from_numpy(((valid > 0) & (ambiguous == 0)).astype(np.float32))[None]
        return a, b, y, v


def nchw(tensor, channels):
    if tensor.ndim != 4:
        raise ValueError(f'Expected 4D encoder features, received {tuple(tensor.shape)}')
    if tensor.shape[1] == channels:
        return tensor
    if tensor.shape[-1] == channels:
        return tensor.permute(0, 3, 1, 2).contiguous()
    raise ValueError(f'Unrecognized Swin feature layout {tuple(tensor.shape)} (C={channels})')


class SiameseSwin512(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # img_size is essential: Swin-T's fixed input-size layer construction
        # otherwise expects 224x224, even if tensors are later 512x512.
        self.encoder = timm.create_model(
            MODEL, pretrained=pretrained, features_only=True,
            out_indices=(1, 2, 3), img_size=512,
        )
        self.channels = self.encoder.feature_info.channels()
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(2 * c, 64, kernel_size=1, bias=False),
                          nn.GroupNorm(8, 64), nn.GELU())
            for c in self.channels
        ])
        self.head = nn.Sequential(
            nn.Conv2d(64 * len(self.channels), 96, kernel_size=3, padding=1),
            nn.GELU(), nn.Conv2d(96, 4, kernel_size=1)
        )

    def forward(self, pre, post):
        a = self.encoder(pre)
        b = self.encoder(post)
        target = (pre.shape[-2] // 4, pre.shape[-1] // 4)
        features = []
        for x, y, c, proj in zip(a, b, self.channels, self.proj):
            x, y = nchw(x, c), nchw(y, c)
            fused = proj(torch.cat((y, torch.abs(y - x)), dim=1))
            features.append(F.interpolate(fused, size=target, mode='bilinear', align_corners=False))
        logits = self.head(torch.cat(features, dim=1))
        return F.interpolate(logits, size=pre.shape[-2:], mode='bilinear', align_corners=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--manifest', default=r'E:\Flood_AI\results\spacenet8_step38_tiles\step38_tile_manifest.csv')
    ap.add_argument('--output-dir', default=r'E:\Flood_AI\results\spacenet8_step42_gpu')
    ap.add_argument('--steps', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--max-tiles', type=int, default=4)
    ap.add_argument('--amp', choices=['fp16', 'off'], default='fp16')
    ap.add_argument('--no-pretrained', action='store_true', help='Architecture-only fallback if weights cannot download')
    ap.add_argument('--save-checkpoint', action='store_true', help='Save engineering-only checkpoint (large file)')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.max_tiles < 0:
        ap.error('--steps, --batch-size must be positive; --max-tiles nonnegative')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / 'step42_report.json'
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device('cuda' if cuda else 'cpu')
    pretrained = not args.no_pretrained
    amp_enabled = cuda and args.amp == 'fp16'
    report = dict(stage=42, mode='PRETRAINED_512_GPU_ENGINEERING_SMOKE_TEST_NOT_SCIENTIFIC_TRAINING',
        utc=datetime.now(timezone.utc).isoformat(), status='FAIL', device=str(device),
        gpu_name=torch.cuda.get_device_name(0) if cuda else None,
        torch=torch.__version__, timm=timm.__version__, python=platform.python_version(),
        model=MODEL, pretrained_requested=pretrained, pretrained_loaded=False,
        input_resolution=[512, 512], batch_size=args.batch_size, amp=args.amp,
        requested_steps=args.steps, successful_steps=0, loss_values=[], parameter_count=None,
        peak_gpu_allocated_gb=None, peak_gpu_reserved_gb=None, elapsed_seconds=None,
        checkpoint_saved=None, errors=[],
        cautions=['No approved train/validation/test split; tile order is not an evaluation protocol.',
                  'Official-convention masks serve only to test numerical execution.',
                  'Missing flood status is not verified non-flooded ground truth.',
                  'This script does not prove residual feature-level pre/post coregistration.'])
    model = optimizer = scaler = None
    started = time.perf_counter()
    try:
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        dataset = SpaceNetTiles(args.manifest, args.max_tiles)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=cuda)
        if not cuda and not args.cpu:
            raise RuntimeError('CUDA not available; use --cpu only for a CPU architecture test')
        # Explicit failure for unavailable pretrained weights. Never silently fall back.
        model = SiameseSwin512(pretrained=pretrained).to(device).train()
        report['pretrained_loaded'] = pretrained
        report['parameter_count'] = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        itr = iter(loader)
        for step in range(args.steps):
            try:
                pre, post, y, valid = next(itr)
            except StopIteration:
                itr = iter(loader)
                pre, post, y, valid = next(itr)
            pre = pre.to(device, non_blocking=cuda)
            post = post.to(device, non_blocking=cuda)
            y = y.to(device, non_blocking=cuda)
            valid = valid.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                output = model(pre, post)
                if output.shape != y.shape:
                    raise RuntimeError(f'Wrong output shape: {tuple(output.shape)} vs {tuple(y.shape)}')
                pixel_loss = F.binary_cross_entropy_with_logits(output.float(), y, reduction='none')
                denominator = valid.sum() * y.shape[1]
                if denominator.item() <= 0:
                    raise RuntimeError('No valid pixels in batch')
                loss = (pixel_loss * valid).sum() / denominator
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if cuda:
                torch.cuda.synchronize()
            report['successful_steps'] += 1
            report['loss_values'].append(round(float(loss.detach().cpu()), 6))
            print(f"Step {step+1}/{args.steps} | loss={loss.item():.6f} | output={tuple(output.shape)}", flush=True)
        if args.save_checkpoint:
            ckpt = output_dir / 'engineering_smoke_checkpoint.pt'
            torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                        'configuration': vars(args), 'engineering_only': True}, ckpt)
            report['checkpoint_saved'] = str(ckpt)
        report['status'] = 'PASS'
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        report['elapsed_seconds'] = round(time.perf_counter() - started, 2)
        if cuda:
            try:
                report['peak_gpu_allocated_gb'] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
                report['peak_gpu_reserved_gb'] = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
            except Exception:
                pass
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f"Status: {report['status']} | steps={report['successful_steps']} | device={device}")
        print('Report:', report_path)
    if report['status'] != 'PASS':
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
