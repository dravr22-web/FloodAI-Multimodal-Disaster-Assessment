#!/usr/bin/env python3
"""Step 40: SpaceNet8 NPZ dataloader and GPU smoke test (NO training).

Reads Step38 tile NPZs, checks array shape, runs tiny 6->4 convolutional
network forward + masked BCE loss for benchmark-style four-channel masks.
The mask is a benchmark convention, not verified real-world flood truth.
Usage: python step40_gpu_smoke_test.py --batch-size 2 --batches 4
"""
import argparse
import csv
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit(f"PyTorch missing from flood_ai: {exc}")


class SpaceNetTiles(Dataset):
    def __init__(self, manifest, max_tiles=0):
        with open(manifest, encoding='utf-8-sig', newline='') as f:
            self.entries = list(csv.DictReader(f))
        if not self.entries:
            raise ValueError('Step38 tile manifest has no entries')
        if max_tiles:
            self.entries = self.entries[:max_tiles]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row = self.entries[index]
        path = Path(row['tile_path'])
        if not path.is_file():
            raise FileNotFoundError(str(path))
        with np.load(path, allow_pickle=False) as z:
            required = ('image_pre', 'image_post', 'baseline_4ch', 'strict_2ch', 'ambiguous', 'valid')
            missing = [k for k in required if k not in z.files]
            if missing:
                raise ValueError(f'{path}: missing keys {missing}')
            pre, post = z['image_pre'], z['image_post']
            target, strict = z['baseline_4ch'], z['strict_2ch']
            valid, ambiguous = z['valid'], z['ambiguous']
        if pre.shape != (3,512,512) or post.shape != (3,512,512):
            raise ValueError(f'{path}: wrong RGB shapes {pre.shape}, {post.shape}')
        if target.shape != (4,512,512) or strict.shape != (2,512,512):
            raise ValueError(f'{path}: wrong mask shapes {target.shape}, {strict.shape}')
        if valid.shape != (512,512) or ambiguous.shape != (512,512):
            raise ValueError(f'{path}: wrong valid/ambiguous shape')
        if not np.isin(target, (0,1)).all() or not np.isin(valid, (0,1)).all():
            raise ValueError(f'{path}: unexpected baseline or valid mask values')
        if not np.isin(strict, (0,1,255)).all():
            raise ValueError(f'{path}: unexpected strict mask values')
        # Normalize 8/16 bit imagery by its numerical bit range; never use
        # per-image min-max normalization, which alters image-change signals.
        if pre.dtype != post.dtype or pre.dtype.kind != 'u':
            raise ValueError(f'{path}: expected matching unsigned integer RGB dtypes; got {pre.dtype}/{post.dtype}')
        scale = float(np.iinfo(pre.dtype).max)
        inputs = np.concatenate([pre.astype(np.float32)/scale,
                                 post.astype(np.float32)/scale], axis=0)
        # Avoid implying zero outside annotated features is a verified negative:
        # benchmark-style multilabel convention, not evidence-grounded class evaluation.
        supervision = (valid.astype(bool) & ~ambiguous.astype(bool)).astype(np.float32)
        return (torch.from_numpy(inputs.copy()),
                torch.from_numpy(target.astype(np.float32)),
                torch.from_numpy(supervision),
                row['region'], row['source_label'])


class TinyForwardOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(16, 4, 1))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', default=r'E:\Flood_AI\results\spacenet8_step38_tiles\step38_tile_manifest.csv')
    ap.add_argument('--output', default=r'E:\Flood_AI\results\spacenet8_step40_gpu\step40_report.json')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--batches', type=int, default=4)
    ap.add_argument('--cpu', action='store_true', help='CPU-only test; GPU recommended')
    ap.add_argument('--max-tiles', type=int, default=0, help='0=all available manifest tiles')
    args = ap.parse_args()
    if args.batch_size < 1 or args.batches < 1 or args.max_tiles < 0:
        ap.error('batch-size and batches must be positive; max-tiles must be nonnegative')
    torch.manual_seed(42)
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device('cuda' if cuda else 'cpu')
    ds = SpaceNetTiles(args.manifest, args.max_tiles)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=cuda)
    model = TinyForwardOnly().to(device).eval()
    report = {
        'mode':'forward_only_smoke_test_NO_TRAINING',
        'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'torch_version':torch.__version__, 'python_version':platform.python_version(),
        'device':str(device), 'cuda_available':torch.cuda.is_available(),
        'gpu_name':torch.cuda.get_device_name(0) if cuda else None,
        'manifest_records':len(ds), 'batch_size':args.batch_size,
        'requested_batches':args.batches,'successful_batches':0,
        'examples_read':0,'regions':{},'last_input_shape':None,
        'last_output_shape':None,'masked_bce_mean':None,
        'supervised_pixels':0,'errors':[],
        'limitations':[
            'Untrained tiny model is used only to test IO, CUDA and forward computation.',
            'Loss is a numerical smoke check and is not a model performance metric.',
            'Benchmark-style flood labels encode the official convention, not verified negative flood evidence.',
            'Geographic split, feature-level coregistration and full manuscript models are not approved by this test.'
        ]
    }
    losses=[]; regions=Counter()
    try:
        with torch.no_grad():
            for k, (x,y,mask,reg,source) in enumerate(loader):
                if k >= args.batches:
                    break
                x=x.to(device, non_blocking=cuda)
                y=y.to(device, non_blocking=cuda)
                mask=mask.to(device, non_blocking=cuda)
                logits=model(x)
                if logits.shape != y.shape:
                    raise ValueError(f'Output {logits.shape} does not match labels {y.shape}')
                pixel_loss=F.binary_cross_entropy_with_logits(logits, y, reduction='none')
                effective=mask[:,None,:,:].expand_as(pixel_loss)
                total=effective.sum()
                if total.item() < 1:
                    raise ValueError('No valid supervision pixels in this batch')
                loss=(pixel_loss*effective).sum()/total
                if not torch.isfinite(loss).item():
                    raise ValueError('Non-finite loss')
                losses.append(float(loss.cpu()))
                report['successful_batches']+=1
                report['examples_read']+=int(x.shape[0])
                report['last_input_shape']=list(x.shape)
                report['last_output_shape']=list(logits.shape)
                report['supervised_pixels']+=int(mask.sum().item())
                regions.update(reg)
                print(f'Batch {k+1}: input={tuple(x.shape)} output={tuple(logits.shape)} '
                      f'masked_BCE={loss.item():.6f}',flush=True)
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    report['regions']=dict(regions)
    report['masked_bce_mean']=sum(losses)/len(losses) if losses else None
    report['status']='PASS' if not report['errors'] and report['successful_batches']==min(args.batches, (len(ds)+args.batch_size-1)//args.batch_size) else 'FAIL'
    output=Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Status:',report['status'],'| batches:',report['successful_batches'],'| device:',device)
    print('Report:',output)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__=='__main__':
    main()
