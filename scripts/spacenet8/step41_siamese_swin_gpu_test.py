#!/usr/bin/env python3
"""Step 41 — shared-weight Siamese Swin-T plus lightweight fusion head.

Checks real Step38 NPZ I/O, CUDA/AMP forward/backward and one optimizer step.
NOT a trained scientific model and NOT benchmark evaluation.

Requirements: Python 3.11, torch, torchvision, timm, numpy.
Usage: python step41_siamese_swin_gpu_test.py --steps 1 --batch-size 1
"""
import argparse
import csv
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import timm
except Exception as e:
    raise SystemExit(f"timm unavailable ({e}). Install with: python -m pip install timm")

MODEL_NAME = 'swin_tiny_patch4_window7_224'


class Tiles(Dataset):
    def __init__(self, manifest, max_tiles=0):
        with open(manifest, encoding='utf-8-sig', newline='') as f:
            self.rows = list(csv.DictReader(f))
        if max_tiles:
            self.rows = self.rows[:max_tiles]
        if not self.rows:
            raise ValueError('Empty Step38 manifest')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        p = Path(row['tile_path'])
        with np.load(p, allow_pickle=False) as z:
            keys = ('image_pre','image_post','baseline_4ch','ambiguous','valid')
            if not all(k in z for k in keys):
                raise ValueError(f'{p}: expected {keys}')
            a,b,y,amb,v = (z[k].copy() for k in keys)
        if a.shape != (3,512,512) or b.shape != a.shape:
            raise ValueError(f'{p}: unexpected RGB shape {a.shape}, {b.shape}')
        if y.shape != (4,512,512) or amb.shape != (512,512) or v.shape != (512,512):
            raise ValueError(f'{p}: unexpected mask shapes {y.shape}, {amb.shape}, {v.shape}')
        if a.dtype != b.dtype or a.dtype.kind != 'u':
            raise ValueError(f'{p}: RGB must have same unsigned integer dtype')
        if not np.isin(y, [0,1]).all():
            raise ValueError(f'{p}: baseline mask is not binary')
        scale = float(np.iinfo(a.dtype).max)
        a = torch.from_numpy(a.astype(np.float32)/scale)
        b = torch.from_numpy(b.astype(np.float32)/scale)
        y = torch.from_numpy(y.astype(np.float32))
        v = torch.from_numpy(((v > 0) & (amb == 0)).astype(np.float32)).unsqueeze(0)
        return a,b,y,v


def to_nchw(feature, channels):
    """timm Swin commonly returns NHWC; normalize defensively."""
    if feature.ndim != 4:
        raise RuntimeError(f'Expected 4D feature map, got {feature.shape}')
    if feature.shape[1] == channels:
        return feature
    if feature.shape[-1] == channels:
        return feature.permute(0,3,1,2).contiguous()
    raise RuntimeError(f'Unexpected feature layout {feature.shape}; channel count {channels}')


class SiameseSwin(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model(MODEL_NAME, pretrained=False, features_only=True, out_indices=(1,2,3))
        channels = self.encoder.feature_info.channels()
        self.channels = list(channels)
        # Multi-scale shared-encoder difference fusion: each scale combines post and |post-pre|.
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(2*c,64,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
            for c in channels
        ])
        self.head = nn.Sequential(nn.Conv2d(64*len(channels),96,3,padding=1),
                                  nn.ReLU(inplace=True),nn.Conv2d(96,4,1))

    def forward(self, pre, post):
        fpre = self.encoder(pre)  # exact same encoder weights for both dates
        fpost = self.encoder(post)
        pyramid=[]
        for i,(a,b,c) in enumerate(zip(fpre,fpost,self.channels)):
            a=to_nchw(a,c); b=to_nchw(b,c)
            feat=self.proj[i](torch.cat((b,torch.abs(b-a)),dim=1))
            pyramid.append(F.interpolate(feat,size=(56,56),mode='bilinear',align_corners=False))
        out=self.head(torch.cat(pyramid,dim=1))
        return F.interpolate(out,size=(224,224),mode='bilinear',align_corners=False)


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--manifest',default=r'E:\Flood_AI\results\spacenet8_step38_tiles\step38_tile_manifest.csv')
    pa.add_argument('--output',default=r'E:\Flood_AI\results\spacenet8_step41_swin\step41_report.json')
    pa.add_argument('--steps',type=int,default=1)
    pa.add_argument('--batch-size',type=int,default=1)
    pa.add_argument('--cpu',action='store_true')
    pa.add_argument('--max-tiles',type=int,default=8)
    args=pa.parse_args()
    if args.steps<1 or args.batch_size<1 or args.max_tiles<0:
        pa.error('steps, batch-size must be positive; max-tiles must be >=0')
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    cuda=torch.cuda.is_available() and not args.cpu
    device=torch.device('cuda' if cuda else 'cpu')
    report={'stage':'41','mode':'GPU_FORWARD_BACKWARD_SMOKE_TEST_NOT_SCIENTIFIC_TRAINING',
            'time_utc':datetime.now(timezone.utc).isoformat(),
            'device':str(device),'gpu_name':torch.cuda.get_device_name(0) if cuda else None,
            'torch':torch.__version__,'timm':timm.__version__,'python':platform.python_version(),
            'encoder':MODEL_NAME,'pretrained':False,'weights_shared':True,
            'input_resolution':[224,224], 'source_tile_resolution':[512,512],
            'batch_size':args.batch_size,'requested_steps':args.steps,'successful_steps':0,
            'losses':[],'parameter_count':None,'cuda_peak_allocated_gb':None,'status':'FAIL',
            'limitations':['No pretrained checkpoint; weights randomly initialized.',
                           'The four-channel official-convention mask is for a numerical pipeline check only.',
                           '224x224 resizing is test-only and not the final 512x512 experimental protocol.',
                           'No approved geographic split or performance metrics; no manuscript claims supported.'],
            'errors':[]}
    try:
        torch.manual_seed(42)
        ds=Tiles(args.manifest,args.max_tiles)
        loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=0,pin_memory=cuda)
        model=SiameseSwin().to(device).train()
        report['parameter_count']=sum(p.numel() for p in model.parameters())
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
        scaler=torch.cuda.amp.GradScaler(enabled=cuda)
        iterator=iter(loader)
        if cuda:torch.cuda.reset_peak_memory_stats()
        for step in range(args.steps):
            try:
                a,b,y,v=next(iterator)
            except StopIteration:
                iterator=iter(loader)
                a,b,y,v=next(iterator)
            a=F.interpolate(a.to(device),size=(224,224),mode='bilinear',align_corners=False)
            b=F.interpolate(b.to(device),size=(224,224),mode='bilinear',align_corners=False)
            y=F.interpolate(y.to(device),size=(224,224),mode='nearest')
            v=F.interpolate(v.to(device),size=(224,224),mode='nearest')
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=cuda):
                logits=model(a,b)
                if logits.shape!=y.shape:raise RuntimeError(f'Logits {logits.shape} != targets {y.shape}')
                pixel_loss=F.binary_cross_entropy_with_logits(logits.float(),y,reduction='none')
                denom=v.sum()*y.shape[1]
                if denom.item()<1:raise RuntimeError('No valid pixels')
                loss=(pixel_loss*v).sum()/denom
            if not torch.isfinite(loss).item():raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            report['successful_steps']+=1
            report['losses'].append(round(float(loss.detach().cpu()),6))
            print(f"Step {step+1}/{args.steps}: loss={loss.item():.6f} shape={tuple(logits.shape)}",flush=True)
        if cuda:report['cuda_peak_allocated_gb']=round(torch.cuda.max_memory_allocated()/1024**3,3)
        report['status']='PASS'
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
        if cuda:
            try:report['cuda_peak_allocated_gb']=round(torch.cuda.max_memory_allocated()/1024**3,3)
            except Exception:pass
    finally:
        out.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('Status:',report['status'],'|',report['successful_steps'],'steps | device:',device)
        print('Report:',out)
    if report['status']!='PASS':sys.exit(1)

if __name__=='__main__':main()
