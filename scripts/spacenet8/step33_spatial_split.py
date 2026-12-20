#!/usr/bin/env python3
"""Step 33 — conservative spatial train/validation/test split for SpaceNet 8.

Inputs: Step 29 and (optionally) Step 32 audit reports, with raster paths on disk.
No imagery or labels are modified. Use --gap-meters 100 by default to avoid
splitting geographically adjacent source footprints. If connectivity creates a
large component, results explicitly flag infeasible/imbalanced splits.

Usage:
    python step33_spatial_split.py
    python step33_spatial_split.py --gap-meters 0
    python step33_spatial_split.py --step29-report PATH --out-dir PATH
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds

DEFAULT_REPORT = Path(r'E:\Flood_AI\results\spacenet8_mask_audit\step29_report.json')
DEFAULT_STEP32 = Path(r'E:\Flood_AI\results\spacenet8_supervision_eligibility\step32_summary.json')
DEFAULT_OUTPUT = Path(r'E:\Flood_AI\results\spacenet8_spatial_split')
REGION_EPSG = {'Germany': 'EPSG:32632', 'Louisiana_East': 'EPSG:32615'}
PARTITIONS = ('train', 'validation', 'test')

class DSU:
    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b: return
        if self.sz[a] < self.sz[b]: a, b = b, a
        self.p[b] = a
        self.sz[a] += self.sz[b]

def near(a, b, gap):
    # Bounding-box distance in meters. Zero means boxes touch or overlap.
    dx = max(0., a[0]-b[2], b[0]-a[2])
    dy = max(0., a[1]-b[3], b[1]-a[3])
    return math.hypot(dx, dy) <= gap + 1.e-7

def raster_bbox(path, region):
    with rasterio.open(path) as im:
        if im.crs is None:
            raise ValueError('Missing CRS')
        if im.width < 1 or im.height < 1:
            raise ValueError('Invalid size')
        b = transform_bounds(im.crs, REGION_EPSG[region], *im.bounds, densify_pts=21)
        if not all(math.isfinite(v) for v in b):
            raise ValueError('Nonfinite projected bounds')
        return [float(x) for x in b]

def group_region(items, gap):
    ds = DSU(len(items))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if near(items[i]['bbox_m'], items[j]['bbox_m'], gap):
                ds.union(i, j)
    groups = defaultdict(list)
    for idx, r in enumerate(items):
        groups[ds.find(idx)].append(r)
    # deterministic group IDs regardless of union-find root order
    clusters = sorted(groups.values(), key=lambda cl: min(x['label'] for x in cl))
    for gi, cl in enumerate(clusters):
        for r in cl:
            r['group_id'] = f"{r['region']}_group_{gi:04d}"
    return clusters

def assign_groups(clusters, seed_targets):
    """Greedy group-level assignment, no breakup of connected footprints."""
    total = sum(len(g) for g in clusters)
    targets = dict(zip(PARTITIONS, [total * p for p in seed_targets]))
    count = {s: 0 for s in PARTITIONS}
    # largest group first, ties deterministic
    groups_sorted = sorted(clusters, key=lambda g: (-len(g), g[0]['group_id']))
    for grp in groups_sorted:
        n = len(grp)
        choices = sorted(PARTITIONS, key=lambda s: (
            (count[s] + n - targets[s]) ** 2 - (count[s] - targets[s]) ** 2,
            PARTITIONS.index(s)
        ))
        # Discourage filling a target fully while other splits empty, where feasible.
        chosen = choices[0]
        for r in grp:
            r['split'] = chosen
        count[chosen] += n
    return count

def overlap_violation(items, gap):
    violations = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a,b = items[i],items[j]
            if a['split'] != b['split'] and near(a['bbox_m'], b['bbox_m'],gap):
                if len(violations) < 20:
                    violations.append([a['label'], b['label'], a['split'], b['split']])
    return violations

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--step29-report', type=Path, default=DEFAULT_REPORT)
    p.add_argument('--step32-summary', type=Path, default=DEFAULT_STEP32)
    p.add_argument('--out-dir', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--gap-meters', type=float, default=100.0, help='Minimum spacing between splits (default 100 m)')
    p.add_argument('--train-ratio', type=float, default=.70)
    p.add_argument('--validation-ratio', type=float, default=.15)
    p.add_argument('--test-ratio', type=float, default=.15)
    args = p.parse_args()
    ratios = (args.train_ratio, args.validation_ratio, args.test_ratio)
    if args.gap_meters < 0 or any(x <= 0 for x in ratios) or abs(sum(ratios) - 1) > 1e-6:
        p.error('gap must be >=0; positive train/validation/test ratios must sum to 1')
    source = json.loads(args.step29_report.read_text(encoding='utf-8'))
    src_records = [r for r in source['records'] if r.get('status') == 'ok']
    errors = []
    items = []
    seen = set()
    for r in src_records:
        region = r.get('region')
        label = r.get('label')
        path = r.get('post_image')
        if region not in REGION_EPSG or not path or not label:
            errors.append({'region':region,'label':label,'error':'Missing region/label/post_image'})
            continue
        key = (region, label)
        if key in seen:
            errors.append({'region':region,'label':label,'error':'Duplicate region/label'})
            continue
        seen.add(key)
        try:
            bbox = raster_bbox(path, region)
            items.append({'region':region,'label':label,'row':r.get('row'),
                          'post_image':path,'annotation':r.get('annotation',''),
                          'bbox_m':bbox})
        except Exception as exc:
            errors.append({'region':region,'label':label,'error':str(exc)})
    by_region = defaultdict(list)
    for r in items: by_region[r['region']].append(r)
    region_details = {}
    for region in sorted(by_region):
        recs = by_region[region]
        clusters = group_region(recs, args.gap_meters)
        counts = assign_groups(clusters, ratios)
        # exact audit repeats spacing check after assignment
        violations = overlap_violation(recs, args.gap_meters)
        region_details[region] = {
            'records':len(recs), 'groups':len(clusters),
            'largest_group_records': max(map(len,clusters)) if clusters else 0,
            'split_record_counts':counts,
            'split_group_counts':dict(Counter(g[0]['split'] for g in clusters)),
            'split_fractions':{s:round(counts[s]/len(recs),5) for s in PARTITIONS},
            'cross_split_footprint_or_gap_violations':len(violations),
            'example_violations':violations,
            'all_three_splits_nonempty':all(counts[s]>0 for s in PARTITIONS),
            'within_10_percentage_points_of_target':all(abs(counts[s]/len(recs)-ratios[k])<=.10 for k,s in enumerate(PARTITIONS)),
        }
    # Additional stringent full-run checks
    expected = {'Germany':202,'Louisiana_East':599}
    count_ok = all(region_details.get(k,{}).get('records')==n for k,n in expected.items())
    no_leakage = all(v['cross_split_footprint_or_gap_violations']==0 for v in region_details.values())
    nonempty = all(v['all_three_splits_nonempty'] for v in region_details.values())
    balanced = all(v['within_10_percentage_points_of_target'] for v in region_details.values())
    report = {
        'status': 'candidate_only_not_approved',
        'method': 'Connected components of projected image bounding boxes within gap; grouped greedy allocation by region',
        'gap_meters':args.gap_meters,
        'ratios':dict(zip(PARTITIONS,ratios)),
        'source_report':str(args.step29_report),
        'records_in_step29_report':len(src_records),
        'records_with_valid_footprints':len(items),
        'errors':errors,
        'region_details':region_details,
        'full_801_record_check':count_ok,
        'cross_split_spatial_separation_pass':no_leakage,
        'nonempty_three_way_splits_pass':nonempty,
        'coarse_fraction_balance_pass':balanced,
        'candidate_viable':count_ok and not errors and no_leakage and nonempty and balanced,
        'warnings':[
            'Spatial bounding-box grouping is conservative; connected regions can prevent feasible three-way splitting.',
            'Adjacent imagery may share an acquisition scene; acquisition/scene identity leakage has not been audited.',
            'No eligible-label class distribution by split is computed; class coverage audit required.',
            'No claim of verified feature-level coregistration.',
            'Flood-water supervision and negative flood-status labels remain inadequate.'
        ]
    }
    args.out_dir.mkdir(parents=True,exist_ok=True)
    manifest = args.out_dir/'step33_spatial_split_manifest.csv'
    fields = ['region','label','row','post_image','annotation','group_id','split','bbox_xmin_m','bbox_ymin_m','bbox_xmax_m','bbox_ymax_m']
    with manifest.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in sorted(items,key=lambda x:(x['region'],x['label'])):
            b=r['bbox_m']
            w.writerow({**{k:r.get(k,'') for k in fields if not k.startswith('bbox_')},
                        **dict(zip(fields[-4:],b))})
    report_path = args.out_dir/'step33_split_audit.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Valid image footprints:',len(items),'of',len(src_records))
    for region, v in region_details.items():
        print(region, 'groups:',v['groups'],'largest:',v['largest_group_records'],
              'splits:',v['split_record_counts'],'leakage violations:',v['cross_split_footprint_or_gap_violations'])
    print('CANDIDATE VIABLE:',report['candidate_viable'])
    print('Report:',report_path)
    print('Manifest:',manifest)
    if errors or not no_leakage:
        raise SystemExit(2)

if __name__=='__main__':
    main()
