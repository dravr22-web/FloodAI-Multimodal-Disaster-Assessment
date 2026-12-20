#!/usr/bin/env python3
"""Step 34: diagnose SpaceNet 8 geographic connected groups (NO split creation).

Uses projected quadrilateral raster footprints, rather than axis-aligned bounding boxes.
Tests multiple separation buffers without treating a diagnostic as a valid train/test split.
Requires rasterio, shapely, numpy; operates on the user's existing Step 29 report.

Examples:
  python step34_geographic_diagnostics.py
  python step34_geographic_diagnostics.py --gaps 0,10,25,50,100,200
"""
from __future__ import annotations
import argparse, csv, json, math
from collections import Counter, defaultdict
from pathlib import Path

import rasterio
from rasterio.warp import transform as transform_xy
from shapely.geometry import Polygon
from shapely.strtree import STRtree

DEFAULT_SOURCE = Path(r'E:\Flood_AI\results\spacenet8_mask_audit\step29_report.json')
DEFAULT_OUT = Path(r'E:\Flood_AI\results\spacenet8_geographic_diagnostics')
TARGET_CRS = {'Germany':'EPSG:32632','Louisiana_East':'EPSG:32615'}

class DSU:
    def __init__(self,n): self.parent=list(range(n)); self.size=[1]*n
    def find(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]]
            i=self.parent[i]
        return i
    def union(self,i,j):
        a,b=self.find(i),self.find(j)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a;self.size[a]+=self.size[b]

def footprint(path,region):
    with rasterio.open(path) as src:
        if src.crs is None:raise ValueError('Missing CRS')
        # Pixel-edge corners in source CRS (supports rotation/skew in raster transforms).
        pts=[src.transform * (col,row) for col,row in [(0,0),(src.width,0),(src.width,src.height),(0,src.height)]]
        xs,ys=transform_xy(src.crs,TARGET_CRS[region],[p[0] for p in pts],[p[1] for p in pts])
        poly=Polygon(zip(xs,ys))
        if poly.is_empty or not poly.is_valid or poly.area<=0:raise ValueError('Invalid footprint polygon')
        return poly

def connected(items,gap):
    """Return connected components and edge count; use STRtree candidate acceleration."""
    geoms=[x['poly'] for x in items];d=DSU(len(items));edges=0
    # shapely 1 and 2 differ in STRtree.query return type.
    tree=STRtree(geoms)
    by_id={id(g):i for i,g in enumerate(geoms)}
    for i,g in enumerate(geoms):
        candidates=tree.query(g.buffer(gap+0.001))
        for raw in candidates:
            if isinstance(raw,(int,)) or hasattr(raw,'__index__'):
                j=int(raw)
            else:
                j=by_id.get(id(raw))
                if j is None: # Shapely 1 may return cloned geometry objects
                    j=next((k for k,v in enumerate(geoms) if v.equals(raw)),None)
                if j is None:continue
            if j<=i:continue
            if g.distance(geoms[j]) <= gap + 1e-7:
                edges+=1;d.union(i,j)
    clusters=defaultdict(list)
    for i in range(len(items)):clusters[d.find(i)].append(i)
    result=sorted(clusters.values(),key=lambda x:(-len(x),min(items[j]['label'] for j in x)))
    return result,edges

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--step29-report',type=Path,default=DEFAULT_SOURCE)
    ap.add_argument('--out-dir',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--gaps',default='0,10,25,50,100,200',help='Comma-separated nonnegative gap distances in metres')
    args=ap.parse_args()
    gaps=sorted(set(float(v.strip()) for v in args.gaps.split(',')))
    if not gaps or any(not math.isfinite(v) or v<0 for v in gaps):ap.error('Gaps must be finite and nonnegative')
    if not args.step29_report.is_file():ap.error(f'Step 29 report missing: {args.step29_report}')
    source=json.loads(args.step29_report.read_text(encoding='utf-8'))
    by_region=defaultdict(list);errors=[]
    rows=[x for x in source['records'] if x.get('status')=='ok']
    for r in rows:
        region=r.get('region');path=r.get('post_image');label=r.get('label')
        try:
            if region not in TARGET_CRS or not label or not path:raise ValueError('Missing/unknown region, label, or post image')
            poly=footprint(path,region)
            # Scene prefix is a filename heuristic, NOT verified acquisition identity.
            scene_prefix=Path(path).stem.split('_')[0]
            by_region[region].append({'region':region,'label':label,'path':path,'poly':poly,
                                      'area_sq_m':poly.area,'scene_prefix':scene_prefix})
        except Exception as exc:errors.append({'region':region,'label':label,'error':str(exc)})
    output=[];group_rows=[];scene_rows=[]
    for region,items in sorted(by_region.items()):
        scenes=Counter(x['scene_prefix'] for x in items)
        for key,count in sorted(scenes.items()):scene_rows.append({'region':region,'post_filename_prefix':key,'records':count,'verified_scene_id':'NO'})
        for gap in gaps:
            groups,edges=connected(items,gap)
            lengths=[len(x) for x in groups]
            output.append({'region':region,'gap_meters':gap,'source_records':len(items),'group_count':len(groups),
                           'largest_group':max(lengths,default=0),'second_largest':sorted(lengths,reverse=True)[1] if len(lengths)>1 else 0,
                           'singleton_groups':sum(n==1 for n in lengths),'top_group_sizes':lengths[:12],
                           'share_in_largest_group':round(max(lengths,default=0)/len(items),5),
                           'proximity_edges':edges,
                           'three_nonempty_partitions_possible_by_group_count':len(groups)>=3,
                           'balanced_70_15_15_feasible':'NOT_EVALUATED'})
            for group_index,ids in enumerate(groups):
                for j in ids:
                    group_rows.append({'region':region,'gap_meters':gap,'group_id':f'{region}_g{gap:g}_{group_index:04d}',
                                       'group_size':len(ids),'label':items[j]['label'],
                                       'post_filename_prefix':items[j]['scene_prefix']})
    args.out_dir.mkdir(parents=True,exist_ok=True)
    report={'status':'diagnostic_only_no_split_approved','input_records':len(rows),'valid_footprints':sum(map(len,by_region.values())),
            'errors':errors,'tested_gaps_meters':gaps,'threshold_results':output,
            'warnings':['Polygon footprints are geographic approximations to raster image borders, not a survey of actual pixel content.',
                        'Geographic connected components can form giant groups even at zero gap.',
                        'Post-image filename prefixes are heuristics, NOT confirmed acquisition scene identifiers.',
                        'This script neither assigns partitions nor validates label balance, acquisition independence, or registration.',
                        'If fewer than three groups exist, a three-way geographically isolated split is infeasible under that rule.',
                        'Even with >=3 groups, a balanced split may remain impossible.']}
    (args.out_dir/'step34_diagnostic_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for fname,data,fields in [
        ('step34_groups_by_threshold.csv',group_rows,['region','gap_meters','group_id','group_size','label','post_filename_prefix']),
        ('step34_filename_scene_prefixes.csv',scene_rows,['region','post_filename_prefix','records','verified_scene_id'])]:
        with (args.out_dir/fname).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(data)
    print(f"Valid footprints {report['valid_footprints']}/{len(rows)}; errors={len(errors)}")
    for r in output:print(f"{r['region']} gap={r['gap_meters']:g}m groups={r['group_count']} largest={r['largest_group']}/{r['source_records']}")
    print('Diagnostic only; no train/validation/test manifest created.')
    print('Report:',args.out_dir/'step34_diagnostic_report.json')
    if errors:raise SystemExit(2)

if __name__=='__main__':main()
