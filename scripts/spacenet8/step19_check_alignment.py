"""Flood_AI Step 19: inspect SpaceNet8 annotation-to-image alignment; no data is modified.
Usage: python step19_check_alignment.py --region Louisiana_East
       python step19_check_alignment.py --region Germany
"""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from PIL import Image

ROOT = Path(r'E:\Flood_AI')

def get_region(root, region):
    ann = root / 'datasets' / 'SpaceNet8' / region / 'annotations'
    pairs = root / 'results' / 'spacenet8_pairs' / region / 'candidate_pairs.csv'
    return ann, pairs

def load_rgb(src):
    arr = src.read([1, 2, 3]).astype('float32')
    out=[]
    for band in arr:
        valid=band[np.isfinite(band)]
        if not valid.size:
            out.append(np.zeros_like(band, dtype='uint8'))
        else:
            lo, hi=np.percentile(valid, [1,99])
            out.append(np.clip((band-lo)/max(hi-lo,1e-6)*255,0,255).astype('uint8'))
    return np.moveaxis(np.stack(out),0,-1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--region', choices=['Germany','Louisiana_East'], required=True)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--max-files', type=int, default=5)
    args=p.parse_args()
    ann,pairs_path=get_region(args.root,args.region)
    if not pairs_path.is_file():
        raise SystemExit(f'Missing verified pairs: {pairs_path}. Complete Step 13 first.')
    if not ann.exists():
        raise SystemExit(f'Missing annotations: {ann}')
    import pandas as pd
    df=pd.read_csv(pairs_path)
    for col in ('pre_image','post_image'):
        if col not in df.columns:
            raise SystemExit(f'Missing column {col} in {pairs_path}')
    output=args.root / 'results' / 'spacenet8_alignment' / args.region
    output.mkdir(parents=True, exist_ok=True)
    records=[]; rendered=0
    # Each pre image points to exactly one annotation only if image-id/geometry match.
    for _, row in df.iterrows():
        if rendered>=args.max_files: break
        pre,post=Path(str(row.pre_image)),Path(str(row.post_image))
        if not pre.is_file() or not post.is_file():
            records.append({'pre':str(pre),'status':'missing_image'}); continue
        pre_name=pre.stem
        with rasterio.open(pre) as src:
            # The annotation naming differs from image name: match by feature.properties.image_id.
            # Search candidate GeoJSONs once per requested visual only (limited sample).
            candidates=[]
            for jp in sorted(ann.glob('*.geojson')):
                try:
                    with jp.open(encoding='utf-8') as f: data=json.load(f)
                    features=data.get('features',[])
                    if any(str((ft.get('properties') or {}).get('image_id','')) in pre_name for ft in features):
                        candidates.append((jp,data))
                except Exception:
                    continue
            if len(candidates)!=1:
                records.append({'pre':str(pre),'status':'annotation_match_not_unique','matches':len(candidates)})
                continue
            jp,data=candidates[0]
            valid=[]; sample=[]
            for ft in data.get('features',[]):
                geom=ft.get('geometry')
                if not geom: continue
                try:
                    shp=shape(geom)
                    if shp.is_empty: continue
                    sample.append(shp.bounds)
                    valid.append((geom,ft.get('properties') or {}))
                except Exception:
                    continue
            if not valid:
                records.append({'pre':str(pre),'status':'no_valid_geometry','annotation':str(jp)})
                continue
            bounds=np.asarray(sample)
            # Long/lat-looking geometry is NOT sufficient evidence of CRS, but serves as a guard.
            plausible_lonlat=(np.abs(bounds[:,[0,2]])<=180).all() and (np.abs(bounds[:,[1,3]])<=90).all()
            if not plausible_lonlat:
                records.append({'pre':str(pre),'status':'geometry_crs_unverified','annotation':str(jp),'geom_bounds':bounds[:3].tolist()})
                continue
            if src.crs is None:
                records.append({'pre':str(pre),'status':'missing_raster_crs','annotation':str(jp)})
                continue
            # Annotation coordinates must be verified as EPSG:4326 before use. Compare overlap.
            projected=[]
            for geom,props in valid:
                try:
                    geom2=transform_geom('EPSG:4326',src.crs,geom)
                    projected.append((shape(geom2),props))
                except Exception:
                    continue
            if not projected:
                records.append({'pre':str(pre),'status':'geometry_transform_failed','annotation':str(jp)})
                continue
            # Nonzero overlay is a geometric check, not evidence that flood semantics are correct.
            all_shapes=[(mapping(g),1) for g,_ in projected]
            mask=rasterize(all_shapes, out_shape=(src.height,src.width), transform=src.transform, fill=0,dtype='uint8')
            pixels=int((mask>0).sum()); fraction=pixels/mask.size
            if pixels==0:
                records.append({'pre':str(pre),'status':'no_geometric_overlap','annotation':str(jp)})
                continue
            arr=load_rgb(src)
            # Red overlay for any annotated object; no flood/non-flood class assumption.
            overlay=arr.copy()
            overlay[mask>0]=(0.55*overlay[mask>0]+0.45*np.array([255,40,40])).astype('uint8')
            target=output / f'{rendered+1:02d}_{pre.stem}_overlay.png'
            Image.fromarray(overlay).save(target)
            records.append({'pre':str(pre),'post':str(post),'annotation':str(jp),
                            'status':'overlay_created_not_training_validated',
                            'annotated_pixel_fraction':round(fraction,5),'image_crs':str(src.crs),
                            'overlay':str(target)})
            rendered+=1
    report=output/'alignment_report.json'
    report.write_text(json.dumps({'region':args.region,'checked':len(records),'overlays':rendered,'records':records},indent=2),encoding='utf-8')
    print('Region:',args.region)
    print('Overlays created:',rendered)
    print('Statuses:',dict(Counter(r['status'] for r in records)))
    print('Report:',report)
    print('Original images and GeoJSONs were not changed.')

if __name__=='__main__':main()
