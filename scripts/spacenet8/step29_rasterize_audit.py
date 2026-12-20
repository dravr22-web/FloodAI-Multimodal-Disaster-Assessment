"""Step 29: Read-only SpaceNet 8 label rasterization audit.

Writes independent binary layers; does NOT create final six-class supervision.
Pixel width of buffered road centerlines is a VISUALIZATION ASSUMPTION,
not a ground-truth road-width estimate.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from PIL import Image

REGIONS = {
    'Germany': 'Germany_Training_Public_label_image_mapping.csv',
    'Louisiana_East': 'Louisiana-East_Training_Public_label_image_mapping.csv',
}
LAYERS = ['building_present', 'road_centerline', 'flooded_building_yes',
          'flooded_road_yes', 'building_status_unknown', 'road_status_unknown',
          'building_status_no', 'road_status_no']

def find_unique(base: Path, filename: str):
    filename = Path(str(filename).strip()).name
    matches = list(base.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f'Expected one file named {filename}, found {len(matches)}')
    return matches[0]

def classify(props, geom):
    building = str(props.get('building') or '').strip().lower() == 'yes'
    highway = str(props.get('highway') or '').strip().lower() not in ('', 'none', 'null')
    if building == highway:
        return None
    flood = str(props.get('flooded') or '').strip().lower()
    status = flood if flood in ('yes', 'no') else 'unknown'
    return ('building' if building else 'road'), status

def geometry_to_raster(geom_json, src_crs, dst_crs, raster_transform, height, width, road_px):
    if src_crs and dst_crs and str(src_crs) != str(dst_crs):
        geom_json = transform_geom(src_crs, dst_crs, geom_json)
    geom = shape(geom_json)
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None
    # For line geometries use all_touched=True to form a one-pixel centerline.
    # Road width is intentionally NOT invented; road_px is only for preview.
    return geom

def preview_rgb(src):
    arr = src.read([1,2,3]).astype(np.float32)
    arr = np.nan_to_num(arr)
    out = np.zeros_like(arr, dtype=np.uint8)
    for i in range(3):
        x = arr[i]
        finite = np.isfinite(x)
        if not finite.any():
            continue
        lo, hi = np.percentile(x[finite], [1,99])
        out[i] = (np.clip((x-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)
    return np.transpose(out,(1,2,0))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=r'E:\Flood_AI\datasets\SpaceNet8')
    ap.add_argument('--out',default=r'E:\Flood_AI\results\spacenet8_mask_audit')
    ap.add_argument('--max-per-region',type=int,default=5,help='0 means all mapping records')
    args=ap.parse_args()
    root=Path(args.root); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for region,map_name in REGIONS.items():
        region_dir=root/region
        mappings=list(region_dir.rglob(map_name))
        if len(mappings)!=1:
            raise RuntimeError(f'{region}: mapping CSV count={len(mappings)} (expected 1)')
        with mappings[0].open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        if args.max_per_region>0:
            rows=rows[:args.max_per_region]
        folder=out/region; folder.mkdir(parents=True,exist_ok=True)
        for i,row in enumerate(rows):
            label_name=str(row.get('label') or '').strip()
            post_name=str(row.get('post-event image 1') or '').strip()
            result={'region':region,'row':i,'label':label_name,'status':'failed'}
            try:
                if not label_name or not post_name or post_name.lower() in ('nan','none'):
                    raise ValueError('Missing label or post-event image')
                annotation=find_unique(region_dir/'annotations',label_name)
                image=find_unique(region_dir/'POST-event',post_name)
                data=json.loads(annotation.read_text(encoding='utf-8'))
                src_crs=(data.get('crs') or {}).get('properties',{}).get('name','OGC:CRS84')
                with rasterio.open(image) as src:
                    if src.crs is None:
                        raise ValueError('Missing post-image CRS')
                    H,W=src.height,src.width
                    shapes={key:[] for key in LAYERS}
                    counts=Counter(); errors=[]
                    for j,feat in enumerate(data.get('features', [])):
                        try:
                            g=feat.get('geometry')
                            if not g: continue
                            props=feat.get('properties') or {}
                            assignment=classify(props,g)
                            if assignment is None:
                                counts['unclassified_feature']+=1; continue
                            kind,status=assignment
                            geom=geometry_to_raster(g,src_crs,src.crs,src.transform,H,W,1)
                            if geom is None: continue
                            layers = (['building_present'] if kind=='building' else ['road_centerline'])
                            if status=='yes': layers.append(f'flooded_{kind}_yes')
                            else: layers.append(f'{kind}_status_{status}')
                            for key in layers:
                                shapes[key].append((mapping(geom),1))
                            counts[f'{kind}_{status}']+=1
                        except Exception as exc:
                            if len(errors)<10: errors.append(f'feature {j}: {type(exc).__name__}: {exc}')
                            counts['geometry_errors']+=1
                    masks={k:rasterize(shapes[k],out_shape=(H,W),transform=src.transform,
                        fill=0,all_touched=(k in ('road_centerline','flooded_road_yes','road_status_unknown','road_status_no')),
                        dtype='uint8') if shapes[k] else np.zeros((H,W),dtype=np.uint8) for k in LAYERS}
                    # The vector flood labels are audited separately rather than interpreted as dense background supervision.
                    output=folder/f'{Path(label_name).stem}_audit_masks.npz'
                    np.savez_compressed(output,**masks)
                    rgb=preview_rgb(src)
                    display=rgb.copy()
                    display[masks['building_present']>0]=[255,230,20]
                    display[masks['road_centerline']>0]=[20,225,255]
                    display[masks['flooded_building_yes']>0]=[255,45,45]
                    display[masks['flooded_road_yes']>0]=[255,45,195]
                    img_out=folder/f'{Path(label_name).stem}_overlay.png'
                    Image.fromarray(display).save(img_out)
                    result.update(status='ok',post_image=str(image),annotation=str(annotation),
                        image_shape=[H,W],features=dict(counts),
                        pixel_counts={k:int(m.sum()) for k,m in masks.items()},
                        geometry_errors=errors,masks_npz=str(output),overlay=str(img_out))
            except Exception as exc:
                result['error']=f'{type(exc).__name__}: {exc}'
            records.append(result)
            print(region,i,result['status'],result.get('error',''))
    counts=dict(Counter(r['status'] for r in records))
    summary={'mode':'annotation_audit_not_training_masks','total':len(records),'counts':counts,
             'warning':'Unknown flood status is never treated as explicit no; road lines are not road polygons; no flood-water layer was inferred.',
             'records':records}
    (out/'step29_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('REPORT:',out/'step29_report.json')
    print('SUMMARY:',counts)

if __name__=='__main__':
    main()
