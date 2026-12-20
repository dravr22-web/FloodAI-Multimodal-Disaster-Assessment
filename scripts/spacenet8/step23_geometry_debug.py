"""Read-only audit of SpaceNet8 GeoJSON geometries and post-event GeoTIFF coordinates.
No training labels are created; original files are not modified.
"""
import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from PIL import Image


def run(root, out, samples):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for region in ('Germany', 'Louisiana_East'):
        csv_path = root / 'results' / 'spacenet8_mapping' / region / 'verified_triplets.csv'
        if not csv_path.is_file():
            records.append({'region': region, 'status': 'missing_triplets_csv', 'path': str(csv_path)})
            continue
        df = pd.read_csv(csv_path).fillna('')
        for i, row in df.head(samples).iterrows():
            rec = {'region': region, 'row': int(i), 'label': str(row['label']), 'post_image': str(row['post_image'])}
            try:
                with open(row['label'], encoding='utf-8') as f:
                    geojson = json.load(f)
                with rasterio.open(row['post_image']) as ds:
                    crs_obj = geojson.get('crs')
                    source_crs = ((crs_obj or {}).get('properties') or {}).get('name') or 'EPSG:4326'
                    rec.update({'source_crs': str(source_crs), 'post_crs': str(ds.crs),
                                'post_bounds': list(ds.bounds), 'feature_count': len(geojson.get('features', [])),
                                'geometry_types': sorted({str((f.get('geometry') or {}).get('type')) for f in geojson.get('features', [])})})
                    valid = []
                    geom_errors = []
                    for j, feat in enumerate(geojson.get('features', [])):
                        geom = feat.get('geometry')
                        if not geom:
                            continue
                        try:
                            transformed = transform_geom(source_crs, ds.crs, geom)
                            valid.append((transformed, 1))
                        except Exception as exc:
                            if len(geom_errors) < 3:
                                geom_errors.append({'feature': j, 'error': f'{type(exc).__name__}: {exc}'})
                    rec['valid_geometries'] = len(valid)
                    rec['sample_geometry_errors'] = geom_errors
                    if not valid:
                        rec['status'] = 'no_transformable_geometries'
                    else:
                        mask = rasterize(valid, out_shape=(ds.height, ds.width), transform=ds.transform,
                                         all_touched=True, fill=0, dtype='uint8')
                        rec['overlap_pixels'] = int(mask.sum())
                        if not mask.any():
                            rec['status'] = 'no_raster_overlap'
                        else:
                            rgb = ds.read([1,2,3] if ds.count >= 3 else [1]).astype('float32')
                            chans=[]
                            for c in rgb:
                                lo,hi=np.percentile(c,[1,99]); chans.append(np.clip((c-lo)*255/max(hi-lo,1e-6),0,255).astype('uint8'))
                            img=np.stack(chans,-1)
                            if img.shape[-1]==1: img=np.repeat(img,3,axis=-1)
                            img[mask>0]=(img[mask>0]*0.55 + np.array([255,30,30])*0.45).astype('uint8')
                            target=out/f'{region}_{i:03d}_overlay.png'
                            Image.fromarray(img).save(target)
                            rec['overlay']=str(target)
                            rec['status']='overlay_created'
            except Exception as exc:
                rec['status']='exception'
                rec['error']=f'{type(exc).__name__}: {exc}'
                rec['traceback']=traceback.format_exc(limit=3)
            records.append(rec)
            print(region, i, rec['status'],rec.get('sample_geometry_errors', rec.get('error','')))
    target=out/'step23_diagnostic.json'
    target.write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Saved',target)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    p.add_argument('--out',type=Path,default=Path(r'E:\Flood_AI\results\spacenet8_geometry_debug'))
    p.add_argument('--samples',type=int,default=3)
    a=p.parse_args()
    run(a.root,a.out,a.samples)
