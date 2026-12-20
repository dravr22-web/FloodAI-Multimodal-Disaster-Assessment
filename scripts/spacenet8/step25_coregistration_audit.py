"""SpaceNet 8 georeferencing / pre-post alignment audit (read-only).

Usage:
 python step25_coregistration_audit.py --root "E:\\Flood_AI\\datasets\\SpaceNet8" --out "E:\\Flood_AI\\results\\spacenet8_coregistration" --previews 5

Checks metadata for every pair, and creates sampled pre/post RGB overlays after
warping pre imagery to the post-event grid. Does NOT claim that two images are
pixel-wise aligned based on geospatial metadata alone.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw

REGION_FILES = {
    "Germany": "Germany_Training_Public_label_image_mapping.csv",
    "Louisiana_East": "Louisiana-East_Training_Public_label_image_mapping.csv",
}


def lookup_unique(root, subdir, basename):
    if not isinstance(basename, str) or not basename.strip():
        return None, "missing_name"
    matches = list((root / subdir).rglob(Path(basename).name))
    if len(matches) != 1:
        return None, "missing_file" if len(matches) == 0 else "duplicate_filename"
    return matches[0], "ok"


def bounds_intersection(a, b):
    left = max(a[0], b[0]); bottom = max(a[1], b[1]); right = min(a[2], b[2]); top = min(a[3], b[3])
    return max(0.0, right-left)*max(0.0, top-bottom)


def valid_rgb(src, destination_grid=None):
    # Preview only. Use first 3 channels; no training statistics are computed.
    if src.count < 3:
        raise ValueError("Fewer than 3 bands; cannot create RGB preview")
    if destination_grid is None:
        arr=src.read([1,2,3],out_shape=(3,512,512),resampling=Resampling.bilinear).astype('float32')
    else:
        target, height, width = destination_grid
        arr=np.zeros((3,height,width),dtype='float32')
        for i in range(3):
            reproject(source=rasterio.band(src,i+1),destination=arr[i],
                      src_transform=src.transform,src_crs=src.crs,
                      dst_transform=target,dst_crs=destination_grid.crs,
                      resampling=Resampling.bilinear)
    for c in range(3):
        finite=np.isfinite(arr[c]); v=arr[c][finite]
        if v.size:
            lo,hi=np.percentile(v,[1,99]); arr[c]=np.clip((arr[c]-lo)/(hi-lo+1e-6),0,1)*255
        else:
            arr[c]=0
    return np.moveaxis(arr,0,-1).astype('uint8')


def preview(pre_path,post_path,outpath):
    # Full post grid -> downsample to at most 640 px keeping real georeference.
    from rasterio.transform import Affine
    with rasterio.open(post_path) as post, rasterio.open(pre_path) as pre:
        h=round(post.height*min(1.0,640/max(post.width,post.height)))
        w=round(post.width*min(1.0,640/max(post.width,post.height)))
        scale_x=post.width/w; scale_y=post.height/h
        dst_transform=post.transform * Affine.scale(scale_x,scale_y)
        post_bands=post.read([1,2,3],out_shape=(3,h,w),resampling=Resampling.bilinear).astype('float32')
        pre_bands=np.zeros((3,h,w),dtype='float32')
        for i in range(3):
            reproject(source=rasterio.band(pre,i+1),destination=pre_bands[i],
                      src_transform=pre.transform,src_crs=pre.crs,
                      dst_transform=dst_transform,dst_crs=post.crs,
                      resampling=Resampling.bilinear)
    def normalize(a):
        result=[]
        for channel in a:
            valid=channel[np.isfinite(channel)]
            if valid.size:
                lo,hi=np.percentile(valid,[1,99]); channel=np.clip((channel-lo)/(hi-lo+1e-6),0,1)
            else: channel=np.zeros_like(channel)
            result.append((channel*255).astype('uint8'))
        return np.moveaxis(np.array(result),0,-1)
    pp=normalize(pre_bands); po=normalize(post_bands)
    # False-color grid disagreement view: pre in red; post in cyan.
    blend=np.stack([pp[:,:,0],po[:,:,1],po[:,:,2]],axis=-1)
    canvas=Image.new('RGB',(w*3,h+30),'white')
    for i,(img,cap) in enumerate([(pp,'PRE warped onto POST grid'),(po,'POST original grid'),(blend,'PRE red / POST cyan')]):
        canvas.paste(Image.fromarray(img),(w*i,30))
        ImageDraw.Draw(canvas).text((w*i+5,8),cap,fill='black')
    outpath.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(outpath)


def audit(root,out,n_previews):
    out.mkdir(parents=True,exist_ok=True)
    records=[]; preview_counts=Counter(); stats=Counter()
    for region, mapping_name in REGION_FILES.items():
        region_root=root/region
        csv_path=region_root/mapping_name
        if not csv_path.exists():
            print('MISSING MAPPING:',csv_path)
            stats[f'{region}:missing_mapping']+=1
            continue
        with open(csv_path,encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            for row_number,row in enumerate(reader,1):
                for post_key in ['post-event image 1','post-event image 2']:
                    post_name=(row.get(post_key) or '').strip()
                    if not post_name or post_name.lower()=='nan':
                        continue
                    record={'region':region,'row':row_number,'post_column':post_key,'label':row.get('label',''),
                            'pre_name':row.get('pre-event image',''),'post_name':post_name}
                    pre_path,a=lookup_unique(region_root,'PRE-event',record['pre_name'])
                    post_path,b=lookup_unique(region_root,'POST-event',post_name)
                    if not pre_path or not post_path:
                        record['status']='missing_or_ambiguous_image';record['detail']=f'pre={a};post={b}'
                    else:
                        record['pre_path']=str(pre_path);record['post_path']=str(post_path)
                        try:
                            with rasterio.open(pre_path) as pre, rasterio.open(post_path) as post:
                                record.update(pre_crs=str(pre.crs),post_crs=str(post.crs),
                                  pre_width=pre.width,pre_height=pre.height,post_width=post.width,post_height=post.height,
                                  pre_bands=pre.count,post_bands=post.count,
                                  same_crs=bool(pre.crs==post.crs),
                                  same_shape=bool(pre.width==post.width and pre.height==post.height),
                                  same_transform=bool(pre.transform.almost_equals(post.transform)))
                                if not pre.crs or not post.crs:
                                    record['status']='missing_crs'
                                else:
                                    pb=transform_bounds(pre.crs,post.crs,*pre.bounds,densify_pts=21)
                                    ob=tuple(post.bounds)
                                    overlap=bounds_intersection(pb,ob)
                                    post_area=(ob[2]-ob[0])*(ob[3]-ob[1])
                                    record['post_footprint_overlap_fraction']=round(float(overlap/max(post_area,1e-25)),6)
                                    record['status']='overlap' if overlap>0 else 'no_geographic_overlap'
                        except Exception as exc:
                            record['status']='raster_error';record['detail']=f'{type(exc).__name__}: {exc}'
                    stats[f'{region}:{record["status"]}']+=1
                    if (record['status']=='overlap' and preview_counts[region]<n_previews
                            and record.get('pre_bands',0)>=3 and record.get('post_bands',0)>=3):
                        target=out/region/'prepost_previews'/f'{row_number:04d}_{post_key[-1]}.png'
                        try:
                            preview(pre_path,post_path,target)
                            record['preview']=str(target);preview_counts[region]+=1
                        except Exception as exc:
                            record['preview_error']=f'{type(exc).__name__}: {exc}'
                    records.append(record)
    fieldnames=sorted({k for r in records for k in r}) if records else ['region','status']
    with open(out/'pair_audit.csv','w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(records)
    summary={'total_pairs_considered':len(records),'statuses':dict(stats),
             'previews_created':dict(preview_counts),
             'warning':'Geospatial footprint overlap is not pixel-level coregistration. Inspect previews and use image registration only if justified. Do not start mask training on metadata alone.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('CSV:',out/'pair_audit.csv')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=r'E:\Flood_AI\datasets\SpaceNet8')
    ap.add_argument('--out',default=r'E:\Flood_AI\results\spacenet8_coregistration')
    ap.add_argument('--previews',type=int,default=5)
    args=ap.parse_args()
    audit(Path(args.root),Path(args.out),args.previews)
