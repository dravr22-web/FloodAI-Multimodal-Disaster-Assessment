#!/usr/bin/env python3
"""SpaceNet8 benchmark-style four-channel masks + strict-evidence alternatives.

Uses the POST-event georeferenced raster as the target grid, and the pre-event
image georegridded in Step26. This is a *benchmark-style adaptation*, not a
byte-identical reproduction of SpaceNet8's baseline, which uses the pre grid.

No train/val/test assignment. No water class. No claim of subpixel registration.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

try:
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from rasterio.warp import transform_geom
    from shapely.geometry import shape, mapping
    from shapely.ops import transform as shp_transform
    from pyproj import Transformer
except ImportError as exc:
    raise SystemExit(f"Missing geospatial package: {exc}. Install rasterio shapely pyproj in flood_ai.")

CHANNEL_NAMES = ['building_not_flooded_baseline', 'building_flooded',
                 'road_not_flooded_baseline', 'road_flooded']


def masked_raster(geometries, height, width, transform):
    if not geometries:
        return np.zeros((height, width), dtype=bool)
    return rasterize([(g, 1) for g in geometries], out_shape=(height, width),
                     transform=transform, fill=0, dtype='uint8').astype(bool)


def utm_epsg(lon, lat):
    zone = min(60, max(1, int(math.floor((lon + 180.0) / 6.0)) + 1))
    return (32600 if lat >= 0 else 32700) + zone


def road_buffer(g, forward, backward, distance):
    return shp_transform(backward.transform,
                         shp_transform(forward.transform, g).buffer(distance))


def geometries_from_geojson(path, post_crs, road_buffer_m=3):
    raw = json.loads(path.read_text(encoding='utf-8'))
    output = defaultdict(list)
    ignored = Counter()
    for feature in raw.get('features', []):
        props = feature.get('properties') or {}
        try:
            geo = shape(feature['geometry'])
            if geo.is_empty:
                ignored['empty_geometry'] += 1
                continue
            is_building = props.get('building') is not None
            is_road = props.get('highway') is not None
            if not (is_building or is_road):
                ignored['unclassified'] += 1
                continue
            # SpaceNet baseline cleans roads with null lanes; preserve exclusion.
            if is_road and props.get('lanes') is None and not is_building:
                ignored['road_null_lanes'] += 1
                continue
            status = str(props.get('flooded') or '').strip().lower()
            flooded = status in {'yes', '1', 'true'}
            explicitly_no = status in {'no', '0', 'false'}
            unknown = not flooded and not explicitly_no
            kind = 'building' if is_building else 'road'
            if kind == 'road':
                centroid = geo.centroid
                epsg = utm_epsg(centroid.x, centroid.y)
                fw = Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True)
                bw = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True)
                geo = road_buffer(geo, fw, bw, road_buffer_m)
            if post_crs.to_epsg() != 4326:
                geo = shape(transform_geom('EPSG:4326', post_crs, mapping(geo)))
            output[(kind, 'yes' if flooded else 'no' if explicitly_no else 'unknown')].append(geo)
        except Exception as exc:
            ignored[f'geometry_exception_{type(exc).__name__}'] += 1
    return output, ignored


def build_layers(groups, shape_hw, transform):
    h, w = shape_hw
    b_y = masked_raster(groups[('building', 'yes')], h, w, transform)
    b_n = masked_raster(groups[('building', 'no')], h, w, transform)
    b_u = masked_raster(groups[('building', 'unknown')], h, w, transform)
    r_y = masked_raster(groups[('road', 'yes')], h, w, transform)
    r_n = masked_raster(groups[('road', 'no')], h, w, transform)
    r_u = masked_raster(groups[('road', 'unknown')], h, w, transform)
    # Baseline treats null as not-flooded; exclude pixels with a positive overlap
    # instead of depending on raster burn/order. Four channels are multilabel.
    baseline = np.stack([(b_n | b_u) & ~b_y, b_y,
                         (r_n | r_u) & ~r_y, r_y]).astype(np.uint8)
    # Strict supervision: positive yes and explicit no, conflicts ignored.
    conflict_b = (b_y & (b_n | b_u)) | (b_n & b_u)
    conflict_r = (r_y & (r_n | r_u)) | (r_n & r_u)
    # Per-task: 255 everywhere else, particularly unannotated background.
    b_strict = np.full((h, w), 255, dtype=np.uint8)
    r_strict = np.full((h, w), 255, dtype=np.uint8)
    b_strict[b_n & ~conflict_b] = 0
    b_strict[b_y & ~conflict_b] = 1
    r_strict[r_n & ~conflict_r] = 0
    r_strict[r_y & ~conflict_r] = 1
    strict = np.stack([b_strict, r_strict])
    ambiguous = conflict_b | conflict_r | ((b_y | b_n | b_u) & (r_y | r_n | r_u))
    return baseline, strict, ambiguous.astype(np.uint8)


def pad3(chw, tile):
    return np.pad(chw, ((0, 0), (0, tile - chw.shape[-2]),
                        (0, tile - chw.shape[-1])), mode='constant')


def padmask(arr, tile, value):
    return np.pad(arr, ((0, 0), (0, tile - arr.shape[-2]),
                        (0, tile - arr.shape[-1])), constant_values=value)


def run(args):
    project = Path(args.project)
    step29 = Path(args.step29_report) if args.step29_report else project / 'results/spacenet8_mask_audit/step29_report.json'
    output = Path(args.output) if args.output else project / 'results/spacenet8_step38_tiles'
    entries = json.loads(step29.read_text(encoding='utf-8'))['records']
    entries = [x for x in entries if x.get('status') == 'ok']
    if not args.all:
        limited, count = [], Counter()
        for r in entries:
            region = r['region']
            if count[region] < args.max_per_region:
                limited.append(r)
                count[region] += 1
        entries = limited
    output.mkdir(parents=True, exist_ok=True)
    rows, failures, totals = [], [], Counter()
    for idx, rec in enumerate(entries, 1):
        region, stem = rec['region'], Path(rec['label']).stem
        aligned = project / 'results/spacenet8_georegrid' / region / f'{stem}_aligned_pre.tif'
        post = Path(rec['post_image'])
        annotation = Path(rec['annotation'])
        if not (aligned.is_file() and post.is_file() and annotation.is_file()):
            failures.append({'region': region, 'label': rec['label'], 'reason': 'missing pre-aligned, post or annotation',
                             'aligned_pre': str(aligned)})
            continue
        try:
            with rasterio.open(post) as po, rasterio.open(aligned) as pr:
                if (po.width, po.height) != (pr.width, pr.height) or po.crs != pr.crs or not po.transform.almost_equals(pr.transform):
                    raise ValueError('aligned pre is NOT on the post geographic grid')
                if po.count < 3 or pr.count < 3:
                    raise ValueError('expected at least 3 image bands')
                groups, ignored = geometries_from_geojson(annotation, po.crs, args.road_buffer_m)
                base, strict, ambiguity = build_layers(groups, (po.height, po.width), po.transform)
                if not np.any(base):
                    totals['empty_annotation_rasters'] += 1
                num = 0
                for y in range(0, po.height, args.tile_size):
                    for x in range(0, po.width, args.tile_size):
                        h, w = min(args.tile_size, po.height-y), min(args.tile_size, po.width-x)
                        win = Window(x, y, w, h)
                        a = pr.read([1,2,3], window=win)
                        b = po.read([1,2,3], window=win)
                        bm = base[:, y:y+h, x:x+w]
                        sm = strict[:, y:y+h, x:x+w]
                        am = ambiguity[y:y+h, x:x+w]
                        if a.shape[-2:] != b.shape[-2:]:
                            raise ValueError('image window mismatch')
                        # Explicit validity mask for nonpadded area and positive imagery.
                        validity = np.zeros((args.tile_size, args.tile_size), dtype=np.uint8)
                        validity[:h, :w] = (np.any(a != 0, axis=0) & np.any(b != 0, axis=0)).astype('uint8')
                        bm_out = pad3(bm, args.tile_size)
                        sm_out = padmask(sm, args.tile_size, 255)
                        am_out = np.pad(am, ((0,args.tile_size-h),(0,args.tile_size-w)), constant_values=1)
                        # Ignore invalid pixels in strict labels too.
                        sm_out[:, validity == 0] = 255
                        tile_name = f'{region}__{stem}__y{y:05d}_x{x:05d}.npz'
                        tile_path = output / 'tiles' / region / tile_name
                        tile_path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(tile_path,
                            image_pre=pad3(a, args.tile_size), image_post=pad3(b, args.tile_size),
                            baseline_4ch=bm_out, strict_2ch=sm_out,
                            ambiguous=am_out.astype('uint8'), valid=validity)
                        rows.append({'region': region, 'source_label': rec['label'],
                                     'tile_path': str(tile_path), 'x': x, 'y': y,
                                     'source_h': h, 'source_w': w, 'eligible_strict_positive_building': int((sm_out[0]==1).sum()),
                                     'eligible_strict_negative_building': int((sm_out[0]==0).sum()),
                                     'eligible_strict_positive_road': int((sm_out[1]==1).sum()),
                                     'eligible_strict_negative_road': int((sm_out[1]==0).sum()),
                                     'baseline_nonflood_building': int(bm_out[0].sum()),
                                     'baseline_flood_building': int(bm_out[1].sum()),
                                     'baseline_nonflood_road': int(bm_out[2].sum()),
                                     'baseline_flood_road': int(bm_out[3].sum())})
                        num += 1
                totals['sources_successful'] += 1
                totals['tiles_saved'] += num
                totals['geometry_skipped'] += sum(ignored.values())
        except Exception as exc:
            failures.append({'region': region, 'label': rec['label'], 'reason': str(exc)})
        if idx % 25 == 0 or idx == len(entries):
            print(f'Processed {idx}/{len(entries)} sources; tiles saved: {totals["tiles_saved"]}; failures: {len(failures)}', flush=True)
    manifest = output / 'step38_tile_manifest.csv'
    headers = ['region','source_label','tile_path','x','y','source_h','source_w',
               'eligible_strict_positive_building','eligible_strict_negative_building',
               'eligible_strict_positive_road','eligible_strict_negative_road',
               'baseline_nonflood_building','baseline_flood_building','baseline_nonflood_road','baseline_flood_road']
    with manifest.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader(); writer.writerows(rows)
    report = {'status': 'created_not_final_train_test_split', 'source_entries_attempted': len(entries),
              'counts': dict(totals), 'failures': failures,
              'semantics': {'baseline_4ch': CHANNEL_NAMES,
                            'baseline_null': 'assigned non-flooded per official baseline else rule',
                            'strict_2ch': ['building_status','road_status'],
                            'strict_values': {'0':'explicit no', '1':'explicit yes','255':'unknown/unverified/conflict'},
                            'road_buffer_meters': args.road_buffer_m,
                            'reference_grid': 'POST event (benchmark-style adaptation, not byte-identical official baseline)'},
              'limitations': ['No approved geographic split', 'No independently verified water class',
                              'No feature-level coregistration proof',
                              'Null-as-negative convention is benchmark operational labeling, not field-verified nonflood status',
                              'Absent building/road annotations are not verified negatives in strict layers'],
              'manifest': str(manifest)}
    (output / 'step38_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'counts': report['counts'], 'failures': len(failures), 'report': str(output/'step38_report.json')}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default=r'E:\Flood_AI')
    p.add_argument('--step29-report')
    p.add_argument('--output')
    p.add_argument('--max-per-region', type=int, default=2)
    p.add_argument('--all', action='store_true', help='Process all successfully audited source records')
    p.add_argument('--tile-size', type=int, default=512)
    p.add_argument('--road-buffer-m', type=float, default=3.0)
    args = p.parse_args()
    if args.tile_size < 16 or args.road_buffer_m <= 0 or args.max_per_region < 1:
        p.error('tile-size must be >=16, buffer positive, max-per-region >=1')
    run(args)

if __name__ == '__main__':
    main()
