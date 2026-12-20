"""Step 31: Quality audit of SpaceNet 8 diagnostic masks (NO model training).

Reads step29_report.json and referenced *_audit_masks.npz files. Checks mask sizes,
containment, contradictory flood statuses, road/building overlap, and density.
Does not modify original data or manufacture negative or water labels.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

LAYERS = (
    'building_present', 'road_centerline', 'flooded_building_yes',
    'flooded_road_yes', 'building_status_unknown', 'road_status_unknown',
    'building_status_no', 'road_status_no',
)


def audit(record):
    result = {
        'region': record.get('region', ''), 'label': record.get('label', ''),
        'npz_path': record.get('masks_npz', ''), 'status': 'failed',
        'warnings': [],
    }
    if record.get('status') != 'ok':
        result['warnings'].append('upstream_rasterization_failed')
        return result
    path = Path(record.get('masks_npz', ''))
    if not path.is_file():
        result['warnings'].append('mask_archive_missing')
        return result
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(LAYERS) - set(archive.files))
        if missing:
            result['warnings'].append('missing_layers:' + ','.join(missing))
            return result
        masks = {key: np.asarray(archive[key]) for key in LAYERS}
    expected_shape = tuple(record.get('image_shape', ()))
    shapes = {key: arr.shape for key, arr in masks.items()}
    if len(set(shapes.values())) != 1 or (expected_shape and next(iter(shapes.values())) != expected_shape):
        result['warnings'].append('mask_dimensions_inconsistent')
        return result
    if any(arr.ndim != 2 for arr in masks.values()):
        result['warnings'].append('mask_not_2d')
        return result
    if any(not np.isin(arr, [0, 1]).all() for arr in masks.values()):
        result['warnings'].append('non_binary_mask_values')
        return result
    m = {k: (v > 0) for k,v in masks.items()}
    b, r = m['building_present'], m['road_centerline']
    by, bn, bu = m['flooded_building_yes'], m['building_status_no'], m['building_status_unknown']
    ry, rn, ru = m['flooded_road_yes'], m['road_status_no'], m['road_status_unknown']
    counts = {k: int(x.sum()) for k,x in m.items()}
    checks = {
        'flooded_building_outside_building': int((by & ~b).sum()),
        'building_no_outside_building': int((bn & ~b).sum()),
        'building_unknown_outside_building': int((bu & ~b).sum()),
        'flooded_road_outside_road': int((ry & ~r).sum()),
        'road_no_outside_road': int((rn & ~r).sum()),
        'road_unknown_outside_road': int((ru & ~r).sum()),
        'building_yes_and_no': int((by & bn).sum()),
        'building_yes_and_unknown': int((by & bu).sum()),
        'building_no_and_unknown': int((bn & bu).sum()),
        'road_yes_and_no': int((ry & rn).sum()),
        'road_yes_and_unknown': int((ry & ru).sum()),
        'road_no_and_unknown': int((rn & ru).sum()),
        'building_and_road_overlap': int((b & r).sum()),
        'flooded_building_and_flooded_road_overlap': int((by & ry).sum()),
    }
    for name, val in checks.items():
        if val and name != 'building_and_road_overlap':
            result['warnings'].append(name)
    if checks['building_and_road_overlap']:
        result['warnings'].append('building_and_road_overlap_review')
    size = int(b.size)
    result.update(
        status='ok', height=int(b.shape[0]), width=int(b.shape[1]),
        total_pixels=size,
        pixel_counts=counts,
        checks=checks,
        unknown_building_fraction=(float(bu.sum()/b.sum()) if b.any() else None),
        unknown_road_fraction=(float(ru.sum()/r.sum()) if r.any() else None),
        known_flooded_building_fraction=(float(by.sum()/b.sum()) if b.any() else None),
        known_flooded_road_fraction=(float(ry.sum()/r.sum()) if r.any() else None),
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', default=r'E:\Flood_AI\results\spacenet8_mask_audit\step29_report.json')
    ap.add_argument('--out', default=r'E:\Flood_AI\results\spacenet8_mask_quality')
    args = ap.parse_args()
    report_path = Path(args.report)
    if not report_path.is_file():
        raise SystemExit('ERROR: Step 29 report not found: ' + str(report_path))
    source = json.loads(report_path.read_text(encoding='utf-8'))
    records = source.get('records', [])
    if not records:
        raise SystemExit('ERROR: No Step 29 records found')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audited=[]
    for i, rec in enumerate(records):
        try:
            row=audit(rec)
        except Exception as exc:
            row={'region':rec.get('region',''), 'label':rec.get('label',''), 'status':'failed',
                 'warnings':[f'{type(exc).__name__}: {exc}']}
        audited.append(row)
        if (i+1) % 50 == 0:
            print('Audited',i+1,'/',len(records))
    region_summary={}
    for region in sorted({str(x.get('region','')) for x in audited}):
        rows=[x for x in audited if x.get('region','')==region]
        ok=[x for x in rows if x['status']=='ok']
        sums=defaultdict(int)
        for x in ok:
            for k,v in x['pixel_counts'].items(): sums[k]+=v
            for k,v in x['checks'].items(): sums[k]+=v
        region_summary[region]={
            'records':len(rows), 'audited_ok':len(ok),
            'failed':len(rows)-len(ok),
            'rows_with_warnings':sum(bool(x['warnings']) for x in rows),
            'pixel_and_overlap_totals':dict(sums),
        }
    summary={
        'source_step29_report':str(report_path),
        'source_records':len(records),
        'status_counts':dict(Counter(x['status'] for x in audited)),
        'region_summary':region_summary,
        'warning_counts':dict(Counter(w for x in audited for w in x['warnings'])),
        'important_limitations':[
            'These masks are diagnostic annotation layers, not final dense semantic segmentation labels.',
            'Unknown flood-status pixels are not explicit negatives.',
            'Road centerlines have no empirically validated road width.',
            'Independent flood-water ground truth is not yet verified.',
            'Geospatial regridding alone does not establish feature-level coregistration.',
        ],
    }
    (out/'step31_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'step31_details.json').write_text(json.dumps(audited,indent=2),encoding='utf-8')
    columns=['region','label','status','height','width','total_pixels',
             *LAYERS, 'unknown_building_fraction','unknown_road_fraction',
             *[f'check_{k}' for k in (
                'flooded_building_outside_building','building_yes_and_unknown',
                'road_yes_and_unknown','building_and_road_overlap')], 'warnings']
    with (out/'step31_per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for x in audited:
            row={k:x.get(k,'') for k in columns}
            for k in LAYERS: row[k]=x.get('pixel_counts',{}).get(k,'')
            for k in ('flooded_building_outside_building','building_yes_and_unknown',
                      'road_yes_and_unknown','building_and_road_overlap'):
                row[f'check_{k}']=x.get('checks',{}).get(k,'')
            row['warnings']=';'.join(x.get('warnings',[]))
            writer.writerow(row)
    print(json.dumps({'source_records':summary['source_records'],
                      'status_counts':summary['status_counts'],
                      'region_summary':summary['region_summary'],
                      'warning_counts':summary['warning_counts']},indent=2))
    print('Saved:',out/'step31_summary.json')
    print('Saved:',out/'step31_per_image.csv')
    print('Saved:',out/'step31_details.json')

if __name__=='__main__':
    main()
