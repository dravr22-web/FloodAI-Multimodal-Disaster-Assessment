"""Step 32 — conservative supervision-eligibility masks, SpaceNet 8.

Requires Step 29 audit NPZ archives and step29_report.json. This is NOT a
six-class segmentation target generator. Flood labels: 1=yes, 0=explicit no,
255=ignore (unknown, unlabeled, or conflicting). Presence masks: 1=annotated,
255=unverified elsewhere. All multi-category overlaps are ignored.

Default: first 5 records per region. Use --all for entire dataset.
Outputs are separate and never overwrite the Step 29 source archives.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

NAMES = ('building_present','road_centerline','flooded_building_yes',
         'flooded_road_yes','building_status_unknown','road_status_unknown',
         'building_status_no','road_status_no')
IGNORE = np.uint8(255)

def process(rec, outdir):
    region = rec.get('region', '')
    label = rec.get('label', '')
    record = {'region': region, 'label': label, 'status':'failed',
              'source_npz': rec.get('masks_npz', ''), 'warnings': []}
    if rec.get('status') != 'ok':
        raise ValueError('Step 29 source status is not ok')
    source_path = Path(rec['masks_npz'])
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    with np.load(source_path, allow_pickle=False) as source:
        missing = sorted(set(NAMES) - set(source.files))
        if missing:
            raise ValueError('missing_layers:' + ','.join(missing))
        m = {k: source[k].astype(bool) for k in NAMES}
    shapes = {a.shape for a in m.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError('incompatible_mask_shapes')
    shape = next(iter(shapes))
    if tuple(rec.get('image_shape', shape)) != shape:
        raise ValueError('image_shape_mismatch')

    b, r = m['building_present'], m['road_centerline']
    by, bn, bu = [m[k] for k in ('flooded_building_yes','building_status_no','building_status_unknown')]
    ry, rn, ru = [m[k] for k in ('flooded_road_yes','road_status_no','road_status_unknown')]
    for sub, parent, tag in ((by,b,'building_yes'),(bn,b,'building_no'),(bu,b,'building_unknown'),
                              (ry,r,'road_yes'),(rn,r,'road_no'),(ru,r,'road_unknown')):
        if np.any(sub & ~parent):
            raise ValueError(tag + '_outside_its_object_mask')

    # Any pixel carrying multiple status labels or both object types is ambiguous.
    b_conflict = ((by.astype(np.uint8)+bn.astype(np.uint8)+bu.astype(np.uint8)) > 1)
    r_conflict = ((ry.astype(np.uint8)+rn.astype(np.uint8)+ru.astype(np.uint8)) > 1)
    cross = b & r
    ambiguous = b_conflict | r_conflict | cross

    building_flood = np.full(shape, IGNORE, dtype=np.uint8)
    road_flood = np.full(shape, IGNORE, dtype=np.uint8)
    building_presence = np.full(shape, IGNORE, dtype=np.uint8)
    road_line_presence = np.full(shape, IGNORE, dtype=np.uint8)
    building_presence[b & ~ambiguous] = 1
    road_line_presence[r & ~ambiguous] = 1
    building_flood[bn & ~ambiguous] = 0
    building_flood[by & ~ambiguous] = 1
    road_flood[rn & ~ambiguous] = 0
    road_flood[ry & ~ambiguous] = 1

    if np.any(ambiguous): record['warnings'].append('ambiguous_pixels_excluded')
    counts = {
        'building_yes_eligible_pixels': int((building_flood == 1).sum()),
        'building_no_eligible_pixels': int((building_flood == 0).sum()),
        'road_yes_eligible_pixels': int((road_flood == 1).sum()),
        'road_no_eligible_pixels': int((road_flood == 0).sum()),
        'building_presence_positive_pixels': int((building_presence == 1).sum()),
        'road_line_presence_positive_pixels': int((road_line_presence == 1).sum()),
        'building_unknown_source_pixels': int(bu.sum()),
        'road_unknown_source_pixels': int(ru.sum()),
        'ambiguous_pixels': int(ambiguous.sum()),
        'building_road_overlap_pixels': int(cross.sum()),
        'building_status_conflict_pixels': int(b_conflict.sum()),
        'road_status_conflict_pixels': int(r_conflict.sum()),
    }
    region_dir = outdir / region
    region_dir.mkdir(parents=True, exist_ok=True)
    dest = region_dir / (Path(label).stem + '_eligibility.npz')
    np.savez_compressed(dest, building_flood=building_flood, road_flood=road_flood,
                        building_presence=building_presence,
                        road_line_presence=road_line_presence,
                        ambiguity_mask=ambiguous.astype(np.uint8))
    record.update(status='ok', height=shape[0], width=shape[1],
                  eligibility_npz=str(dest), **counts)
    return record

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', default=r'E:\Flood_AI\results\spacenet8_mask_audit\step29_report.json')
    ap.add_argument('--out', default=r'E:\Flood_AI\results\spacenet8_supervision_eligibility')
    ap.add_argument('--all', action='store_true', help='Process all records (default first 5 per region)')
    ap.add_argument('--max-per-region', type=int, default=5, help='Sample size per region; 0 means all')
    args = ap.parse_args()
    source_path = Path(args.report)
    if not source_path.is_file():
        raise SystemExit('Missing Step 29 report: ' + str(source_path))
    original = json.loads(source_path.read_text(encoding='utf-8'))
    records = original.get('records', [])
    if not records:
        raise SystemExit('Step 29 report contains no records')
    max_n = 0 if args.all else args.max_per_region
    used = Counter()
    selected = []
    for rec in records:
        region = rec.get('region', '')
        if max_n == 0 or used[region] < max_n:
            selected.append(rec)
            used[region] += 1
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, rec in enumerate(selected, 1):
        try:
            result = process(rec, outdir)
        except Exception as exc:
            result = {'region':rec.get('region',''), 'label':rec.get('label',''),
                      'status':'failed', 'error':f'{type(exc).__name__}: {exc}'}
        results.append(result)
        if idx % 50 == 0 or idx == len(selected):
            print(f'Processed {idx}/{len(selected)}')
    totals = defaultdict(lambda: defaultdict(int))
    for rec in results:
        if rec['status'] == 'ok':
            for k,v in rec.items():
                if k.endswith('_pixels'): totals[rec['region']][k] += v
    summary = {
        'mode':'eligibility_masks_not_final_semantic_training_labels',
        'source_step29_report':str(source_path),
        'source_report_records':len(records),
        'selected_records':len(selected),
        'status_counts':dict(Counter(rec['status'] for rec in results)),
        'region_totals':{k:dict(v) for k,v in totals.items()},
        'label_semantics':{
            'building_flood':'1=explicit yes; 0=explicit no; 255=ignore',
            'road_flood':'1=explicit yes centerline; 0=explicit no centerline; 255=ignore',
            'building_presence':'1=annotated building; 255=background unverified',
            'road_line_presence':'1=annotated road centerline; 255=background unverified',
            'ambiguity_mask':'1=conflicting object or flood-status labels; 0=not flagged',
        },
        'limitations':[
            'Absence of a mask annotation is not an explicit negative.',
            'Road labels are centerlines, not measured road surfaces.',
            'Flood-water label cannot be generated from these layers.',
            'Missing statuses and conflict pixels are excluded.',
            'No geographic train/validation/test split or coregistration claim is made.',
            'Building and road flood tasks have extremely few explicit negative labels.',
        ],
    }
    (outdir / 'step32_summary.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
    (outdir / 'step32_details.json').write_text(json.dumps(results,indent=2), encoding='utf-8')
    cols = ['region','label','status','height','width','eligibility_npz',
            'building_yes_eligible_pixels','building_no_eligible_pixels',
            'road_yes_eligible_pixels','road_no_eligible_pixels',
            'building_presence_positive_pixels','road_line_presence_positive_pixels',
            'building_unknown_source_pixels','road_unknown_source_pixels',
            'ambiguous_pixels','building_road_overlap_pixels',
            'building_status_conflict_pixels','road_status_conflict_pixels','error','warnings']
    with (outdir/'step32_per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        writer.writeheader()
        for record in results:
            r = dict(record)
            r['warnings'] = ';'.join(r.get('warnings',[]))
            writer.writerow(r)
    print(json.dumps({'selected_records':len(selected), 'status_counts':summary['status_counts'],
                      'region_totals':summary['region_totals']},indent=2))
    print('Report:',outdir/'step32_summary.json')

if __name__ == '__main__':
    main()
