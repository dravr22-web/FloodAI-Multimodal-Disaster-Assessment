#!/usr/bin/env python3
"""Step 37: Read-only SpaceNet8 raw label audit and official-baseline code inspection.

This deliberately DOES NOT interpret flooded=null as a negative or create masks.
"""
import argparse
import collections
import csv
import json
import re
from pathlib import Path

KEYWORDS = re.compile(r'\bflood(?:ed)?\b|non.?flood|rasterize|burn|road_width|line_width|buffer', re.I)


def feature_type(p):
    b = str(p.get('building') or '').strip().lower()
    h = str(p.get('highway') or '').strip().lower()
    if b not in ('', 'none', 'null', 'no', 'false', '0'):
        return 'building'
    if h not in ('', 'none', 'null', 'no', 'false', '0'):
        return 'road'
    return 'unclassified'


def flood_value(p):
    v = p.get('flooded')
    if v is None or str(v).strip().lower() in ('', 'none', 'null', 'nan'):
        return 'missing_or_null'
    if v is True or str(v).strip().lower() in ('yes', 'true', '1'):
        return 'explicit_yes'
    if v is False or str(v).strip().lower() in ('no', 'false', '0'):
        return 'explicit_no'
    return 'other:' + str(v)[:40]


def examine_baseline(repo):
    if not repo:
        return {'available': False, 'note': 'Official baseline not supplied; no conversion rule inferred'}
    root = Path(repo)
    candidates = [root / 'baseline' / 'data_prep' / 'geojson_prep.py',
                  root / 'baseline' / 'data_prep' / 'create_masks.py']
    out = []
    for path in candidates:
        item = {'path': str(path), 'exists': path.is_file(), 'matching_lines': []}
        if path.is_file():
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
            item['matching_lines'] = [{'line': i, 'text': s.strip()[:300]}
                                      for i, s in enumerate(lines, 1) if KEYWORDS.search(s)][:160]
        out.append(item)
    return {'available': all(x['exists'] for x in out), 'files': out,
            'note': 'Matching source lines require human interpretation; not proof null means negative'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step29-report', default=r'E:\Flood_AI\results\spacenet8_mask_audit\step29_report.json')
    ap.add_argument('--out', default=r'E:\Flood_AI\results\step37_official_label_audit')
    ap.add_argument('--baseline-root', default=None,
                    help='Optional folder containing cloned SpaceNetChallenge/SpaceNet8 repository')
    args = ap.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.step29_report)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    records = report['records']
    rows = []
    error_rows = []
    regional = collections.defaultdict(collections.Counter)
    seen = set()
    for rec in records:
        if rec.get('status') != 'ok':
            continue
        region, label = rec['region'], rec['label']
        identifier = (region, label)
        if identifier in seen:
            error_rows.append({'region': region, 'label': label, 'error': 'duplicate mapping record'})
            continue
        seen.add(identifier)
        path = Path(rec['annotation'])
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
            feats = raw['features']
            per = collections.Counter()
            for f in feats:
                props = f.get('properties') or {}
                typ = feature_type(props)
                status = flood_value(props)
                per[(typ, status)] += 1
                regional[region][(typ, status)] += 1
            for (typ, status), n in sorted(per.items()):
                rows.append({'region': region, 'label': label, 'annotation': str(path),
                             'object_type': typ, 'raw_flood_status': status, 'feature_count': n})
        except Exception as exc:
            error_rows.append({'region': region, 'label': label, 'error': str(exc)})
    out_csv = output / 'step37_raw_annotation_counts.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['region', 'label', 'annotation', 'object_type', 'raw_flood_status', 'feature_count'])
        writer.writeheader(); writer.writerows(rows)
    result = {
        'mode': 'read_only_raw_semantics_and_baseline_code_audit',
        'source_records': len(records), 'unique_successfully_read_records': len(seen)-len(error_rows),
        'errors': error_rows,
        'by_region': {region: [{'object_type': k[0], 'status': k[1], 'count': v}
                               for k,v in sorted(counts.items())] for region,counts in sorted(regional.items())},
        'baseline_source_inspection': examine_baseline(args.baseline_root),
        'decisions': {
            'raw_null_as_not_flooded': 'UNRESOLVED_NEEDS_OFFICIAL_RULE',
            'six_class_training': 'NOT_APPROVED',
            'dense_water_labels': 'NOT_AVAILABLE_FROM_THESE_GEOJSONS',
            'road_width': 'NOT_INFERRED',
            'geographic_split': 'NOT_APPROVED'
        },
        'output_csv': str(out_csv)
    }
    out_json = output / 'step37_label_audit.json'
    out_json.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Checked {len(seen)} distinct successful mapping records; {len(error_rows)} errors')
    print('Saved:', out_json)
    print('Saved:', out_csv)
    print('Training labels NOT approved: inspect benchmark conversion code and metadata first.')

if __name__ == '__main__':
    main()
