#!/usr/bin/env python3
"""Step 35: SpaceNet 8 group supervision coverage & acquisition-prefix leakage audit.

Requires Step 34 groups-by-threshold CSV, Step 32 per-image CSV, Step 29 report.
Does not create or approve training splits. No geographic or pixel-data changes.

Candidate under evaluation only:
  Louisiana-East largest 0m connected group -> development_train_candidate
  Louisiana-East second-largest 0m group -> development_validation_candidate
  Germany (all) -> geographically_external_test_candidate
  Remaining Louisiana groups -> holdout_unassigned

The candidate is NOT approved even if some checks pass. Shared acquisition prefixes,
missing negative supervision, and feature-level alignment remain independent issues.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r'E:\Flood_AI\results')
COUNT_COLUMNS = (
    'building_yes_eligible_pixels', 'building_no_eligible_pixels',
    'road_yes_eligible_pixels', 'road_no_eligible_pixels',
    'building_presence_positive_pixels', 'road_line_presence_positive_pixels',
    'building_unknown_source_pixels', 'road_unknown_source_pixels',
    'ambiguous_pixels',
)

def read_csv(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def to_count(row, name):
    try:
        value = int(row.get(name, ''))
        if value < 0:
            raise ValueError('negative')
        return value
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {name} for {row.get('region')} / {row.get('label')}") from exc

def key(row):
    return row.get('region', '').strip(), row.get('label', '').strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step34-groups', type=Path, default=ROOT/'spacenet8_geographic_diagnostics'/'step34_groups_by_threshold.csv')
    parser.add_argument('--step32-per-image', type=Path, default=ROOT/'spacenet8_supervision_eligibility'/'step32_per_image.csv')
    parser.add_argument('--step29-report', type=Path, default=ROOT/'spacenet8_mask_audit'/'step29_report.json')
    parser.add_argument('--out', type=Path, default=ROOT/'spacenet8_group_coverage')
    args = parser.parse_args()
    for p in (args.step34_groups, args.step32_per_image, args.step29_report):
        if not p.is_file():
            parser.error(f'Missing required source: {p}')
    geo_all = read_csv(args.step34_groups)
    eligibility = read_csv(args.step32_per_image)
    step29 = json.loads(args.step29_report.read_text(encoding='utf-8'))
    geos = [r for r in geo_all if abs(float(r['gap_meters'])) < 1e-9]
    if not geos:
        parser.error('No zero-metre geographic groups in Step 34 CSV')

    errors = []
    geo_by_key = {}
    groups = defaultdict(list)
    for r in geos:
        k = key(r)
        if k in geo_by_key:
            errors.append(f'duplicate Step34 record {k}')
        geo_by_key[k] = r
        groups[(r['region'], r['group_id'])].append(k)
    e_by_key = {}
    for r in eligibility:
        k = key(r)
        if k in e_by_key:
            errors.append(f'duplicate Step32 record {k}')
        e_by_key[k] = r
        if r.get('status') != 'ok':
            errors.append(f'Step32 failed {k}')
    p_by_key = {}
    for r in step29.get('records', []):
        k = key(r)
        if k in p_by_key:
            errors.append(f'duplicate Step29 record {k}')
        p_by_key[k] = r
        if r.get('status') != 'ok':
            errors.append(f'Step29 failed {k}')
    common = set(geo_by_key) & set(e_by_key) & set(p_by_key)
    for name, source in [('Step34', geo_by_key), ('Step32', e_by_key), ('Step29', p_by_key)]:
        if len(source) != 801:
            errors.append(f'{name} has {len(source)} unique records (expected 801)')
        missing = set(geo_by_key) | set(e_by_key) | set(p_by_key)
        if missing - set(source):
            errors.append(f'{name} is missing {len(missing - set(source))} records')
    if len(common) != 801:
        errors.append(f'Only {len(common)} records have all three source types')

    # Sort groups deterministically by group size then name; never split a 0m component.
    by_region_groups = defaultdict(list)
    for (region, gid), members in groups.items():
        by_region_groups[region].append((gid, members))
    for reg in by_region_groups:
        by_region_groups[reg].sort(key=lambda item: (-len(item[1]), item[0]))

    role_by_group = {}
    la_groups = by_region_groups.get('Louisiana_East', [])
    de_groups = by_region_groups.get('Germany', [])
    if not la_groups or not de_groups:
        errors.append('Missing Germany or Louisiana_East groups')
    if len(la_groups) >= 2:
        role_by_group[('Louisiana_East', la_groups[0][0])] = 'development_train_candidate'
        role_by_group[('Louisiana_East', la_groups[1][0])] = 'development_validation_candidate'
    else:
        errors.append('Louisiana_East has fewer than two disconnected groups')
    for gid, members in de_groups:
        role_by_group[('Germany', gid)] = 'geographically_external_test_candidate'

    record_rows = []
    group_rows = []
    for region in sorted(by_region_groups):
        for gid, members in by_region_groups[region]:
            role = role_by_group.get((region, gid), 'holdout_unassigned')
            totals = Counter()
            prefix_counts = Counter()
            for k in members:
                if k not in common:
                    continue
                e = e_by_key[k]
                p = p_by_key[k]
                for col in COUNT_COLUMNS:
                    try:
                        totals[col] += to_count(e, col)
                    except ValueError as exc:
                        errors.append(str(exc))
                # Acquisition prefix is only a diagnostic heuristic.
                prefix = Path(p['post_image']).stem.split('_')[0]
                prefix_counts[prefix] += 1
                record_rows.append({
                    'region': region, 'label': k[1], 'zero_m_group_id': gid,
                    'candidate_role': role, 'post_filename_prefix': prefix,
                    **{col: e.get(col, '') for col in COUNT_COLUMNS}
                })
            group_rows.append({
                'region': region, 'group_id': gid, 'candidate_role': role,
                'source_records': len(members), 'distinct_post_filename_prefixes': len(prefix_counts),
                'post_filename_prefixes': ';'.join(sorted(prefix_counts)),
                **{col: totals[col] for col in COUNT_COLUMNS}
            })

    roles = defaultdict(list)
    for row in record_rows:
        roles[row['candidate_role']].append(row)
    role_summary = {}
    for role, rows in sorted(roles.items()):
        count_totals = {col: sum(int(r[col]) for r in rows) for col in COUNT_COLUMNS}
        role_summary[role] = {'source_records': len(rows), **count_totals,
                              'post_filename_prefixes': sorted(set(r['post_filename_prefix'] for r in rows))}

    prefix_roles = defaultdict(lambda: defaultdict(set))
    for row in record_rows:
        prefix_roles[row['post_filename_prefix']][row['candidate_role']].add(row['region'])
    cross_role = [
        {'post_filename_prefix': prefix, 'roles': sorted(roles_),
         'regions_by_role': {role: sorted(v) for role, v in sorted(roles_.items())}}
        for prefix, roles_ in sorted(prefix_roles.items()) if len(roles_) > 1
    ]
    required = ('development_train_candidate', 'development_validation_candidate',
                'geographically_external_test_candidate')
    no_negatives = {role: {
        'building_negative_count': role_summary[role]['building_no_eligible_pixels'],
        'road_negative_count': role_summary[role]['road_no_eligible_pixels']}
        for role in required if role in role_summary}
    report = {
        'status': 'candidate_coverage_audit_only_NOT_APPROVED',
        'zero_meter_group_sizes': {region: [len(m) for _, m in groups_]
                                   for region, groups_ in sorted(by_region_groups.items())},
        'source_unique_records': {'step29': len(p_by_key), 'step32': len(e_by_key),
                                  'step34_zero_meter': len(geo_by_key), 'matched': len(common)},
        'errors': errors,
        'candidate_role_summaries': role_summary,
        'candidate_role_missing': [r for r in required if r not in role_summary],
        'filename_prefix_cross_role_warning': cross_role,
        'negative_supervision_by_role': no_negatives,
        'limitations': [
            'Post-image filename prefix is NOT a verified acquisition scene ID.',
            'Geographic group isolation is based on projected pixel-corner footprints, not content registration.',
            'Group counts and positive-label counts do not prove supervised flood classification is feasible.',
            'Explicit negative-label counts, especially road negatives, may prevent valid binary flood evaluation.',
            'No six-class training labels and no train/validation/test split are approved.',
            'Do not tune on or train using the external-test candidate region.',
            'Step 28 residual alignment report must be reviewed separately.'
        ]
    }
    args.out.mkdir(parents=True, exist_ok=True)
    def csvout(path, rows, columns):
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            w = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
            w.writeheader(); w.writerows(rows)
    csvout(args.out/'step35_group_coverage.csv', group_rows,
           ['region','group_id','candidate_role','source_records',
            'distinct_post_filename_prefixes','post_filename_prefixes', *COUNT_COLUMNS])
    csvout(args.out/'step35_per_image_candidates.csv', record_rows,
           ['region','label','zero_m_group_id','candidate_role','post_filename_prefix', *COUNT_COLUMNS])
    (args.out/'step35_coverage_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Matched records:', len(common), 'Errors:', len(errors))
    for role, info in sorted(role_summary.items()):
        print(f"{role}: records={info['source_records']}, building_yes={info['building_yes_eligible_pixels']}, "
              f"building_no={info['building_no_eligible_pixels']}, road_yes={info['road_yes_eligible_pixels']}, "
              f"road_no={info['road_no_eligible_pixels']}")
    print('Cross-role filename prefixes:', len(cross_role))
    print('Candidate not approved. Review:', args.out/'step35_coverage_audit.json')
    if errors:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
