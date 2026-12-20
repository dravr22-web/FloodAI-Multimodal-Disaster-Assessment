#!/usr/bin/env python3
"""Step 45 — read-only SpaceNet 8 candidate-split and label-protocol gate.

Never assigns approved splits or trains models. Joins Step35 per-image
candidate roles to the Step38 manifest, confirms Step44 evidence, and audits
connected groups, source overlap, prefix cross-role risks, strict labels,
and tile class coverage. Produces JSON, CSV and a Markdown decision memo.

Run: python step45_protocol_gate.py
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r'E:\Flood_AI\results')
TRAIN = 'development_train_candidate'
VAL = 'development_validation_candidate'
TEST = 'geographically_external_test_candidate'
HOLD = 'holdout_unassigned'
ROLES = (TRAIN, VAL, TEST, HOLD)
COUNT_FIELDS = ('building_yes_eligible_pixels','building_no_eligible_pixels',
                'road_yes_eligible_pixels','road_no_eligible_pixels',
                'building_unknown_source_pixels','road_unknown_source_pixels',
                'ambiguous_pixels')
TILE_COUNT_FIELDS = ('eligible_strict_positive_building','eligible_strict_negative_building',
                     'eligible_strict_positive_road','eligible_strict_negative_road',
                     'baseline_nonflood_building','baseline_flood_building',
                     'baseline_nonflood_road','baseline_flood_road')


def csv_rows(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def integer(row, field):
    value = int(row.get(field, ''))
    if value < 0:
        raise ValueError(f'Negative {field}: {row}')
    return value


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roles', type=Path, default=ROOT/'spacenet8_group_coverage'/'step35_per_image_candidates.csv')
    p.add_argument('--tiles', type=Path, default=ROOT/'spacenet8_step38_tiles'/'step38_tile_manifest.csv')
    p.add_argument('--step35-report', type=Path, default=ROOT/'spacenet8_group_coverage'/'step35_coverage_audit.json')
    p.add_argument('--step44-report', type=Path, default=ROOT/'spacenet8_step44_epochs'/'step44_report.json')
    p.add_argument('--out', type=Path, default=ROOT/'spacenet8_step45_protocol')
    a = p.parse_args()
    for f in (a.roles,a.tiles,a.step35_report,a.step44_report):
        if not f.is_file():
            p.error(f'Input file does not exist: {f}')
    errors, warnings = [], []
    role_rows = csv_rows(a.roles)
    tile_rows = csv_rows(a.tiles)
    s35 = json.loads(a.step35_report.read_text(encoding='utf-8'))
    s44 = json.loads(a.step44_report.read_text(encoding='utf-8'))
    role_index = {}
    source_by_role = defaultdict(set)
    groups = defaultdict(set)
    prefix_roles = defaultdict(set)
    prefix_groups = defaultdict(set)
    by_role = {r: Counter() for r in ROLES}
    per_source_tiles = Counter()
    tile_points = set()
    for row in role_rows:
        key = (row.get('region','').strip(),row.get('label','').strip())
        role = row.get('candidate_role','').strip()
        if not all(key) or key in role_index or role not in ROLES:
            errors.append(f'Invalid/duplicate role source: {key}, {role}')
            continue
        gid = row.get('zero_m_group_id','').strip()
        prefix = row.get('post_filename_prefix','').strip()
        if not gid: errors.append(f'Missing connected-component id: {key}')
        if not prefix: warnings.append(f'Missing acquisition-like prefix: {key}')
        role_index[key] = row
        source_by_role[role].add(key)
        groups[(key[0],gid)].add(role)
        prefix_roles[(key[0],prefix)].add(role)
        prefix_groups[(key[0],prefix)].add(gid)
        by_role[role]['sources'] += 1
        for f in COUNT_FIELDS:
            try: by_role[role][f] += integer(row,f)
            except Exception as ex: errors.append(str(ex))
    for row in tile_rows:
        key = (row.get('region','').strip(),row.get('source_label','').strip())
        if key not in role_index:
            errors.append(f'Tile source missing from Step35: {key}')
            continue
        role = role_index[key]['candidate_role'].strip()
        by_role[role]['tiles'] += 1
        per_source_tiles[key] += 1
        ident = (key,row.get('x'),row.get('y'))
        if ident in tile_points: errors.append(f'Duplicate tile coordinates: {ident}')
        tile_points.add(ident)
        for f in TILE_COUNT_FIELDS:
            try: by_role[role][f] += integer(row,f)
            except Exception as ex: errors.append(str(ex))
    if set(per_source_tiles) != set(role_index):
        errors.append(f'{len(set(role_index)-set(per_source_tiles))} role sources lack tiles; '
                      f'{len(set(per_source_tiles)-set(role_index))} tile sources lack roles')
    if len(role_index)!=801: errors.append(f'Expected 801 source records; saw {len(role_index)}')
    if len(tile_rows)!=4974: warnings.append(f'Expected 4,974 original tiles; saw {len(tile_rows)}')
    if s44.get('status')!='PASS_ENGINEERING_ONLY':
        errors.append(f'Step44 not recorded as PASS_ENGINEERING_ONLY: {s44.get("status")}')
    if s44.get('candidate_split_scientifically_approved') is True:
        errors.append('Step44 unexpectedly claims scientific split approval')
    if s35.get('errors'): errors.extend(['Step35: '+str(e) for e in s35['errors']])
    group_cross_role = [dict(region=region,group_id=gid,roles=sorted(rr))
                        for (region,gid),rr in sorted(groups.items()) if len(rr)>1]
    prefix_cross_role = [dict(region=region,prefix=prefix,roles=sorted(rr),
                              connected_group_count=len(prefix_groups[(region,prefix)]))
                         for (region,prefix),rr in sorted(prefix_roles.items()) if len(rr)>1]
    if group_cross_role: errors.append('Geographic connected component assigned to multiple roles')
    if prefix_cross_role: warnings.append('Image filename prefixes cross provisional roles: acquisition identity unknown')
    for r in (TRAIN,VAL,TEST):
        if not source_by_role[r]: errors.append('Candidate role empty: '+r)
    strict_negative_failures=[]
    for role in (TRAIN,VAL,TEST):
        for category in ('building','road'):
            v=by_role[role][f'{category}_no_eligible_pixels']
            if v==0: strict_negative_failures.append(f'{role}:{category}')
    if strict_negative_failures:
        warnings.append('Literal strict negatives absent for: '+', '.join(strict_negative_failures))
    # Strict yes/no counts are source-grid evidence; tile counts use Step38's own post-grid rasterizer.
    # Do NOT require equality across these independently rasterized grids.
    rowout=[]
    for role in ROLES:
        x={'candidate_role':role}
        x.update(dict(by_role[role]))
        rowout.append(x)
    status='BLOCKED' if errors else 'AUDIT_COMPLETED_NOT_APPROVED'
    scientific_gate={
        'geographic_component_exclusivity': not bool(group_cross_role),
        'all_tiles_mapped_to_sources': not bool(set(per_source_tiles)^set(role_index)),
        'acquisition_identity_independence_verified': False,
        'strict_binary_flood_classification_supported': not bool(strict_negative_failures),
        'benchmark_semantics_may_be_used_if_transparently_declared': True,
        'strict_nulls_can_be_treated_as_verified_negatives': False,
        'external_test_locked_from_experiment': s44.get('external_test_used') is False,
        'publication_grade_train_validation_test_approved': False,
    }
    report={'stage':45,'utc':datetime.now(timezone.utc).isoformat(),'status':status,
            'purpose':'READ_ONLY_PROTOCOL_GATE; NO TRAINING OR TEST SET ACCESS',
            'sources':dict(roles=str(a.roles),tiles=str(a.tiles),step35=str(a.step35_report),step44=str(a.step44_report)),
            'source_records':len(role_index),'tile_records':len(tile_rows),
            'counts_by_candidate_role':rowout,'connected_components_crossing_roles':group_cross_role,
            'filename_prefixes_crossing_roles':prefix_cross_role,
            'strict_negative_shortfalls':strict_negative_failures,
            'scientific_gates':scientific_gate,'errors':errors[:100], 'warnings':warnings[:100],
            'recommended_protocol':[
                'Retain Germany as untouched external-domain candidate until protocol and model selection are frozen.',
                'Treat Louisiana groups as geographic candidates only, not as verified acquisition-independent validation.',
                'Seek scene/acquisition metadata or demonstrable cross-scene provenance; a filename prefix alone is insufficient.',
                'Use official four-channel benchmark-style targets ONLY with explicit description of null-to-nonflood convention.',
                'Keep strict evidence labels as a sensitivity/coverage analysis; do not report conventional binary sensitivity/specificity on classes without verified negatives.',
                'Choose validation design and evaluate label leakage/coregistration before any publication-level model fitting.',
                'Do not include geospatial model results as evidence of water-inundation segmentation or full multimodal flood triage.'
            ]}
    a.out.mkdir(parents=True,exist_ok=True)
    atomic_write(a.out/'step45_protocol_report.json',json.dumps(report,indent=2))
    cols=['candidate_role','sources','tiles',*COUNT_FIELDS,*TILE_COUNT_FIELDS]
    with (a.out/'step45_role_counts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(rowout)
    memo=[
        '# Step 45 — SpaceNet 8 protocol decision memo', '',
        f'**Technical audit:** {status}. **Scientific split approval: NO.**', '',
        '## Candidate allocations', '',
        '| Role | Sources | Tiles | Explicit building no pixels | Explicit road no pixels |',
        '|---|---:|---:|---:|---:|'
    ]
    for x in rowout:
        memo.append(f"| {x['candidate_role']} | {x.get('sources',0)} | {x.get('tiles',0)} | {x.get('building_no_eligible_pixels',0)} | {x.get('road_no_eligible_pixels',0)} |")
    memo.extend(['','## Scientific decision', '',
                 '- **Geographic group integrity:** '+('PASS' if not group_cross_role else 'FAIL'),
                 '- **Cross-role acquisition prefixes:** '+str(len(prefix_cross_role))+' (not verified independent scenes)',
                 '- **Strict binary flooded-versus-nonflooded evaluation:** BLOCKED by negative-label coverage',
                 '- **Benchmark convention:** usable as a benchmark-style proxy only if its null-label treatment is disclosed',
                 '- **Germany external candidate:** keep untouched until the evaluation protocol is signed off',
                 '', '## Required decisions before full training', ''])
    for i,item in enumerate(report['recommended_protocol'],1):memo.append(f'{i}. {item}')
    memo.extend(['','This document does not approve splits, model accuracy, or manuscript results.',''])
    atomic_write(a.out/'Step45_Protocol_Decision.md','\n'.join(memo))
    print('STEP 45',status)
    for x in rowout: print(f"  {x['candidate_role']}: {x.get('sources',0)} sources, {x.get('tiles',0)} tiles")
    print('Cross-role prefixes:',len(prefix_cross_role),'| Cross-role geographic groups:',len(group_cross_role))
    print('Strict negative shortfalls:',len(strict_negative_failures))
    print('Scientific split approved: NO')
    print('Report:',a.out/'step45_protocol_report.json')
    if errors:
        for e in errors[:12]: print('ERROR:',e,file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':
    sys.exit(main())
