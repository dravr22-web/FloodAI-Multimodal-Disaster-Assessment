#!/usr/bin/env python3
"""Step 47: create a reproducible, explicitly PROVISIONAL SpaceNet 8 experiment lock.

Does not train, access image pixels, or approve publication-grade splits.
Creates SHA256-pinned source/tiles partitions and a protocol memo.

Usage: python step47_protocol_lock.py
       python step47_protocol_lock.py --root E:\\Flood_AI
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROLES = ('development_train_candidate','development_validation_candidate',
         'geographically_external_test_candidate','holdout_unassigned')
SHORT = {'development_train_candidate':'train', 'development_validation_candidate':'validation',
         'geographically_external_test_candidate':'external_test', 'holdout_unassigned':'unassigned'}

def load_json(p):
    with p.open(encoding='utf-8-sig') as f: return json.load(f)
def rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()
def write_json(p,data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n',encoding='utf-8')
def write_csv(p, data, keys):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(data)

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--out',type=Path,default=None)
    a=ap.parse_args(argv)
    d=a.root/'results'
    paths={
      'roles':d/'spacenet8_group_coverage'/'step35_per_image_candidates.csv',
      'tiles':d/'spacenet8_step38_tiles'/'step38_tile_manifest.csv',
      'step44':d/'spacenet8_step44_epochs'/'step44_report.json',
      'step45':d/'spacenet8_step45_protocol'/'step45_protocol_report.json',
      'step46':d/'spacenet8_step46_provenance'/'step46_provenance_report.json',
    }
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing: ap.error('Missing inputs: '+'; '.join(missing))
    r44,r45,r46=(load_json(paths[k]) for k in ('step44','step45','step46'))
    role_rows=rows(paths['roles']);tile_rows=rows(paths['tiles'])
    errors=[]; warnings=[]
    if r44.get('status')!='PASS_ENGINEERING_ONLY':errors.append('Step44 engineering pass not confirmed')
    if r45.get('status')!='AUDIT_COMPLETED_NOT_APPROVED':errors.append('Unexpected Step45 audit status')
    if r46.get('status')!='EVIDENCE_REVIEW_REQUIRED':errors.append('Unexpected Step46 provenance status')
    if r45.get('connected_components_crossing_roles'):errors.append('Geographic groups cross partitions')
    if r46.get('train_validation_bounding_rectangle_overlap_count')!=0:errors.append('Train/validation bounding-box overlap')
    if r45.get('scientific_gates',{}).get('publication_grade_train_validation_test_approved') is True:
        errors.append('Unexpected scientific approval flag; manual review required')
    if r46.get('scientific_decision',{}).get('acquisition_independent_train_validation_verified') is True:
        errors.append('Unexpected acquisition independence claim; manual review required')
    identities={}; groups=defaultdict(set)
    for row in role_rows:
        key=(row.get('region','').strip(),row.get('label','').strip())
        role=row.get('candidate_role','').strip()
        if not all(key) or role not in ROLES or key in identities:
            errors.append(f'Duplicate/invalid role source {key!r}: {role!r}');continue
        identities[key]=row; gid=row.get('zero_m_group_id','').strip()
        if not gid: errors.append(f'Missing geographic group for {key}')
        groups[(key[0],gid)].add(role)
    crossing=[str(k) for k,v in groups.items() if len(v)>1]
    if crossing:errors.append(f'Groups crossing partitions: {crossing[:4]}')
    if not tile_rows or 'source_label' not in tile_rows[0]:
        errors.append('Step38 tile manifest missing required source_label column')
    if not role_rows or 'label' not in role_rows[0]:
        errors.append('Step35 source-role table missing required label column')
    tile_counts=Counter(); missing_tiles=0; duplicate_tiles=0; tile_keys=set(); splits=[]
    for row in tile_rows:
        key=(row.get('region','').strip(),row.get('source_label','').strip())
        src=identities.get(key)
        if src is None:missing_tiles+=1;continue
        role=src['candidate_role'].strip()
        # Preserve actual step38 manifest fields, plus an explicit role.
        identifier=tuple(sorted(row.items()))
        if identifier in tile_keys:duplicate_tiles+=1
        tile_keys.add(identifier)
        tile_counts[role]+=1
        splits.append(dict(row, protocol_role=SHORT[role], source_group_id=src.get('zero_m_group_id',''),
                           source_prefix=src.get('post_filename_prefix',''),
                           role_scientifically_approved='false'))
    if missing_tiles:errors.append(f'{missing_tiles} tiles without source role (join: region + source_label -> region + label)')
    if duplicate_tiles:errors.append(f'{duplicate_tiles} duplicate tile rows')
    if len(identities)!=801:errors.append(f'Expected 801 sources; found {len(identities)}')
    if len(tile_rows)!=4974:errors.append(f'Expected 4974 tile rows; found {len(tile_rows)}')
    expected={'development_train_candidate':2676,'development_validation_candidate':1005,
              'geographically_external_test_candidate':1272,'holdout_unassigned':21}
    if dict(tile_counts)!=expected:errors.append(f'Candidate role counts changed: {dict(tile_counts)}')
    if r46.get('tiff_metadata_stats',{}).get('has_identity_fields')==0:
        warnings.append('TIFF metadata lacks independently verifiable acquisition identities')
    if r46.get('prefixes_crossing_roles'):
        warnings.append('Acquisition-like filename prefix crosses train and validation groups')
    if not r45.get('scientific_gates',{}).get('strict_binary_flood_classification_supported',False):
        warnings.append('Strict binary flood training/evaluation lacks sufficient verified negative labels')
    out=a.out or d/'spacenet8_step47_protocol_lock';out.mkdir(parents=True,exist_ok=True)
    input_hashes={k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()}
    manifest_fields=list(tile_rows[0].keys())+['protocol_role','source_group_id','source_prefix','role_scientifically_approved'] if tile_rows else []
    if not errors:
        for role in ('train','validation','external_test','unassigned'):
            part=[r for r in splits if r['protocol_role']==role]
            write_csv(out/f'step47_{role}_tiles.csv',part,manifest_fields)
        source_fields=list(role_rows[0].keys()) if role_rows else []
        write_csv(out/'step47_source_roles.csv',role_rows,source_fields)
    report={
      'stage':47,'utc':datetime.now(timezone.utc).isoformat(),
      'status':'PROVISIONAL_GEOGRAPHIC_PROTOCOL_LOCK_CREATED' if not errors else 'BLOCKED_INPUT_INCONSISTENCY',
      'scientific_publication_split_approved':False,
      'allowed_workflow':'Exploratory/geographically-blocked benchmark-style training and model development only',
      'prohibited_claims':['acquisition-independent Louisiana validation','strict verified-negative flood classification',
                            'external-domain generalization before one-time Germany evaluation',
                            'water-body segmentation from SpaceNet 8 four-channel damage masks'],
      'external_test_policy':'Do not load Germany external_test tiles for training, validation, checkpoint selection, tuning or debugging; one-time use only after model and protocol frozen.',
      'primary_target':'Four-channel SpaceNet8 benchmark-style flooded/nonflooded building and road masks; missing flood status convention disclosed, not verified negative.',
      'secondary_target':'Strict evidence masks used for descriptive annotation-coverage/sensitivity analysis only; conventional binary specificity not supported.',
      'acquisition_independence_verified':False,
      'geographic_overlap_found':False if not errors else None,
      'image_source_counts':dict(Counter(r['candidate_role'] for r in identities.values())),
      'tile_counts':dict(tile_counts),
      'source_count':len(identities),'tile_count':len(tile_rows),
      'input_sha256':input_hashes,'warnings':warnings,'errors':errors,
      'next_decision':'Document acquisition provenance or explicitly acknowledge same-acquisition geographic validation; independent source-region testing is Germany and must remain untouched.'
    }
    if not errors:
        report['output_sha256']={p.name:sha(p) for p in sorted(out.glob('step47_*_tiles.csv'))}
        report['output_sha256']['step47_source_roles.csv']=sha(out/'step47_source_roles.csv')
    write_json(out/'step47_protocol_report.json',report)
    memo=f'''# Step 47 — Provisional geospatial experiment protocol\n\n**Status:** {report['status']}\n\n**Approval:** NOT approved for publication-grade acquisition-independent validation.\n\n## Data\n\n- Sources: {len(identities)}; tiles: {len(tile_rows)}.\n- Louisiana geographic train: {tile_counts['development_train_candidate']} tiles.\n- Louisiana geographic validation: {tile_counts['development_validation_candidate']} tiles.\n- Germany external test: {tile_counts['geographically_external_test_candidate']} tiles; LOCKED and untouched.\n- Unassigned: {tile_counts['holdout_unassigned']} tiles; excluded.\n\n## Target definitions\n\nPrimary: benchmark-style four-channel classes (nonflooded building, flooded building, nonflooded road, flooded road). Missing status is mapped using a benchmark convention, not verified flood absence. Secondary: strict evidence masks for label-coverage analysis, not binary accuracy without verified negatives.\n\n## Split interpretation\n\nGeographic components and image bounds do not cross Louisiana train/validation roles, but the shared source-image prefix and absent TIFF acquisition metadata prevent verified acquisition independence. All results from this partition must be explicitly called geographically blocked and potentially same-acquisition. Germany is reserved for one-time external-domain evaluation only after training design, thresholds and checkpoint are frozen.\n\n## Permitted next action\n\nExploratory training on the **train** CSV with checkpoint selection on the **validation** CSV, labelled provisional, using the fixed hashes recorded in the JSON report. No Germany images may be used for tuning. Do not make publication-level generalization claims until final provenance/protocol review.\n\n## Warnings\n'''+''.join(f'- {w}\n' for w in warnings)+('\n## Errors\n'+''.join(f'- {e}\n' for e in errors) if errors else '')
    (out/'Step47_Protocol_Lock.md').write_text(memo,encoding='utf-8')
    print(f'Status: {report["status"]}')
    print('Sources:',len(identities),'Tiles:',len(tile_rows))
    print('Tiles by role:',dict(tile_counts))
    print('External test LOCKED: yes; scientific split approved: no')
    print('Report:',out/'step47_protocol_report.json')
    if errors:
        for e in errors:print('ERROR:',e,file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':sys.exit(main())
