#!/usr/bin/env python3
"""Step 46 — read-only SpaceNet 8 acquisition provenance audit.

Reads source-role CSV, Step29 source mapping and metadata-only TIFF tags,
never reads raster pixel arrays or opens NPZ tiles. Tests Louisiana development
candidate provenance, shared filename prefixes, and spatial-bounds overlap.

No automatic scientific approval is granted; identical prefix is a warning, not
proof of leakage, and different TIFF tags are not proof of independence.

Run:
  python step46_acquisition_provenance.py
  python step46_acquisition_provenance.py --max-sources 15   # dry audit
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path(r'E:\Flood_AI')
TRAIN='development_train_candidate'
VAL='development_validation_candidate'
HOLD='holdout_unassigned'
TEST='geographically_external_test_candidate'

ID_TERMS = ('acquisition', 'collect', 'capture', 'scene', 'catalog', 'image_id',
            'product_id', 'satellite', 'sensor', 'platform', 'datetime',
            'timestamp', 'date', 'strip', 'view', 'source', 'nitf')
NON_ID_TAGS = ('area_or_point', 'interleave', 'compression', 'resolution',
               'photometric', 'predictor', 'software', 'nodata')


def load_json(p):
    with p.open('r',encoding='utf-8-sig') as h: return json.load(h)


def load_csv(p):
    with p.open('r',encoding='utf-8-sig',newline='') as h: return list(csv.DictReader(h))


def atomic(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(path)


def is_identity_key(key):
    k=key.lower().replace('-', '_')
    return any(t in k for t in ID_TERMS) and not any(t in k for t in NON_ID_TAGS)


def norm_value(v):
    return re.sub(r'\s+',' ',str(v)).strip()[:400]


def metadata_for(path):
    """Inspect only TIFF header/tags and bounding box. No pixel reads."""
    import rasterio
    from rasterio.warp import transform_bounds
    obj={'exists':path.is_file(),'path':str(path),'metadata_read_ok':False,
         'identity_fields':{},'metadata_field_count':0,'bounds_wgs84':None}
    if not path.is_file():
        obj['error']='TIFF file missing'; return obj
    try:
        with rasterio.open(path) as ds:
            obj.update(metadata_read_ok=True,driver=ds.driver,width=ds.width,
                       height=ds.height,band_count=ds.count,crs=str(ds.crs),
                       georeference_is_present=bool(ds.crs))
            tags={}
            try:
                tags.update({str(k):norm_value(v) for k,v in ds.tags().items()})
            except Exception: pass
            for ns in ds.tag_namespaces():
                if ns.lower() in ('image_structure','default'): continue
                try:
                    for k,v in ds.tags(ns=ns).items(): tags[f'{ns}:{k}']=norm_value(v)
                except Exception: pass
            obj['metadata_field_count']=len(tags)
            obj['identity_fields']={k:v for k,v in tags.items() if is_identity_key(k) and v}
            if ds.crs:
                try:
                    bounds=transform_bounds(ds.crs,'EPSG:4326',*ds.bounds,densify_pts=7)
                    obj['bounds_wgs84']=[round(float(v),9) for v in bounds]
                except Exception as ex: obj['bounds_error']=str(ex)
    except Exception as ex:
        obj['error']=f'{type(ex).__name__}: {ex}'
    return obj


def rect_intersects(a,b,eps=1e-9):
    if not a or not b: return False
    return (min(a[2],b[2])-max(a[0],b[0])>eps and
            min(a[3],b[3])-max(a[1],b[1])>eps)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    ap.add_argument('--roles',type=Path,default=None)
    ap.add_argument('--source-report',type=Path,default=None)
    ap.add_argument('--step45-report',type=Path,default=None)
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--max-sources',type=int,default=0,help='0=all Louisiana records; nonzero=diagnostic only')
    args=ap.parse_args()
    root=args.root
    roles_path=args.roles or root/'results'/'spacenet8_group_coverage'/'step35_per_image_candidates.csv'
    s29_path=args.source_report or root/'results'/'spacenet8_mask_audit'/'step29_report.json'
    s45_path=args.step45_report or root/'results'/'spacenet8_step45_protocol'/'step45_protocol_report.json'
    out=args.out or root/'results'/'spacenet8_step46_provenance'
    for p in (roles_path,s29_path,s45_path):
        if not p.is_file(): ap.error('Missing required input: '+str(p))
    try: import rasterio
    except ImportError: ap.error('rasterio is required: conda install -c conda-forge rasterio')
    role_rows=load_csv(roles_path)
    r29=load_json(s29_path)
    r45=load_json(s45_path)
    if not isinstance(r29,dict) or not isinstance(r29.get('records'),list):
        ap.error('Step29 report must have a records list; use full --all Step29 report')
    if r45.get('stage')!=45: ap.error('The protocol report does not identify Step45')
    role_by_key={}; errors=[]; warnings=[]
    for r in role_rows:
        key=(r.get('region','').strip(),r.get('label','').strip())
        if not all(key) or key in role_by_key: errors.append('Duplicate/blank role: '+str(key))
        else: role_by_key[key]=r
    s29_by_key={}
    for r in r29['records']:
        key=(str(r.get('region','')).strip(),str(r.get('label','')).strip())
        if key in s29_by_key: errors.append('Duplicate source: '+str(key))
        else: s29_by_key[key]=r
    missing=sorted(set(role_by_key)-set(s29_by_key))
    if missing: errors.append(f'{len(missing)} candidate sources missing from Step29 report; rerun Step29 --all')
    selected=[]
    for key,r in role_by_key.items():
        if key[0]!='Louisiana_East': continue  # preserve external test: no Germany TIFF opened
        if key not in s29_by_key: continue
        selected.append((key,r,s29_by_key[key]))
    selected.sort(key=lambda v:(v[1].get('candidate_role',''),v[0][1]))
    if args.max_sources>0: selected=selected[:args.max_sources]
    if not selected: errors.append('No Louisiana candidates were matched')
    rows=[]; role_meta=defaultdict(list); groups=defaultdict(set); prefixes=defaultdict(set)
    for (region,label),role,rec in selected:
        raw_path=rec.get('post_image') or rec.get('post')
        if not raw_path:
            errors.append(f'Missing post-event path for {region}/{label}'); continue
        path=Path(raw_path)
        meta=metadata_for(path)
        cand_role=role.get('candidate_role','').strip()
        prefix=path.stem.split('_')[0]
        expected_prefix=role.get('post_filename_prefix','').strip()
        if expected_prefix and expected_prefix!=prefix:
            errors.append(f'Prefix mismatch for {label}: Step35={expected_prefix}, actual={prefix}')
        item={'region':region,'label':label,'candidate_role':cand_role,
              'group_id':role.get('zero_m_group_id',''),'post_filename':path.name,
              'post_prefix':prefix,'metadata':meta}
        rows.append(item); role_meta[cand_role].append(item)
        groups[(region,role.get('zero_m_group_id',''))].add(cand_role)
        prefixes[(region,prefix)].add(cand_role)
        if not meta['metadata_read_ok']:
            errors.append(f'TIFF metadata failed for {label}: {meta.get("error","unknown")}')
    # For each identity field, look for both repeat and contradiction between roles.
    # Neither observation alone establishes independence of acquisitions.
    collisions=[]; cross_role_identity=[]
    idx=defaultdict(lambda:defaultdict(set))
    for item in rows:
        for k,v in item['metadata']['identity_fields'].items():
            idx[k][v].add(item['candidate_role'])
    for k,by_value in sorted(idx.items()):
        for value,rr in sorted(by_value.items()):
            if len(rr)>1: cross_role_identity.append({'field':k,'value':value,'roles':sorted(rr)})
    for (region,prefix),rr in sorted(prefixes.items()):
        if len(rr)>1:
            collisions.append({'region':region,'prefix':prefix,'roles':sorted(rr),
                               'interpretation':'Potentially shared acquisition identifier; not proof of pixel leakage'})
    crossing_groups=[{'region':r,'group_id':g,'roles':sorted(rr)}
                     for (r,g),rr in sorted(groups.items()) if len(rr)>1]
    if crossing_groups: errors.append('Geographic connected groups cross roles')
    # Compare source rectangles only between development train and val for confirmation.
    train=role_meta.get(TRAIN,[]); val=role_meta.get(VAL,[])
    box_overlaps=[]; box_pairs_checked=0; missing_bounds=0
    for a in train:
        ba=a['metadata']['bounds_wgs84']
        for b in val:
            bb=b['metadata']['bounds_wgs84']
            if not ba or not bb: missing_bounds+=1; continue
            box_pairs_checked+=1
            if rect_intersects(ba,bb):
                box_overlaps.append({'train':a['label'],'validation':b['label']})
    if box_overlaps: warnings.append('Train/validation bounding boxes overlap; investigate images')
    if collisions: warnings.append('Filename prefixes cross candidate roles; acquisition provenance unresolved')
    if cross_role_identity: warnings.append('TIFF acquisition-like metadata values occur in multiple roles; interpretation requires source documentation')
    if not any(x['metadata']['identity_fields'] for x in rows):
        warnings.append('No acquisition-identifying TIFF metadata fields were found')
    if args.max_sources: warnings.append('PARTIAL run: results must not be interpreted as a full audit')
    if r45.get('scientific_gates',{}).get('publication_grade_train_validation_test_approved') is True:
        warnings.append('Step45 report claims approval unexpectedly; verify source')
    metadata_stats=Counter()
    for item in rows:
        m=item['metadata']
        metadata_stats['inspected']+=1
        metadata_stats['opened']+=int(m['metadata_read_ok'])
        metadata_stats['has_identity_fields']+=int(bool(m['identity_fields']))
        metadata_stats['has_bounds']+=int(bool(m['bounds_wgs84']))
    # Conservative: no inference that same prefix == same acquisition OR that different groups guarantee independence.
    status='AUDIT_BLOCKED' if errors else ('PARTIAL_DIAGNOSTIC' if args.max_sources else 'EVIDENCE_REVIEW_REQUIRED')
    report={'stage':46,'utc':datetime.now(timezone.utc).isoformat(),'status':status,
            'mode':'READ_ONLY_METADATA_PROVENANCE_AUDIT',
            'does_not_read_pixel_arrays':True,'germany_external_test_images_opened':False,
            'inputs':{'roles':str(roles_path),'step29':str(s29_path),'step45':str(s45_path)},
            'total_candidate_sources':len(role_by_key),'step29_sources':len(s29_by_key),
            'louisiana_sources_inspected':len(rows),
            'source_roles_inspected':{k:len(v) for k,v in sorted(role_meta.items())},
            'tiff_metadata_stats':dict(metadata_stats),
            'prefixes_crossing_roles':collisions,
            'identity_values_crossing_roles':cross_role_identity[:100],
            'identity_value_crossing_count':len(cross_role_identity),
            'connected_groups_crossing_roles':crossing_groups,
            'train_validation_bounds_pairs_checked':box_pairs_checked,
            'train_validation_bounds_pairs_missing':missing_bounds,
            'train_validation_bounding_rectangle_overlap_count':len(box_overlaps),
            'train_validation_bounding_rectangle_overlap_examples':box_overlaps[:30],
            'scientific_decision':{
                'geographic_component_exclusivity':not bool(crossing_groups),
                'same_acquisition_provenance_ruled_out':False,
                'acquisition_independent_train_validation_verified':False,
                'strict_binary_flood_training_supported':False,
                'benchmark_defined_targets_permitted_with_caveats':True,
                'scientific_split_approved':False},
            'errors':errors[:100],'warnings':warnings[:100],
            'next_actions':[
                'Find vendor/source acquisition identifiers or official scene metadata to determine whether the shared prefix denotes a single collect or multiple independent captures.',
                'Until provenance is established, treat Louisiana validation as geographic-blocked but potentially same-acquisition; report this limitation.',
                'For a stronger domain-generalization claim, reserve Germany for one-time external evaluation only after model/hyperparameters are frozen.',
                'Do not promote null flood statuses to verified negatives; explicitly define the benchmark label convention.',
                'Do not report publication-grade metrics based solely on an engineering split without reviewed protocol.'
            ]}
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/'step46_provenance_report.json',json.dumps(report,indent=2,ensure_ascii=False))
    with (out/'step46_source_metadata.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=['region','label','candidate_role','group_id','post_filename','post_prefix',
                                      'tiff_exists','tiff_read_ok','crs','width','height','bounds_wgs84','identity_fields'])
        w.writeheader()
        for r in rows:
            m=r['metadata']
            w.writerow({**{k:r[k] for k in ('region','label','candidate_role','group_id','post_filename','post_prefix')},
                        'tiff_exists':m['exists'],'tiff_read_ok':m['metadata_read_ok'],
                        'crs':m.get('crs',''),'width':m.get('width',''),'height':m.get('height',''),
                        'bounds_wgs84':json.dumps(m.get('bounds_wgs84')),
                        'identity_fields':json.dumps(m['identity_fields'],sort_keys=True)})
    memo='\n'.join([
        '# Step 46 — Acquisition provenance decision','',
        f'**Status: {status}. Scientific approval: NOT GRANTED.**','',
        f'- Louisiana TIFF headers inspected: {len(rows)}',
        f'- Development train/validation bbox pairs checked: {box_pairs_checked}',
        f'- Overlapping bounding rectangles: {len(box_overlaps)}',
        f'- Filename prefixes crossing roles: {len(collisions)}',
        f'- Matching metadata identity values across roles: {len(cross_role_identity)}',
        '- No German external-test images were opened.','',
        '## Interpretation','',
        'Different geographic components show spatial separation, not necessarily acquisition independence.',
        'A shared imagery prefix is not by itself evidence of spatial data leakage.',
        'Metadata headers without a dated vendor scene ID cannot establish independent captures.',
        'Benchmark null-to-nonflood label convention must be transparently declared.',
        'Strict yes/no classification is not supported by available verified negatives.','',
        '## Next evidence required','',
        'Locate acquisition/scene provenance from the SpaceNet 8 source or its metadata.',
        'Choose and document the limited geographic validation claim.',
        'Keep Germany locked until the final one-time test.',''])
    atomic(out/'Step46_Provenance_Decision.md',memo)
    print('Step46:',status)
    print('Louisiana metadata inspected:',len(rows),'of',len(role_by_key),'total region-wide candidate rows')
    print('Cross-role prefixes:',len(collisions),'| Metadata identities:',len(cross_role_identity))
    print('Train/validation rectangle overlaps:',len(box_overlaps),'| Checked pairs:',box_pairs_checked)
    print('Scientific split approved: NO')
    print('Report:',out/'step46_provenance_report.json')

if __name__=='__main__': main()
