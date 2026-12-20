#!/usr/bin/env python3
"""Step 36: read-only audit of SpaceNet8 original annotation semantics and acquisition evidence.

Does NOT assign splits, generate labels, or approve training. Python standard library;
optional rasterio to inspect GeoTIFF metadata.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import csv

DEFAULT_ROOT = Path(r'E:\Flood_AI')
STATUS_KEYS = ('flooded', 'flood_status', 'flooding', 'flood')


def read_json(p):
    with p.open('r', encoding='utf-8') as f:
        return json.load(f)


def safe_str(x):
    if x is None: return '<null>'
    if isinstance(x, (dict,list)): return json.dumps(x, sort_keys=True, ensure_ascii=False)[:160]
    return str(x)[:160]


def status_category(v):
    if v is None: return 'missing/null'
    s = str(v).strip().lower()
    if s in ('yes', 'true', '1'): return 'explicit_yes'
    if s in ('no', 'false', '0'): return 'explicit_no'
    if s in ('', 'none', 'null', 'nan', 'unknown', 'unlabeled', 'unlabelled'): return 'unknown/missing'
    return 'other:' + s[:60]


def infer_type(props):
    vals = [safe_str(props.get(k, '')).lower() for k in ('type','feature_type','class','category','building','road','highway')]
    text = ' '.join(vals)
    if 'building' in text: return 'building'
    if 'road' in text or 'highway' in text: return 'road'
    return 'unspecified'


def read_tiff_evidence(p):
    try:
        import rasterio
    except ImportError:
        return {'status': 'rasterio_unavailable'}
    try:
        with rasterio.open(p) as ds:
            tags = ds.tags()
            namespaces = ds.tag_namespaces()
            selected_ns = {}
            for ns in namespaces:
                if any(t in ns.lower() for t in ('image_structure','rpc','tiff','default')):
                    try:
                        selected_ns[ns] = {k: safe_str(v) for k,v in list(ds.tags(ns=ns).items())[:30]}
                    except Exception:
                        pass
            return {'status':'ok','driver':ds.driver,'width':ds.width,'height':ds.height,
                    'crs':str(ds.crs),'band_count':ds.count,
                    'tags':{k:safe_str(v) for k,v in tags.items()}, 'namespaced_tags':selected_ns}
    except Exception as exc:
        return {'status':'failed','error':str(exc)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--limit', type=int, default=0, help='Max source records (0=all).')
    ap.add_argument('--tiff-samples-per-prefix',type=int,default=2)
    args=ap.parse_args()
    root=args.root
    report_path=root/'results'/'spacenet8_mask_audit'/'step29_report.json'
    group_path=root/'results'/'spacenet8_group_coverage'/'step35_coverage_audit.json'
    out=root/'results'/'spacenet8_step36_feasibility'
    out.mkdir(parents=True, exist_ok=True)
    if not report_path.exists(): raise SystemExit('Missing Step29 report: '+str(report_path))
    if not group_path.exists(): raise SystemExit('Missing Step35 report: '+str(group_path))
    r29=read_json(report_path)
    r35=read_json(group_path)
    records=r29.get('records', [])
    if args.limit > 0: records=records[:args.limit]
    keys_by_type=defaultdict(Counter)
    status_by_type=defaultdict(Counter)
    status_raw_by_type=defaultdict(Counter)
    geometric_types=defaultdict(Counter)
    prefix_records=defaultdict(lambda: {'count':0, 'regions':set(), 'files':[], 'post_path':None})
    errors=[]
    raw_rows=[]
    for item in records:
        region=item.get('region','unknown')
        label=item.get('label','')
        annot=Path(item.get('annotation',''))
        post=Path(item.get('post_image') or item.get('post') or '')
        if not annot.is_file():
            errors.append({'region':region,'label':label,'reason':'annotation_missing','path':str(annot)})
            continue
        try:
            annotation=read_json(annot)
            feats=annotation.get('features',[])
            if not isinstance(feats,list): raise ValueError('features is not a list')
        except Exception as e:
            errors.append({'region':region,'label':label,'reason':'annotation_read_failed','detail':str(e)})
            continue
        for feat in feats:
            props=feat.get('properties') or {}
            if not isinstance(props, dict): props={}
            typ=infer_type(props)
            for k in props: keys_by_type[typ][k]+=1
            sk=next((k for k in STATUS_KEYS if k in props), None)
            st=props.get(sk) if sk else None
            status_by_type[typ][status_category(st)]+=1
            status_raw_by_type[typ][safe_str(st)]+=1
            geom=(feat.get('geometry') or {}).get('type','missing')
            geometric_types[typ][geom]+=1
        prefix=post.stem.split('_')[0] if post.name else '<missing_post_path>'
        key=(region,prefix)
        pref=prefix_records[key]
        pref['count']+=1
        pref['regions'].add(region)
        if len(pref['files']) < 3: pref['files'].append(post.name)
        if pref['post_path'] is None: pref['post_path']=post
        raw_rows.append({'region':region,'label':label,'feature_count':len(feats), 'post_prefix':prefix})

    evidence=[]
    # Sample only (all records already audited for filename prefix); no claim these tags prove scene identity.
    for (region,prefix), rec in sorted(prefix_records.items()):
        candidates=[]
        for item in records:
            if item.get('region')!=region: continue
            p=Path(item.get('post_image') or item.get('post') or '')
            if p.stem.split('_')[0]==prefix and p not in candidates:
                candidates.append(p)
            if len(candidates)>=max(0,args.tiff_samples_per_prefix): break
        for p in candidates:
            evidence.append({'region':region,'post_filename_prefix':prefix,'path':str(p),
                             'tiff_metadata':read_tiff_evidence(p) if p.is_file() else {'status':'file_missing'}})

    role_summaries=r35.get('candidate_role_summaries',{})
    splits=[]
    for role,d in role_summaries.items():
        b_yes=int(d.get('building_yes_eligible_pixels',0))
        b_no=int(d.get('building_no_eligible_pixels',0))
        road_yes=int(d.get('road_yes_eligible_pixels',0))
        road_no=int(d.get('road_no_eligible_pixels',0))
        splits.append({'candidate_role':role,'source_records':d.get('source_records'),
                       'building_yes':b_yes,'building_no':b_no,'road_yes':road_yes,'road_no':road_no,
                       'building_binary_two_classes_present': b_yes>0 and b_no>0,
                       'road_binary_two_classes_present':road_yes>0 and road_no>0,
                       'building_unknown_pixels':d.get('building_unknown_source_pixels'),
                       'road_unknown_pixels':d.get('road_unknown_source_pixels')})

    raw_semantics={typ:{'feature_count':sum(c.values()),
                         'top_property_keys':dict(keys_by_type[typ].most_common(25)),
                         'flood_status_categories':dict(c),
                         'raw_status_values':dict(status_raw_by_type[typ].most_common(30)),
                         'geometry_types':dict(geometric_types[typ])}
                   for typ,c in status_by_type.items()}
    summary={'status':'DIAGNOSTIC_ONLY_NO_SPLIT_OR_MODEL_APPROVED',
             'timestamp_utc':datetime.now(timezone.utc).isoformat(),
             'source_record_count':len(records),'annotation_records_read':len(raw_rows),
             'annotation_read_errors':errors,
             'raw_geojson_semantics':raw_semantics,
             'candidate_role_label_feasibility':splits,
             'step35_shared_post_filename_prefixes':r35.get('filename_prefix_cross_role_warning',[]),
             'tiff_samples_examined':len(evidence),
             'acquisition_independence_verified':False,
             'supervised_binary_flood_model_approved':False,
             'six_class_dense_segmentation_approved':False,
             'reasons':['The proposed training group has no explicit non-flooded building or road pixels.',
                        'No explicit non-flooded road pixels exist in the candidate partitions.',
                        'Unknown status is not a negative label.',
                        'Filename prefixes and TIFF tags are diagnostic evidence, not proof of independent acquisitions.',
                        'Road masks denote centerlines, not surface-width ground truth.',
                        'Flood-water ground truth and verified feature-level coregistration remain outstanding.']}
    (out/'step36_feasibility_report.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'step36_acquisition_evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'step36_annotation_rows.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=('region','label','feature_count','post_prefix'))
        w.writeheader();w.writerows(raw_rows)
    print('Records:',len(records),'Read:',len(raw_rows),'Errors:',len(errors))
    for row in splits:
        print(row['candidate_role'], 'images=',row['source_records'],
              'building yes/no=',row['building_yes'],row['building_no'],
              'road yes/no=',row['road_yes'],row['road_no'])
    print('Report:',out/'step36_feasibility_report.json')
    print('No model training or split approval performed.')

if __name__=='__main__': main()
