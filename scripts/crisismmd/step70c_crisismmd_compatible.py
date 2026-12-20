#!/usr/bin/env python3
"""Step 70C: acquire QCRI CrisisMMD from the official Hugging Face mirror and audit pairing.

No model training, no event splits, no edits to previously evaluated SpaceNet8.
Requires: huggingface_hub==0.36.2 (compatible with transformers 4.42.3). Do not upgrade to 1.x/2.x.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

REPO = 'QCRI/CrisisMMD'
ROOT = Path(r'E:\Flood_AI')
SPLITS = ('train', 'dev', 'test')
TASKS = ('humanitarian', 'informative', 'damage')

def now(): return datetime.now(timezone.utc).isoformat()
def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8')
def parse_records(path):
    try:
        d=json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(d,list): return d, None
        if isinstance(d,dict):
            for key in ('data','records','examples','items'):
                if isinstance(d.get(key),list): return d[key],None
            if all(isinstance(v,dict) for v in d.values()): return list(d.values()),None
        return [],'Unsupported JSON record container; inspect source schema'
    except Exception as exc: return [],f'{type(exc).__name__}: {exc}'
def inspect(local, out):
    report={'stage':'70C','created_utc':now(),'repository':REPO,'local_dir':str(local), 'mode':'READ_ONLY_INSPECTION', 'datasets_training_ready':False,'training_performed':False,'splits_created':False,'annotation_files':{},'image_files':0,'image_extensions':{},'duplicates':{},'warnings':[]}
    image_index={}
    for p in (local/'data_image').rglob('*') if (local/'data_image').exists() else []:
        if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
            report['image_files']+=1
            ext=p.suffix.lower(); report['image_extensions'][ext]=report['image_extensions'].get(ext,0)+1
            image_index.setdefault(p.name,[]).append(p)
    for task in TASKS:
        for split in SPLITS:
            p=local/task/(split+'.json')
            if not p.exists(): continue
            rows,error=parse_records(p)
            key=f'{task}/{split}'
            stat={'path':str(p),'sha256':sha256(p),'parse_error':error,'rows':len(rows),'fields_sample':[],'events':{},'labels':{},'explicit_image_path_count':0,'image_exists_count':0,'image_missing_count':0,'unresolved_image_reference_count':0,'duplicate_image_ids':0,'records_sample':[]}
            ids=set(); seen=set()
            for row in rows:
                if not isinstance(row,dict): continue
                if not stat['fields_sample']: stat['fields_sample']=list(row.keys())
                event=str(row.get('event_name') or row.get('event') or 'UNKNOWN')
                stat['events'][event]=stat['events'].get(event,0)+1
                lab=str(row.get('label','UNLABELED'))
                stat['labels'][lab]=stat['labels'].get(lab,0)+1
                mid=str(row.get('image_id',''))
                if mid:
                    if mid in ids: stat['duplicate_image_ids']+=1
                    ids.add(mid)
                ref=row.get('image_path')
                if isinstance(ref,str) and ref:
                    stat['explicit_image_path_count']+=1
                    normal=ref.replace('\\','/').lstrip('/')
                    candidate=local/normal
                    if candidate.is_file(): stat['image_exists_count']+=1
                    elif len(image_index.get(Path(normal).name,[]))==1: stat['image_exists_count']+=1
                    else: stat['image_missing_count']+=1
                else: stat['unresolved_image_reference_count']+=1
                if len(stat['records_sample'])<3:
                    stat['records_sample'].append({'event':event,'image_id':mid,'image_path':ref,'label':row.get('label')})
            report['annotation_files'][key]=stat
    if not report['annotation_files']: report['warnings'].append('No task annotation JSON files found; download annotations first.')
    if report['image_files']==0: report['warnings'].append('No locally downloaded image files found; annotation-only download is not enough for multimodal training.')
    report['warnings'].append('Existing train/dev/test labels from publisher are NOT guaranteed event-disjoint; audit event overlap before model evaluation.')
    report['warnings'].append('Matching image_path establishes file linkage, not semantic correctness or label agreement between text and image.')
    report['warnings'].append('CrisisMMD is principally English. Cross-lingual experiments require additional appropriately validated language datasets.')
    report['annotation_row_total']=sum(x['rows'] for x in report['annotation_files'].values())
    report['image_links_resolved_total']=sum(x['image_exists_count'] for x in report['annotation_files'].values())
    report['verified_complete_multimodal_dataset']=False
    report['warnings'].append('Even when image paths resolve, label codebooks, event leakage and duplicate tweet-image links require full audit in Step 71.')
    events_by_split={}
    for k,v in report['annotation_files'].items():
        t,s=k.split('/'); events_by_split.setdefault(t,{})[s]=set(v['events'])-{'UNKNOWN'}
    report['event_overlap_by_task']={}
    for t,sp in events_by_split.items():
        report['event_overlap_by_task'][t]={f'{a}_{b}':sorted(sp.get(a,set())&sp.get(b,set())) for a,b in [('train','dev'),('train','test'),('dev','test')]}
    report['data_available_for_pair_audit']=bool(report['image_files'] and report['annotation_files'])
    write_json(out/'step70c_report.json',report)
    lines=['# Step 70C — CrisisMMD dataset recovery report','',f'- Created: {report["created_utc"]}',f'- Official repository: https://huggingface.co/datasets/{REPO}',f'- Image files detected: **{report["image_files"]:,}**',f'- Annotation JSON files detected: **{len(report["annotation_files"])}**','', '## Annotation audits','', '| Task/split | Rows | Linked image found | Missing image |', '|---|---:|---:|---:|']
    for k,s in sorted(report['annotation_files'].items()): lines.append(f'| {k} | {s["rows"]:,} | {s["image_exists_count"]:,} | {s["image_missing_count"]:,} |')
    lines+=['','## Important limitations','']+['- '+w for w in report['warnings']]
    (out/'STEP70C_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Report:',out/'step70c_report.json')
    print('Images:',report['image_files'],'Annotation files:',len(report['annotation_files']))
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    x=ap.add_mutually_exclusive_group(required=True)
    x.add_argument('--preflight',action='store_true')
    x.add_argument('--download-annotations',action='store_true')
    x.add_argument('--download-images',action='store_true')
    x.add_argument('--download-all',action='store_true')
    x.add_argument('--inspect',action='store_true')
    x.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    base=args.root/'datasets'/'CrisisMMD_v2'
    local=base/'hf_snapshot'
    out=args.root/'results'/'step70c_crisismmd_recovery'
    if args.preflight:
        print('Root:',args.root,'exists:',args.root.exists());print('Local snapshot:',local)
        print('Source: https://huggingface.co/datasets/QCRI/CrisisMMD/tree/main')
        try:
            import huggingface_hub
            print('huggingface_hub:',huggingface_hub.__version__)
            if int(huggingface_hub.__version__.split('.')[0]) >= 1:
                print('ERROR: upgrade broke transformers 4.42.3 compatibility; restore huggingface_hub==0.36.2')
        except ImportError: print('Install: python -m pip install "huggingface_hub==0.36.2"')
        return
    if args.verify:
        p=out/'step70c_report.json'
        if not p.is_file(): raise SystemExit('No report found. Run --inspect.')
        d=json.loads(p.read_text(encoding='utf-8'))
        bad=[]
        for k,s in d.get('annotation_files',{}).items():
            f=Path(s['path'])
            if not f.is_file() or sha256(f)!=s['sha256']: bad.append(k)
        if bad: raise SystemExit('FAILED: annotation file changed/missing: '+', '.join(bad))
        print('PASS: all annotated source JSON file SHA-256 checks matched.')
        print('Note: verification checks source JSON integrity, not completeness or training-readiness.')
        return
    if args.download_annotations or args.download_images or args.download_all:
        try:
            import huggingface_hub
            from huggingface_hub import snapshot_download
            if int(huggingface_hub.__version__.split('.')[0]) >= 1:
                raise SystemExit('Incompatible huggingface_hub '+huggingface_hub.__version__+'; run python -m pip install "huggingface_hub==0.36.2"')
        except ImportError: raise SystemExit('Install dependency: python -m pip install "huggingface_hub==0.36.2"')
        patterns=(['humanitarian/*.json','informative/*.json','damage/*.json','README.md','licenses*'] if args.download_annotations else ['data_image/**'] if args.download_images else ['humanitarian/*.json','informative/*.json','damage/*.json','data_image/**','README.md','licenses*'])
        print('Official QCRI dataset snapshot. Files selected:',patterns)
        print('Local destination:',local)
        local.mkdir(parents=True,exist_ok=True)
        try:
            downloaded=snapshot_download(repo_id=REPO,repo_type='dataset',local_dir=str(local),allow_patterns=patterns,max_workers=4)
            print('Download completed:',downloaded)
        except Exception as exc:
            write_json(out/'step70c_download_error.json',{'at_utc':now(),'repo':REPO,'patterns':patterns,'error_type':type(exc).__name__,'message':str(exc),'partial_files_may_exist':True})
            print('Download failed:',repr(exc));print('Error report:',out/'step70c_download_error.json')
            raise SystemExit(2)
        inspect(local,out)
        return
    if args.inspect: inspect(local,out)

if __name__=='__main__':main()
