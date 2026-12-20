#!/usr/bin/env python3
"""Step 69: read-only, evidence-oriented multimodal flood dataset inventory.

Python 3.10+, standard library only. Never downloads data, opens Germany imagery,
trains models, creates train/test splits, or treats unverified data as ready.
"""
from __future__ import annotations
import argparse, collections, csv, datetime, hashlib, json, os, pathlib, re, sys, zipfile

DATASETS = {
  'CrisisMMD': {'task':'paired crisis tweet text/image with humanitarian annotations', 'url':'https://crisisnlp.qcri.org/crisismmd.html', 'aliases':['crisismmd','crisis_mmd'], 'required':['event_id','text','image_reference','task_labels']},
  'CrossLingualCrisis': {'task':'cross-lingual crisis social-media dataset; annotation alignment to be verified', 'url':'https://zenodo.org/records/8393148', 'aliases':['cross_lingual_crisis','cross-lingual','crosslingual','crisis_multilingual'], 'required':['language','text','task_labels']},
  'FloodNet': {'task':'UAV post-flood segmentation, distinct from SpaceNet8 targets', 'url':'https://github.com/BinaLab/FloodNet-Supervised_v1.0', 'aliases':['floodnet'], 'required':['imagery','segmentation_masks']},
  'Sen1Floods11': {'task':'Sentinel-1 flood-water mapping, distinct from SpaceNet8 infrastructure labels', 'url':'https://github.com/cloudtostreet/Sen1Floods11', 'aliases':['sen1floods11','sen1_floods11'], 'required':['imagery','water_masks','event_id']},
  'SpaceNet8': {'task':'historical infrastructure benchmark; already evaluated, NOT new held-out data', 'url':'https://spacenet.ai/sn8-challenge/', 'aliases':['spacenet8','spacenet_8'], 'required':['imagery','infrastructure_masks']},
}
TAB_EXT={'.csv','.tsv','.jsonl','.ndjson','.json'}
IMG_EXT={'.png','.jpg','.jpeg','.tif','.tiff','.webp'}
ARC_EXT={'.zip','.tar','.gz','.7z','.rar'}
EVENT_FIELDS=('event_name','event_id','event','disaster','disaster_name','crisis_event')
SPLIT_FIELDS=('split','subset','partition','fold','set')
ID_FIELDS=('tweet_id','post_id','message_id','sample_id','record_id','id')
IMAGE_FIELDS=('image_path','image_file','image_id','image','photo','img_path','image_url')
TEXT_FIELDS=('tweet_text','tweet','text','message','post_text','content')
LANG_FIELDS=('language','lang','lang_code','language_code')
LABEL_WORDS=('label','category','class','severity','informative','humanitarian','damage','relevance')

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,sort_keys=True)
    os.replace(tmp,path)

def identity(col):
    col=col.strip().lower().replace(' ','_').replace('-','_')
    return col

def matching_key(columns,choices):
    m={identity(x):x for x in columns}
    for c in choices:
        if c in m:return m[c]
    return None

def label_keys(columns):
    return [x for x in columns if any(s in identity(x) for s in LABEL_WORDS)]

def sample_tabular(path,limit=3000):
    """Read bounded sample to detect schema; not a full corpus audit."""
    result={'path':str(path),'sample_rows':0,'sample_capped':False,'schema':[],'columns_detected':{},'sample_missing':{},'unique_event_values_sample':[], 'split_values_sample':[], 'lang_values_sample':[], 'duplicate_ids_in_sample':0, 'paired_rows_sample':None, 'label_columns':[], 'label_values_sample':{},'parse_error':None}
    try:
        if path.suffix.lower() in ('.csv','.tsv'):
            with path.open('r',encoding='utf-8-sig',errors='replace',newline='') as f:
                reader=csv.DictReader(f,delimiter='\t' if path.suffix.lower()=='.tsv' else ',')
                cols=reader.fieldnames or []
                rows=[]
                for i,r in enumerate(reader):
                    if i>=limit:result['sample_capped']=True;break
                    rows.append(r)
        elif path.suffix.lower() in ('.jsonl','.ndjson'):
            rows=[]
            with path.open('r',encoding='utf-8-sig',errors='replace') as f:
                for i,line in enumerate(f):
                    if not line.strip():continue
                    if len(rows)>=limit:result['sample_capped']=True;break
                    item=json.loads(line)
                    if isinstance(item,dict):rows.append(item)
            cols=list(dict.fromkeys(k for row in rows for k in row))
        else:
            if path.stat().st_size>10_000_000:
                result['parse_error']='JSON file over 10 MB: intentionally not parsed';return result
            with path.open('r',encoding='utf-8-sig',errors='replace') as f:d=json.load(f)
            if isinstance(d,list):rows=d[:limit];result['sample_capped']=len(d)>limit
            elif isinstance(d,dict):
                candidate=next((v for v in d.values() if isinstance(v,list) and v and isinstance(v[0],dict)),None)
                if candidate is None:
                    result['parse_error']='JSON is metadata/object, not record list';return result
                rows=candidate[:limit];result['sample_capped']=len(candidate)>limit
            else:
                result['parse_error']='JSON not record list';return result
            rows=[r for r in rows if isinstance(r,dict)]
            cols=list(dict.fromkeys(k for row in rows for k in row))
        result['schema']=[str(k) for k in cols][:120]
        keys={'event':matching_key(cols,EVENT_FIELDS),'split':matching_key(cols,SPLIT_FIELDS),'id':matching_key(cols,ID_FIELDS),'image':matching_key(cols,IMAGE_FIELDS),'text':matching_key(cols,TEXT_FIELDS),'language':matching_key(cols,LANG_FIELDS)}
        result['columns_detected']=keys
        result['label_columns']=label_keys(cols)[:24]
        result['sample_rows']=len(rows)
        result['sample_missing']={role:sum(1 for r in rows if r.get(k) is None or str(r.get(k)).strip()=='') for role,k in keys.items() if k}
        def uniq(k):return sorted({str(r.get(k,'')).strip()[:90] for r in rows if r.get(k) is not None and str(r.get(k)).strip()})[:80] if k else []
        result['unique_event_values_sample']=uniq(keys['event'])
        result['split_values_sample']=uniq(keys['split'])
        result['lang_values_sample']=uniq(keys['language'])
        ids=[str(r.get(keys['id'])).strip() for r in rows if keys['id'] and r.get(keys['id']) is not None and str(r.get(keys['id'])).strip()]
        result['duplicate_ids_in_sample']=len(ids)-len(set(ids))
        if keys['image'] and keys['text']:
            result['paired_rows_sample']=sum(bool(str(r.get(keys['image']) or '').strip()) and bool(str(r.get(keys['text']) or '').strip()) for r in rows)
        for k in result['label_columns']:
            result['label_values_sample'][k]=sorted({str(r.get(k,'')).strip()[:60] for r in rows if r.get(k) is not None and str(r.get(k)).strip()})[:40]
        if keys['event'] and keys['split']:
            groups=collections.defaultdict(set)
            for row in rows:
                event=str(row.get(keys['event']) or '').strip()
                split=str(row.get(keys['split']) or '').strip().lower()
                if event and split:groups[event].add(split)
            result['event_split_overlap_in_sample']={e:sorted(v) for e,v in groups.items() if len(v)>1}
            result['event_overlap_interpretation']='Warning only: split labels may reflect annotation subsets; verify task-specific split semantics'
    except Exception as exc:result['parse_error']=f'{type(exc).__name__}: {str(exc)[:200]}'
    return result

def candidates(root,explicit):
    found=[];seen=set()
    # Only check named locations; never recursively traverse the huge historical SpaceNet8 results.
    parents=[root,root/'data',root/'datasets',root/'dataset',root/'raw_data',root/'multimodal_data',root/'social_data']
    for p in parents+explicit:
        if not p.exists():continue
        try:
            items=[p] if p in explicit else list(p.iterdir())[:300]
        except (OSError,PermissionError):continue
        for x in items:
            n=x.name.lower().replace(' ','_')
            for d,meta in DATASETS.items():
                if any(alias in n for alias in meta['aliases']):
                    s=str(x.resolve()).lower()
                    if s not in seen:seen.add(s);found.append((d,x))
    return found

def safe_inventory(path,maxfiles,metasamples):
    file_counts=collections.Counter();total=0;tables=[];archives=[];skipped=False;errors=[]
    def consider(p):
        nonlocal total
        total+=1;ext=p.suffix.lower();file_counts[ext or '[no extension]']+=1
        if ext in TAB_EXT and len(tables)<metasamples:tables.append(sample_tabular(p))
        if ext=='.zip' and len(archives)<12:
            try:
                with zipfile.ZipFile(p) as z:
                    names=z.namelist();archives.append({'path':str(p),'members':len(names),'sample_members':names[:12], 'uncompressed_bytes_declared':sum(m.file_size for m in z.infolist())})
            except (OSError,zipfile.BadZipFile) as e:archives.append({'path':str(p),'error':str(e)[:150]})
    if path.is_file():consider(path)
    else:
        # Explicit directory walk with no symlinks; cap to avoid expensive scans.
        for base,dirs,files in os.walk(path,followlinks=False):
            dirs[:]=[d for d in dirs if not (pathlib.Path(base)/d).is_symlink() and d not in ('__pycache__','.git','.venv','node_modules')]
            for f in files:
                if total>=maxfiles:skipped=True;break
                try:consider(pathlib.Path(base)/f)
                except (OSError,PermissionError) as e:errors.append(str(e)[:150])
            if skipped:break
    return {'path':str(path),'files_seen':total,'scan_capped':skipped,'file_types':dict(sorted(file_counts.items())), 'image_files_seen':sum(v for k,v in file_counts.items() if k in IMG_EXT),'table_samples':tables,'archive_inspections':archives,'scan_errors':errors}

def load_roots(p):
    if not p:return []
    value=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(value,dict):raise ValueError('Dataset paths JSON must be an object mapping dataset names to directories')
    return [(str(k),pathlib.Path(str(v))) for k,v in value.items()]

def build(root,paths,maxfiles,samplerows,metasamples):
    discovered=candidates(root,[p for _,p in paths]);mapped=collections.defaultdict(list)
    for n,p in discovered:mapped[n].append(p)
    for n,p in paths:
        if n not in DATASETS:continue
        if p.exists() and p not in mapped[n]:mapped[n].append(p)
    output={'stage':69,'status':'READ_ONLY_LOCAL_DATASET_INVENTORY','created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'project_root':str(root),'training_performed':False,'data_downloaded':False,'new_splits_created':False,'germany_retested':False,'scan_limits':{'max_files_per_candidate':maxfiles,'tabular_sample_rows':samplerows,'tabular_files_per_candidate':metasamples},'datasets':{},'warnings':[]}
    for n,meta in DATASETS.items():
        paths_seen=mapped[n]
        inv=[safe_inventory(p,maxfiles,metasamples) for p in paths_seen]
        for item in inv:
            for tab in item['table_samples']:
                if tab['sample_capped']:output['warnings'].append(f'{n}: tabular rows sampled, not exhaustive: {tab["path"]}')
                if tab.get('event_split_overlap_in_sample'):output['warnings'].append(f'{n}: observed event appears under multiple split labels in sampled records; assess split semantics')
            if item['scan_capped']:output['warnings'].append(f'{n}: file scan capped at {maxfiles}; counts incomplete')
        output['datasets'][n]={'task':meta['task'],'official_source':meta['url'],'local_status':'CANDIDATE_PATHS_FOUND_UNVERIFIED' if paths_seen else 'NOT_DETECTED_IN_SEARCHED_LOCATIONS','paths':[str(p) for p in paths_seen],'inventories':inv,'required_evidence_before_training':meta['required'],'training_ready':False,'notes':'Presence alone is not sufficient: verify label codebook, license/rights, proper pair IDs, event-disjoint split, complete counts and duplicates. SpaceNet8 is previously evaluated.'}
    output['warnings'].extend(['No dataset is declared training-ready by this inventory','Training/test splits are not created; no seal on unseen evaluation implied','If data are stored outside searched folders, supply --dataset-paths JSON'])
    return output

def report_md(report):
    lines=['# Step 69 — Local Dataset Inventory and Leakage-Safety Preflight','',f'Generated: {report["created_at_utc"]}','', '## Local availability (not validated training readiness)','', '| Dataset | Candidate local paths | Files inspected | Readiness |','|---|---:|---:|---|']
    for name,x in report['datasets'].items():lines.append(f'| {name} | {len(x["paths"])} | {sum(t["files_seen"] for t in x["inventories"])} | NOT VERIFIED |')
    lines+=['','## Mandatory scientific gates','', '1. Verify actual corpus counts and annotation vocabularies from source files; do not reuse manuscript placeholder counts.', '2. Establish genuine text-image pairs using dataset-supplied identifiers, not filename coincidence.', '3. Establish event-disjoint train/validation/test protocol before model development, with no cross-split duplicates.', '4. Document multilingual language labels and harmonize only genuinely comparable annotation tasks.', '5. Preserve original SpaceNet8 Germany test as already exposed; never treat it as new untouched test.', '6. Check licenses, media access, removal/missing-media cases and annotation provenance.', '', '## Public documentation (not proof of download)','']
    for name,x in report['datasets'].items():lines.append(f'- {name}: {x["official_source"]}')
    lines+=['','## Warnings','']+[f'- {w}' for w in report['warnings']]
    return '\n'.join(lines)+'\n'

def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true');group.add_argument('--create',action='store_true');group.add_argument('--verify',action='store_true')
    ap.add_argument('--root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument('--dataset-paths',type=pathlib.Path,help='Optional JSON: {"CrisisMMD":"D:\\dataset\\CrisisMMD"}')
    ap.add_argument('--max-files',type=int,default=12000)
    ap.add_argument('--sample-rows',type=int,default=3000)
    ap.add_argument('--max-tabular-files',type=int,default=12)
    ap.add_argument('--output-dir',type=pathlib.Path)
    args=ap.parse_args()
    args.root=args.root.resolve()
    args.output_dir=args.output_dir or args.root/'results'/'spacenet8_step69_dataset_inventory'
    if args.preflight:
        print('STEP69 PREFLIGHT: PASS — Python standard library only')
        print('Root:',args.root,'Exists:',args.root.exists())
        print('Output:',args.output_dir)
        print('No training, no downloading, no Germany rerun, no splits created')
        if args.dataset_paths:print('Dataset path configuration exists:',args.dataset_paths.exists())
        return 0
    report_path=args.output_dir/'step69_report.json';manifest_path=args.output_dir/'step69_integrity.json';md_path=args.output_dir/'STEP69_REVIEW.md'
    if args.verify:
        if not manifest_path.exists():raise SystemExit('Missing integrity manifest. Run --create first.')
        integrity=json.loads(manifest_path.read_text(encoding='utf-8'))
        for f in ('step69_report.json','STEP69_REVIEW.md'):
            if digest(args.output_dir/f)!=integrity['output_sha256'][f]:raise SystemExit('Integrity FAIL: '+f)
        data=json.loads(report_path.read_text(encoding='utf-8'))
        assert data['stage']==69 and not data['training_performed'] and not data['germany_retested']
        print('STEP69 VERIFY: PASS — outputs unchanged; dataset readiness NOT asserted')
        return 0
    if not args.root.exists():raise SystemExit('Project root does not exist: '+str(args.root))
    if args.max_files<1 or args.sample_rows<1 or args.max_tabular_files<1:raise SystemExit('Scan limits must be positive')
    # Override default internal sample limit only for this invocation.
    global sample_tabular
    orig=sample_tabular
    def bounded(p):return orig(p,args.sample_rows)
    sample_tabular=bounded
    report=build(args.root,load_roots(args.dataset_paths),args.max_files,args.sample_rows,args.max_tabular_files)
    write_json(report_path,report)
    md_path.write_text(report_md(report),encoding='utf-8')
    write_json(manifest_path,{'stage':69,'output_sha256':{p.name:digest(p) for p in (report_path,md_path)},'note':'Hashes only generated report and Markdown; this is not a dataset-byte lock.'})
    print('STEP69 CREATED:',report_path)
    for n,d in report['datasets'].items():print(f'  {n}: {d["local_status"]} ({len(d["paths"])} candidate paths)')
    print('No dataset automatically approved for training.')
    return 0
if __name__=='__main__':sys.exit(cli())
