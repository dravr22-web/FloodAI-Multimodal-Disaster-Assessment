#!/usr/bin/env python3
"""Step 73 — CrisisMMD unified event-disjoint manifests (no model training).

Uses local QCRI/CrisisMMD humanitarian, informative, damage JSON annotations.
Output is a newly documented *prospectively assigned*, not historically blind, split.
Publisher train/dev/test labels are retained as provenance ONLY.

Examples:
 python step73_unified_crisismmd_protocol.py --preflight
 python step73_unified_crisismmd_protocol.py --audit
 python step73_unified_crisismmd_protocol.py --create --validation-event hurricane_irma --test-event srilanka_floods
 python step73_unified_crisismmd_protocol.py --verify
 python step73_unified_crisismmd_protocol.py --create --validation-event hurricane_irma --test-event srilanka_floods --image-check all
"""
import argparse, csv, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

TASKS = ('humanitarian','informative','damage')
PUBLISHER_SPLITS = ('train','dev','test')
IMG_EXT = {'.jpg','.jpeg','.png','.webp'}

def utc(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()
def writejson(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
def read_json_records(p):
    x=json.loads(p.read_text(encoding='utf-8-sig'))
    if isinstance(x,list):return x
    if isinstance(x,dict):
        for k in ('data','records','items','examples'):
            if isinstance(x.get(k),list): return x[k]
    raise ValueError('Unexpected annotation JSON structure: '+str(p))
def clean_path(s):
    if not isinstance(s,str): return None
    s=s.strip().replace('\\','/')
    p=PurePosixPath(s)
    if p.is_absolute() or '..' in p.parts or not s.startswith('data_image/') or p.suffix.lower() not in IMG_EXT:return None
    return p.as_posix()

def collect(base):
    if not base.is_dir(): raise RuntimeError(f'Missing dataset folder: {base}')
    rows=[]; sources={}; errors=[]
    for task in TASKS:
        for pub in PUBLISHER_SPLITS:
            file=base/task/(pub+'.json')
            if not file.is_file(): raise RuntimeError(f'Missing annotation file: {file}')
            sources[f'{task}/{pub}']=sha(file)
            for idx,r in enumerate(read_json_records(file)):
                if not isinstance(r,dict): errors.append(f'{task}/{pub} row {idx} not an object');continue
                ev=str(r.get('event_name') or '').strip()
                tid=str(r.get('tweet_id') or '').strip()
                iid=str(r.get('image_id') or '').strip()
                text=str(r.get('tweet_text') or '').strip()
                label=str(r.get('label') or '').strip()
                ref=clean_path(r.get('image_path'))
                if not all((ev,tid,iid,text,label,ref)):
                    errors.append(f'{task}/{pub} row {idx}: missing/invalid field');continue
                local=base/ref
                rows.append({'task':task,'publisher_split':pub,'row_index':idx,'event':ev,'tweet_id':tid,'image_id':iid,'image_path':ref,'tweet_text':text,'label':label,'image_exists':local.is_file()})
    return rows,sources,errors

class DSU:
    def __init__(self):self.p={};self.size={}
    def find(self,k):
        if k not in self.p:self.p[k]=k;self.size[k]=1
        if self.p[k]!=k:self.p[k]=self.find(self.p[k])
        return self.p[k]
    def merge(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.p[b]=a; self.size[a]+=self.size[b]

def group_rows(rows):
    d=DSU()
    for r in rows:
        a='tweet:'+r['tweet_id'];b='image:'+r['image_id'];c='path:'+r['image_path'].casefold()
        d.merge(a,b);d.merge(a,c)
    groups=defaultdict(list)
    for r in rows:groups[d.find('tweet:'+r['tweet_id'])].append(r)
    for members in groups.values():
        # Stable group identity derived from constituent identifiers, independent of DSU root.
        ident=min('path:'+x['image_path'].casefold() for x in members)
        gid=hashlib.sha256(ident.encode()).hexdigest()[:20]
        for r in members:r['group_id']=gid
    return groups

def audit(rows,groups):
    ev=defaultdict(lambda:defaultdict(Counter));split=defaultdict(Counter)
    missing=Counter(); multi_events=[]; conflicts=0; duplicate_labels=0
    observations=defaultdict(set)
    for r in rows:
        ev[r['event']][r['task']][r['label']]+=1
        split[r['task']][r['publisher_split']]+=1
        if not r['image_exists']:missing[r['event']]+=1
        observations[(r['task'],r['tweet_id'],r['image_id'])].add(r['label'])
    duplicate_labels=sum(len(labels)>1 for labels in observations.values())
    for members in groups.values():
        events={r['event'] for r in members}
        if len(events)>1:multi_events.append(sorted(events))
        if len({r['publisher_split'] for r in members})>1:conflicts+=1
    return {'events':{event:{task:dict(labels) for task,labels in sorted(tasks.items())} for event,tasks in sorted(ev.items())},
            'annotation_counts':{t:dict(c) for t,c in sorted(split.items())},
            'annotation_rows_total':len(rows),'unique_image_paths':len({r['image_path'] for r in rows}),
            'unique_connected_identity_groups':len(groups),'groups_spanning_publisher_splits':conflicts,
            'groups_spanning_events':len(multi_events),'cross_event_group_examples':multi_events[:10],
            'missing_image_rows':sum(missing.values()),'missing_image_rows_by_event':dict(missing),
            'contradictory_labels_for_same_task_pair':duplicate_labels,
            'limitations':['Exact ID/path grouping does not detect near-duplicate imagery or paraphrases.',
                           'File existence does not imply decodable or semantically consistent image contents.',
                           'The original publisher test rows are already visible. New event splits are prospectively designated, not truly blind.',
                           'CrisisMMD predominantly English; not a cross-lingual evaluation.']}

def check_images(base,rows,mode):
    paths=sorted({r['image_path'] for r in rows})
    if mode=='none':return {'mode':'none','checked':0,'failures':[]}
    try:from PIL import Image
    except ImportError:raise RuntimeError('Pillow required for image verification: python -m pip install pillow')
    if mode=='sample':
        # Deterministic sample across lexicographically ordered paths.
        stride=max(1,len(paths)//256)
        paths=paths[::stride][:256]
    failures=[]
    for rel in paths:
        p=base/rel
        try:
            with Image.open(p) as im:im.verify()
        except Exception as e:
            failures.append({'image_path':rel,'error':str(e)[:200]})
    return {'mode':mode,'checked':len(paths),'failures':failures[:100], 'failure_count':len(failures)}

def writecsv(p,items,cols):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(items)

def create(root,base,out,validation,test,imgcheck):
    if out.exists() and any(out.iterdir()):raise RuntimeError('Output directory exists and is not empty; refusing overwrite of a split lock: '+str(out))
    rows,sources,errors=collect(base)
    if errors:raise RuntimeError(f'Annotation errors ({len(errors)}), first: '+str(errors[:5]))
    groups=group_rows(rows); summary=audit(rows,groups)
    events=set(summary['events'])
    if validation not in events or test not in events or validation==test:raise RuntimeError('Validation and test event must be distinct valid event names; found: '+str(sorted(events)))
    if summary['missing_image_rows']:raise RuntimeError(f"Cannot lock: {summary['missing_image_rows']} annotation image links missing")
    if summary['groups_spanning_events']:raise RuntimeError('Cannot lock: exact identity groups span different event names')
    if summary['contradictory_labels_for_same_task_pair']:raise RuntimeError('Cannot lock: conflicting labels for identical task/pair')
    imagecheck=check_images(base,rows,imgcheck)
    if imagecheck.get('failure_count'):raise RuntimeError(f"Cannot lock: image decoding verification found {imagecheck['failure_count']} errors")
    assigned={ev:('test' if ev==test else 'validation' if ev==validation else 'train') for ev in events}
    out.mkdir(parents=True,exist_ok=False)
    cols=['split','task','event','tweet_id','image_id','group_id','image_path','label','tweet_text','publisher_split','publisher_row_index']
    files=[]; coverage=defaultdict(Counter)
    for split_name in ('train','validation','test'):
        for task in TASKS:
            items=[]
            for r in rows:
                if r['task']!=task or assigned[r['event']]!=split_name:continue
                items.append({'split':split_name,'task':task,'event':r['event'],'tweet_id':r['tweet_id'],
                              'image_id':r['image_id'],'group_id':r['group_id'],'image_path':r['image_path'],
                              'label':r['label'],'tweet_text':r['tweet_text'],'publisher_split':r['publisher_split'],
                              'publisher_row_index':r['row_index']})
                coverage[f'{task}/{split_name}'][r['label']]+=1
            items.sort(key=lambda x:(x['event'],x['tweet_id'],x['image_id']))
            p=out/f'{task}_{split_name}.csv';writecsv(p,items,cols);files.append(p)
    group_split=defaultdict(set)
    for r in rows:group_split[r['group_id']].add(assigned[r['event']])
    if any(len(v)!=1 for v in group_split.values()):raise RuntimeError('Internal error: group assigned to multiple splits')
    report={'stage':73,'status':'PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED','created_utc':utc(),
            'dataset_root':str(base),'training_performed':False,'model_inference_performed':False,
            'test_is_blind':False,'publisher_splits_used_for_assignment':False,
            'validation_event':validation,'test_event':test,'train_events':sorted(e for e in events if assigned[e]=='train'),
            'event_assignments':dict(sorted(assigned.items())),'image_check':imagecheck,
            'source_annotation_sha256':sources,'audit':summary,
            'label_counts':{k:dict(v) for k,v in sorted(coverage.items())},
            'warnings':['Train/validation/test are event-separated by exact event_name; no near-duplicate or semantic similarity guarantee.',
                        'Publisher-split results are NOT directly comparable to this new event split.',
                        'The test event is prospectively assigned from visible annotations, not a never-accessed blind corpus.',
                        'Do not perform test-based feature selection, tuning or threshold selection.',
                        'Classes missing from an event cannot be evaluated there; inspect label_counts.',
                        'No cross-lingual performance is supported by these English-dominant records.']}
    report_path=out/'step73_report.json';writejson(report_path,report); files.append(report_path)
    integrity={'schema_version':1,'created_utc':utc(),'source_annotation_sha256':sources,
               'locked_files_sha256':{p.name:sha(p) for p in files},
               'file_count':len(files),'creation_command':f'--create --validation-event {validation} --test-event {test} --image-check {imgcheck}'}
    writejson(out/'step73_integrity.json',integrity)
    print('Created locked manifests at',out)
    print('Event split:',report['event_assignments'])
    print('Annotation rows:',summary['annotation_rows_total'],'Unique pairs (humanitarian):',sum(sum(v.values()) for k,v in coverage.items() if k.startswith('humanitarian/')))
    print('IMPORTANT: prospective event holdout only, NOT a blind independent test')

def verify(root,base,out):
    p=out/'step73_integrity.json'
    if not p.exists():raise RuntimeError('Missing integrity manifest: '+str(p))
    x=json.loads(p.read_text(encoding='utf-8'))
    issues=[]
    for name,expected in x.get('locked_files_sha256',{}).items():
        file=out/name
        if not file.is_file() or sha(file)!=expected:issues.append('Changed/missing locked file '+name)
    for name,expected in x.get('source_annotation_sha256',{}).items():
        file=base/name.split('/')[0]/(name.split('/')[1]+'.json')
        if not file.is_file() or sha(file)!=expected:issues.append('Changed/missing source '+name)
    if issues:raise RuntimeError('INTEGRITY FAILED:\n'+'\n'.join(issues))
    report=json.loads((out/'step73_report.json').read_text(encoding='utf-8'))
    splits=defaultdict(set);events=defaultdict(set)
    for name in x['locked_files_sha256']:
        if not name.endswith('.csv'):continue
        with (out/name).open('r',encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                splits[row['group_id']].add(row['split']);events[row['event']].add(row['split'])
    if any(len(v)!=1 for v in splits.values()) or any(len(v)!=1 for v in events.values()):raise RuntimeError('Integrity failed: group or event crosses split')
    print('VERIFIED: hashes and exact-event/identity split exclusivity. Image content NOT revalidated.')
    print('Validation event:',report['validation_event'],'Test event:',report['test_event'])

def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    modes=a.add_mutually_exclusive_group(required=True)
    for mode in ('preflight','audit','create','verify'):modes.add_argument('--'+mode,action='store_true')
    a.add_argument('--validation-event',default=None);a.add_argument('--test-event',default=None)
    a.add_argument('--image-check',choices=['none','sample','all'],default='all',help='Verify decodability with Pillow before locking (default all)')
    args=a.parse_args();root=args.root;base=root/'datasets'/'CrisisMMD_v2'/'hf_snapshot';out=root/'results'/'step73_crisismmd_event_lock'
    try:
        if args.preflight:
            print('Python:',sys.version.split()[0]);print('Dataset:',base,'exists:',base.is_dir())
            for t in TASKS:
                for s in PUBLISHER_SPLITS:print(t,s,(base/t/(s+'.json')).exists())
            try:from PIL import Image;print('Pillow available:',Image.__version__)
            except ImportError:print('Pillow unavailable; install pillow for image decoding verification')
        elif args.audit:
            rows,sources,errors=collect(base);groups=group_rows(rows);summary=audit(rows,groups)
            p=root/'results'/'step73_crisismmd_audit'/'step73_audit_report.json'
            writejson(p,{'stage':73,'status':'AUDIT_ONLY_NO_SPLIT_CREATED','sources_sha256':sources,'audit':summary,'validation_event_selected':False,'test_event_selected':False,'annotation_errors':errors[:100]})
            print('Wrote read-only audit:',p);print('Connected groups:',summary['unique_connected_identity_groups'],'missing images:',summary['missing_image_rows'])
        elif args.create:
            if not args.validation_event or not args.test_event:raise RuntimeError('--create requires BOTH --validation-event and --test-event')
            create(root,base,out,args.validation_event,args.test_event,args.image_check)
        elif args.verify:verify(root,base,out)
    except Exception as e:
        print('ERROR:',str(e),file=sys.stderr);sys.exit(2)
if __name__=='__main__':main()
