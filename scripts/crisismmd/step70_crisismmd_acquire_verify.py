#!/usr/bin/env python3
"""Step 70: auditable CrisisMMD v2 acquisition and pair inventory (no training/splits).

Standard library only. Intended for Windows in E:\\Flood_AI.
Official sources: https://crisisnlp.qcri.org/crisismmd.html

Commands:
 python step70_crisismmd_acquire_verify.py --preflight
 python step70_crisismmd_acquire_verify.py --download-annotations
 python step70_crisismmd_acquire_verify.py --download-full
 python step70_crisismmd_acquire_verify.py --inspect
 python step70_crisismmd_acquire_verify.py --extract --inspect
 python step70_crisismmd_acquire_verify.py --verify
"""
import argparse, collections, csv, hashlib, io, json, os, re, shutil, sys, tarfile, time, urllib.error, urllib.request, zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

OFFICIAL = {
  'v2_full': ('CrisisMMD_v2.0.tar.gz','https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz'),
  'split_all': ('crisismmd_datasplit_all.zip','https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_all.zip'),
  'split_agreed': ('crisismmd_datasplit_agreed_label.zip','https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip'),
}
EXT_IMG={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
EXT_TABLE={'.tsv','.csv','.txt'}
USER_AGENT='FloodAI-step70-academic-dataset-audit/1.0'

def utc(): return datetime.now(timezone.utc).isoformat()
def digest(path, chunk=4*1024*1024):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(chunk),b''):h.update(b)
    return h.hexdigest()
def safe_write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f: json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')
    os.replace(tmp,path)
def base_paths(args):
    root=Path(args.root).expanduser().resolve()
    raw=root/'datasets'/'CrisisMMD_v2'; archive=raw/'downloads'; extracted=raw/'extracted'; out=root/'results'/'step70_crisismmd_acquisition'
    return root,raw,archive,extracted,out

def download(url, dest, timeout=60, max_retries=3):
    dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_name(dest.name+'.part')
    for attempt in range(max_retries):
        start=part.stat().st_size if part.exists() else 0
        headers={'User-Agent':USER_AGENT}
        if start:headers['Range']=f'bytes={start}-'
        try:
            req=urllib.request.Request(url,headers=headers)
            with urllib.request.urlopen(req,timeout=timeout) as r:
                code=getattr(r,'status',r.getcode())
                if start and code==200:
                    # Server ignored Range: restart from byte zero rather than corrupting.
                    start=0
                if start and code!=206:
                    raise RuntimeError(f'Cannot safely resume: response code {code}')
                length=r.headers.get('Content-Length')
                mode='ab' if start else 'wb'
                with open(part,mode) as f:
                    while True:
                        data=r.read(1024*1024)
                        if not data:break
                        f.write(data)
                if length is not None and part.stat().st_size != start+int(length):
                    raise RuntimeError('Incomplete response; .part file retained for resume')
                os.replace(part,dest)
                return {'status':'DOWNLOADED','bytes':dest.stat().st_size,'sha256':digest(dest)}
        except Exception as exc:
            if attempt+1==max_retries:
                return {'status':'DOWNLOAD_FAILED','error':str(exc),'partial_bytes':part.stat().st_size if part.exists() else 0,'manual_url':url}
            time.sleep(min(2**attempt,4))

def archive_members(p,max_entries=50000):
    records=[]
    try:
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                infos=z.infolist()
                if len(infos)>max_entries:raise RuntimeError(f'Zip member count exceeds {max_entries}')
                bad=z.testzip()
                if bad:raise RuntimeError(f'Zip CRC failure at {bad}')
                for x in infos:records.append({'name':x.filename,'size':x.file_size,'directory':x.is_dir(),'link':((x.external_attr>>16)&0o170000)==0o120000})
        elif tarfile.is_tarfile(p):
            with tarfile.open(p,'r:*') as t:
                for index,m in enumerate(t):
                    if index>=max_entries: raise RuntimeError(f'Tar member count exceeds {max_entries}')
                    if not(m.isfile() or m.isdir()): raise RuntimeError(f'Unsupported link/special member: {m.name}')
                    records.append({'name':m.name,'size':m.size,'directory':m.isdir(),'link':False})
        else:raise RuntimeError('Not a readable ZIP or TAR archive')
        for item in records: validate_name(item['name']);
        if any(x['link'] for x in records): raise RuntimeError('Archive symlinks are not supported')
        return {'status':'ARCHIVE_VALID','member_count':len(records),'image_entries':sum(Path(x['name']).suffix.lower() in EXT_IMG for x in records),'table_entries':sum(Path(x['name']).suffix.lower() in EXT_TABLE for x in records),'members_preview':records[:15]},records
    except Exception as exc:return {'status':'ARCHIVE_INVALID','error':str(exc)},[]

def validate_name(name):
    posix=name.replace('\\','/')
    parts=PurePosixPath(posix).parts
    if not posix or posix.startswith('/') or re.match(r'^[a-zA-Z]:',posix) or '..' in parts or '\x00' in name:
        raise ValueError(f'Unsafe archive member {name!r}')
    return posix

def extract_archive(archive,destination,record_list,max_total_bytes=12*1024**3):
    # Never extract into partially existing destination. Stage and atomically rename.
    if destination.exists():return {'status':'SKIPPED_ALREADY_EXISTS','destination':str(destination)}
    total=sum(x['size'] for x in record_list if not x['directory'])
    if total>max_total_bytes:return {'status':'EXTRACTION_REFUSED','reason':f'Expanded size {total} exceeds limit {max_total_bytes}'}
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.extracting')
    if staging.exists():return {'status':'EXTRACTION_BLOCKED','reason':f'Incomplete previous extraction at {staging}; inspect and remove only after review'}
    staging.mkdir()
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                for m in z.infolist():
                    name=validate_name(m.filename); target=staging.joinpath(*PurePosixPath(name).parts)
                    if m.is_dir():target.mkdir(parents=True,exist_ok=True);continue
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(m) as src, open(target,'xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        else:
            with tarfile.open(archive,'r:*') as t:
                for m in t:
                    name=validate_name(m.name);target=staging.joinpath(*PurePosixPath(name).parts)
                    if m.isdir():target.mkdir(parents=True,exist_ok=True);continue
                    if not m.isfile():raise RuntimeError(f'Refusing special tar member {name}')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    src=t.extractfile(m)
                    if src is None:raise RuntimeError(f'Could not open archive member {name}')
                    with src,open(target,'xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        staging.rename(destination)
        return {'status':'EXTRACTED','destination':str(destination),'bytes_uncompressed':total}
    except Exception as exc:
        return {'status':'EXTRACTION_FAILED','error':str(exc),'partial_directory':str(staging)}

def file_inventory(extracted,max_files=100000):
    images=[]; tables=[]; total=0
    if extracted.exists():
        for p in extracted.rglob('*'):
            if not p.is_file():continue
            total+=1
            if total>max_files:return {'status':'SCAN_CAPPED','total_seen':total,'image_count':len(images),'table_count':len(tables),'images':images,'tables':tables}
            if p.suffix.lower() in EXT_IMG:images.append(p)
            elif p.suffix.lower() in EXT_TABLE:tables.append(p)
    return {'status':'SCANNED','total_seen':total,'image_count':len(images),'table_count':len(tables),'images':images,'tables':tables}

def normalize(s):return re.sub(r'[^a-z0-9]','',str(s).lower())
def find_col(fieldnames,options):
    normalized={normalize(x):x for x in fieldnames}
    for x in options:
        if normalize(x) in normalized:return normalized[normalize(x)]
    for x in options:
        for key,original in normalized.items():
            if normalize(x) in key:return original
    return None

def table_audit(path,image_lookup,max_rows=250000):
    out={'file':str(path),'status':'UNREADABLE','rows_scanned':0,'columns':[]}
    try:
        # CrisisMMD annotations normally are TSV; auto handle CSV.
        with open(path,'r',encoding='utf-8-sig',errors='replace',newline='') as f:
            sample=f.read(16000);f.seek(0)
            delim='\t' if sample.count('\t')>=sample.count(',') else ','
            reader=csv.DictReader(f,delimiter=delim)
            cols=reader.fieldnames or []
            if len(cols)<2:out.update(status='NOT_STRUCTURED_TABLE',columns=cols);return out
            img_col=find_col(cols,['image_path','image_url','image','image_file','image_name','image_id'])
            txt_col=find_col(cols,['tweet_text','text','tweet'])
            event_col=find_col(cols,['event_name','event_id','event','crisis'])
            id_col=find_col(cols,['image_id','tweet_id','id'])
            label_cols=[c for c in cols if any(word in normalize(c) for word in ('label','category','severity','informative'))]
            paired=0;missing_img=0;with_text=0;duplicate=0;labels={c:collections.Counter() for c in label_cols};events=collections.Counter();seen=set();image_match_ambiguous=0
            for i,row in enumerate(reader):
                if i>=max_rows:break
                out['rows_scanned']+=1
                if txt_col and (row.get(txt_col) or '').strip():with_text+=1
                if event_col:events[(row.get(event_col) or 'UNKNOWN').strip()]+=1
                for col in label_cols:
                    value=(row.get(col) or '').strip()
                    if value:labels[col][value]+=1
                if id_col:
                    rid=(row.get(id_col) or '').strip()
                    if rid in seen and rid:duplicate+=1
                    if rid:seen.add(rid)
                if img_col:
                    v=(row.get(img_col) or '').strip()
                    if v:
                        stem=Path(v.replace('\\','/')).stem.lower()
                        hits=image_lookup.get(stem,0)
                        if hits>=1:paired+=1
                        else:missing_img+=1
                        if hits>1:image_match_ambiguous+=1
            out.update(status='SCANNED',columns=cols,image_column=img_col,text_column=txt_col,event_column=event_col,id_column=id_col,labels={k:dict(v.most_common(30)) for k,v in labels.items()},event_counts=dict(events.most_common()),rows_with_text=with_text,rows_matching_image_stem=paired,rows_image_missing=missing_img,rows_image_stem_ambiguous=image_match_ambiguous,duplicate_id_rows=duplicate,scan_capped=out['rows_scanned']>=max_rows)
    except Exception as exc:out['error']=str(exc)
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root',default=r'E:\Flood_AI' if os.name=='nt' else os.getcwd())
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--download-annotations',action='store_true')
    ap.add_argument('--download-full',action='store_true')
    ap.add_argument('--extract',action='store_true')
    ap.add_argument('--inspect',action='store_true')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root,raw,downloads,extracted,out=base_paths(args)
    reports=out/'step70_report.json'
    if args.verify:
        if not reports.is_file():raise SystemExit(f'Missing {reports}')
        d=json.loads(reports.read_text(encoding='utf-8'))
        print('Report status:',d.get('status'),'\nLocal dataset ready:',d.get('training_ready'))
        for key,rec in d.get('archives',{}).items():
            filename=rec.get('path')
            if filename and Path(filename).is_file():
                check=digest(Path(filename))==rec.get('sha256')
                print('HASH',key,'PASS' if check else 'FAIL')
                if not check:raise SystemExit(2)
        return
    if not any([args.preflight,args.download_annotations,args.download_full,args.extract,args.inspect]):args.preflight=True
    raw.mkdir(parents=True,exist_ok=True);downloads.mkdir(parents=True,exist_ok=True)
    report={'stage':70,'created_utc':utc(),'status':'AUDIT_COMPLETE','root':str(root),'dataset_root':str(raw),'dataset_version':'CrisisMMD v2.0','official_page':'https://crisisnlp.qcri.org/crisismmd.html','dataset_card':'https://huggingface.co/datasets/QCRI/CrisisMMD','source_urls':{k:url for k,(_,url) in OFFICIAL.items()},'download_actions':{},'archives':{},'extractions':{},'training_ready':False,'splits_created':False,'training_performed':False,'warnings':[]}
    if args.download_annotations or args.download_full:
        names=['split_all','split_agreed']+(['v2_full'] if args.download_full else [])
        for key in names:
            filename,url=OFFICIAL[key];dest=downloads/filename
            if dest.is_file() and dest.stat().st_size:
                report['download_actions'][key]={'status':'ALREADY_PRESENT','path':str(dest)}
            else:
                print('Downloading',key,'from',url,flush=True)
                report['download_actions'][key]=download(url,dest)
                print(key,report['download_actions'][key]['status'],flush=True)
    # Find archives either downloads/ or raw/ (for manual copies)
    for key,(name,url) in OFFICIAL.items():
        matches=[p for p in [downloads/name,raw/name] if p.is_file()]
        if not matches:
            report['archives'][key]={'status':'NOT_PRESENT','official_url':url}
            continue
        p=matches[0]
        info,members=archive_members(p)
        info.update(path=str(p),bytes=p.stat().st_size,sha256=digest(p),official_url=url)
        report['archives'][key]=info
        if args.extract and info['status']=='ARCHIVE_VALID':
            # Separate archive roots; prevent overwriting extracted data.
            report['extractions'][key]=extract_archive(p,extracted/key,members)
    if args.inspect or args.extract:
        inv=file_inventory(extracted)
        img_lookup=collections.Counter(p.stem.lower() for p in inv['images'])
        aud=[]
        for p in inv['tables'][:80]:
            if p.stat().st_size<=200*1024**2:aud.append(table_audit(p,img_lookup))
        report['local_inventory']={k:v for k,v in inv.items() if k not in ('images','tables')}
        report['local_inventory']['table_audits']=aud
        report['local_inventory']['sample_images']=[str(p) for p in inv['images'][:8]]
        report['local_inventory']['sample_tables']=[str(p) for p in inv['tables'][:15]]
        # conservative: no training_ready unless all paired requirements explicitly verified.
        paired_tables=[x for x in aud if x.get('text_column') and x.get('image_column') and x.get('rows_matching_image_stem',0)>0]
        report['pair_candidate_detected']=bool(paired_tables)
    report['warnings'].extend(['No train/validation/test split created; event-disjoint grouping and label codebooks still require review.', 'CrisisMMD is predominantly English; it does not by itself establish a cross-lingual benchmark.', 'Do not equate matching image filename stems with verified text-image semantic correctness.', 'A ~1.8 GB download may fail or require manual download; inspect errors and copy official archives into datasets/CrisisMMD_v2/downloads/.'])
    if any(v.get('status') in ('DOWNLOAD_FAILED','ARCHIVE_INVALID','EXTRACTION_FAILED') for v in list(report['download_actions'].values())+list(report['archives'].values())+list(report['extractions'].values())):
        report['status']='COMPLETED_WITH_WARNINGS'
    safe_write_json(reports,report)
    readme=out/'STEP70_REVIEW.md'
    lines=['# Step 70 — CrisisMMD v2 Acquisition Audit','',f"Generated: {report['created_utc']}",f"Status: {report['status']}",'', '## Archives']
    for k,v in report['archives'].items():lines.append(f"- **{k}**: {v['status']} | {v.get('bytes','n/a')} bytes | {v.get('path','not present')}")
    lines+=['','## Download outcomes']
    for k,v in report['download_actions'].items():lines.append(f"- **{k}**: {v['status']} {v.get('error','')}")
    lines+=['','## Limitations']+[f'- {x}' for x in report['warnings']]
    readme.parent.mkdir(parents=True,exist_ok=True);readme.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Report:',reports,'\nStatus:',report['status'],'\nTraining ready:',report['training_ready'])
    if report['status']=='COMPLETED_WITH_WARNINGS': print('Review download/extraction failures in the JSON. No false completion claims.')

if __name__=='__main__':main()
