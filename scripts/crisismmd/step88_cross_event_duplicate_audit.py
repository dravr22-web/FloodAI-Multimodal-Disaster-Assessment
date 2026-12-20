#!/usr/bin/env python3
"""Step 88: Cross-event metadata/content duplicate audit, no labels or inference.

Reads only the humanitarian Step73 CSVs, projecting NON-LABEL fields. Warning:
source CSV files physically contain a `label` column; parsing them is NOT blind
access even though label values are discarded and never referenced.

Commands: --self-test, --preflight, --audit, --verify.
Optional --exclude-reserved leaves Sri Lanka untouched (train-vs-validation only).
Requires Pillow to perceptually fingerprint referenced images.
"""
import argparse, csv, hashlib, itertools, json, math, re, sys, unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

STEP=88
OUTPUT='step88_crisismmd_cross_event_duplicate_audit'
TRAIN={'california_wildfires','hurricane_harvey','hurricane_maria','iraq_iran_earthquake','mexico_earthquake'}
EVENTS={'train':TRAIN,'validation':{'hurricane_irma'},'test':{'srilanka_floods'}}
EXPECTED_REPORT_87='FINAL_EVALUATION_PROTOCOL_LOCKED_TEST_NOT_RUN'
EXPECTED_MANIFEST_HASHES={
 'humanitarian_train.csv':'833460b1b7d2368f93987f8cc46b275036105a5c78a0b41e7b8488401819e5c2',
 'humanitarian_validation.csv':'7b2d3569c14ec25076c115d03a6c5f0cfb4886477d85579508a283b69b7b29c9'
}
METADATA=('split','event','tweet_id','image_id','group_id','image_path','tweet_text')
OUTPUTS=('step88_report.json','step88_cross_partition_pairs.csv','step88_partition_summary.csv',
         'step88_image_fingerprint_failures.csv','STEP88_REVIEW.md')


def require(condition,message):
 if not condition:raise RuntimeError(message)

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def json_read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def save_csv(path,rows,columns):
 with Path(path).open('w',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)

def normalized(text):
 text=unicodedata.normalize('NFKC',text or '').casefold()
 text=re.sub(r'https?://\S+',' URL ',text)
 text=re.sub(r'@\w+',' USER ',text)
 text=re.sub(r'[^\w\s]',' ',text,flags=re.UNICODE)
 return ' '.join(text.split())

def simhash(text):
 tokens=re.findall(r'\w+',text)
 # repeated words contribute; do not confuse this with semantic embeddings
 v=[0]*64
 for token in tokens:
  x=int.from_bytes(hashlib.blake2b(token.encode('utf8'),digest_size=8).digest(),'big')
  for b in range(64):v[b]+=1 if (x>>b)&1 else -1
 return sum((1<<b) for b in range(64) if v[b]>0)

def hamming(a,b):return (a^b).bit_count()

def dhash(path):
 from PIL import Image,ImageOps
 with Image.open(path) as src:
  img=ImageOps.exif_transpose(src).convert('L').resize((9,8),Image.Resampling.LANCZOS)
  pix=list(img.get_flattened_data() if hasattr(img,'get_flattened_data') else img.getdata())
 h=0
 for y in range(8):
  for x in range(8):h=(h<<1)|int(pix[y*9+x]>pix[y*9+x+1])
 return h

def manifest_rows(lock,scope):
 p=lock/f'humanitarian_{scope}.csv'
 with p.open('r',encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f)
  require(reader.fieldnames is not None and set(METADATA).issubset(reader.fieldnames),'Manifest metadata columns missing: '+str(p))
  # LABEL intentionally excluded from the returned row. CSV itself still physically contains labels.
  rows=[]; seen=set()
  for line,raw in enumerate(reader,2):
   r={field:(raw.get(field) or '').strip() for field in METADATA}
   require(r['split']==scope,'Wrong split in '+str(p))
   require(r['event'] in EVENTS[scope],'Unexpected event in '+str(p)+': '+r['event'])
   require(all(r[k] for k in ('tweet_id','image_id','group_id','image_path')),'Blank record identity')
   key=(r['tweet_id'],r['image_id'])
   require(key not in seen,'Duplicate tweet/image pair in '+scope)
   seen.add(key)
   norm=r['image_path'].replace('\\','/')
   pp=PurePosixPath(norm)
   require(norm.startswith('data_image/') and not pp.is_absolute() and '..' not in pp.parts
           and pp.suffix.lower() in ('.jpg','.jpeg','.png','.webp'), 'Unsafe image path '+repr(norm))
   r['image_path']=norm;r['record_key']=f'{scope}:{len(rows)}'
   rows.append(r)
 require(rows,'Manifest is empty: '+scope)
 return rows

def sources(root,exclude_reserved=False):
 lock=root/'results/step73_crisismmd_event_lock';r87=root/'results/step87_crisismmd_one_time_protocol_lock'
 p73=lock/'step73_report.json';i73=lock/'step73_integrity.json';p87=r87/'step87_report.json';i87=r87/'step87_integrity.json'
 for p in (p73,i73,p87,i87):require(p.is_file(),'Missing required source '+str(p))
 j73=json_read(p73);i73j=json_read(i73);j87=json_read(p87);i87j=json_read(i87)
 require(j73.get('status')=='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED','Step73 not locked')
 require(j73.get('validation_event')=='hurricane_irma' and j73.get('test_event')=='srilanka_floods','Split designation changed')
 require(j87.get('status')==EXPECTED_REPORT_87,'Step87 protocol not locked')
 require(j87.get('test_records_read') is False and j87.get('test_evaluation_performed') is False,'Test already accessed according to Step87')
 require(j87.get('text_weight')==.75 and j87.get('image_weight')==.25,'Frozen fusion decision mismatch')
 require(i87j.get('status')==EXPECTED_REPORT_87,'Step87 integrity status changed')
 require(i87j.get('files_sha256',{}).get('step87_report.json')==sha(p87),'Step87 report changed after lock')
 require(sha(p73)=='c85f61066f6d63b35f56166313c637db13f5704ceaaec3eb147614a901191db8','Step73 report changed')
 require(sha(i73)=='dd889d76662f810c3974e3435579b55c092f305de4895c80e6d9e3a8d3eb517c','Step73 lock integrity changed')
 hashes={str(p.relative_to(root)).replace('\\','/'):sha(p) for p in (p73,i73,p87,i87)}
 scopes=['train','validation']+([] if exclude_reserved else ['test'])
 for scope in scopes:
  p=lock/f'humanitarian_{scope}.csv'
  require(p.is_file(),'Locked manifest missing '+str(p))
  actual=sha(p);expect=i73j.get('locked_files_sha256',{}).get(p.name)
  require(actual==expect,'Step73 manifest SHA mismatch: '+p.name)
  if p.name in EXPECTED_MANIFEST_HASHES: require(actual==EXPECTED_MANIFEST_HASHES[p.name],'Original reference manifest mismatch: '+p.name)
  hashes[str(p.relative_to(root)).replace('\\','/')]=actual
 base=root/'datasets/CrisisMMD_v2/hf_snapshot'
 require(base.is_dir(),'CrisisMMD image directory missing '+str(base))
 return {'lock':lock,'base':base,'scopes':scopes,'hashes':hashes}

def metadata(root,exclude_reserved=False):
 s=sources(root,exclude_reserved)
 rows=[]
 for scope in s['scopes']:rows.extend(manifest_rows(s['lock'],scope))
 ensure_keys=set()
 for row in rows:
  key=(row['split'],row['tweet_id'],row['image_id'])
  require(key not in ensure_keys,'Identity repeated in manifest')
  ensure_keys.add(key)
 return s,rows

def candidate_pairs(rows,field,threshold,bits=64,max_candidates=3000000):
 # Hamming threshold <= number of bands - 1 ensures at least one identical band.
 bands=threshold+1
 require(64%bands==0,'Invalid LSH bands for guarantee')
 size=64//bands;mask=(1<<size)-1
 buckets=defaultdict(list)
 for idx,r in enumerate(rows):
  value=r.get(field)
  if value is None:continue
  for band in range(bands):buckets[(band,(value>>(band*size))&mask)].append(idx)
 candidates=set()
 for indices in buckets.values():
  if len(indices)>3000:raise RuntimeError('Excessive similarity bucket size; audit cannot be certified complete')
  for i,j in itertools.combinations(indices,2):
   if rows[i]['split']==rows[j]['split']:continue
   candidates.add((min(i,j),max(i,j)))
   if len(candidates)>max_candidates:raise RuntimeError('Candidate capacity exceeded; no complete negative claim possible')
 return sorted((i,j,hamming(rows[i][field],rows[j][field])) for i,j in candidates
               if hamming(rows[i][field],rows[j][field])<=threshold)

def analyze(root,exclude_reserved=False,text_distance=3,image_distance=5):
 require(text_distance==3 and image_distance==5,'Threshold change requires a separately named protocol; defaults frozen')
 s,rows=metadata(root,exclude_reserved)
 base=s['base']
 # Cache per path: the same image can be attached to more than one tweet.
 img_cache={};failures=[]
 for r in rows:
  t=normalized(r['tweet_text']);r['_norm_text']=t
  # Stop extremely short snippets creating false semantic-matches.
  r['_text_simhash']=simhash(t) if len(t)>=35 and len(t.split())>=6 else None
  r['_text_sha']=hashlib.sha256(t.encode()).hexdigest() if t else None
  path=r['image_path']
  if path not in img_cache:
   try:
    p=(base/path).resolve();require(p.is_relative_to(base.resolve()),'Image escapes dataset root')
    require(p.is_file(),'Image missing')
    img_cache[path]=(sha(p),dhash(p),None)
   except Exception as exc:img_cache[path]=(None,None,str(exc)[:240]);failures.append({'image_path':path,'failure':str(exc)[:240]})
  img_hash,img_perceptual,error=img_cache[path]
  r['_image_sha']=img_hash;r['_dhash']=img_perceptual
 # Do not output text or labels, only salted? stable identity IDs okay for audit inside private project.
 found={}
 def record(i,j,kind,distance):
  a,b=rows[i],rows[j]
  if a['split']==b['split']:return
  if a['event']==b['event']:raise RuntimeError('Same event unexpectedly appears across partitions')
  x,y=sorted((i,j))
  key=(x,y)
  if key not in found:
   found[key]={'a_split':rows[x]['split'],'a_event':rows[x]['event'],'a_tweet_id':rows[x]['tweet_id'],
               'a_image_id':rows[x]['image_id'],'a_group_id':rows[x]['group_id'],
               'b_split':rows[y]['split'],'b_event':rows[y]['event'],'b_tweet_id':rows[y]['tweet_id'],
               'b_image_id':rows[y]['image_id'],'b_group_id':rows[y]['group_id'],
               'exact_identity':0,'exact_text':0,'near_text':0,'exact_image_bytes':0,'near_image_dhash':0,
               'text_hamming':'','image_hamming':''}
  out=found[key]
  if kind in ('near_text','near_image_dhash'):
   out['text_hamming' if kind=='near_text' else 'image_hamming']=distance
  out[kind]=1
 exact_identity=defaultdict(list);exact_text=defaultdict(list);exact_image=defaultdict(list)
 for i,r in enumerate(rows):
  for kind,key in [('tweet_id',r['tweet_id']),('image_id',r['image_id']),('group_id',r['group_id']),('image_path',r['image_path'])]:
   exact_identity[(kind,key)].append(i)
  if r['_text_sha']:exact_text[r['_text_sha']].append(i)
  if r['_image_sha']:exact_image[r['_image_sha']].append(i)
 def expand(index,kind):
  for indices in index.values():
   groups=defaultdict(list)
   for i in indices:groups[rows[i]['split']].append(i)
   for a,b in itertools.combinations(groups,2):
    for i in groups[a]:
     for j in groups[b]:
      record(i,j,kind,'')
      if len(found)>300000:raise RuntimeError('Too many cross-partition duplicate pairs; audit incomplete')
 expand(exact_identity,'exact_identity');expand(exact_text,'exact_text');expand(exact_image,'exact_image_bytes')
 indexed={id(r):i for i,r in enumerate(rows)}
 trows=[r for r in rows if r['_text_simhash'] is not None]
 # Candidate pairs indexed on filtered list; ensure threshold 3 => 4 x 16-bit bands.
 for i,j,d in candidate_pairs(trows,'_text_simhash',text_distance):
  if d>0:record(indexed[id(trows[i])],indexed[id(trows[j])],'near_text',d)
 # For image distance <=5, 6 bands not equal length; use 8 bands of 8, guaranteeing <=5 identical band.
 imgrows=[r for r in rows if r['_dhash'] is not None]
 for i,j,d in candidate_image(imgrows,image_distance):
  if d>0:record(indexed[id(imgrows[i])],indexed[id(imgrows[j])],'near_image_dhash',d)
 pairs=sorted(found.values(),key=lambda x:(x['a_split'],x['b_split'],x['a_event'],x['b_event'],x['a_tweet_id'],x['b_tweet_id']))
 bysplit=Counter(r['split'] for r in rows)
 cross_pair_kinds={k:sum(int(r[k]) for r in pairs) for k in ('exact_identity','exact_text','near_text','exact_image_bytes','near_image_dhash')}
 contaminated=defaultdict(set)
 for p in pairs:
  contaminated[p['a_split']].add((p['a_tweet_id'],p['a_image_id']))
  contaminated[p['b_split']].add((p['b_tweet_id'],p['b_image_id']))
 summary=[{'split':key,'records':bysplit[key],'flagged_records':len(contaminated[key]),
           'flagged_fraction':len(contaminated[key])/bysplit[key]} for key in s['scopes']]
 # A negative finding cannot establish no semantic duplicates (lexical simhash, dHash are partial screens).
 report={'stage':88,'status':'CROSS_EVENT_NEAR_DUPLICATE_AUDIT_COMPLETE',
         'created_utc':datetime.now(timezone.utc).isoformat(),
         'reserved_test_metadata_accessed':not exclude_reserved,
         'reserved_test_labels_used':False,'validation_labels_used':False,
         'source_csv_contains_labels':True,
         'label_access_caveat':'CSV source contains label column. Script parses rows but explicitly discards label values; this is metadata/content access, NOT a strictly blind test.',
         'test_predictions_generated':False,'model_inference_performed':False,'training_performed':False,
         'scopes':s['scopes'],'partition_record_counts':dict(bysplit),
         'unique_image_paths_hashed':len(img_cache),'image_fingerprint_failures':len(failures),
         'cross_partition_pair_count':len(pairs),'pair_counts_by_detection_type':cross_pair_kinds,
         'flagged_records_by_partition':{k:len(contaminated[k]) for k in s['scopes']},
         'text_simhash_max_distance':text_distance,'image_dhash_max_distance':image_distance,
         'all_image_fingerprints_complete':len(failures)==0,
         'near_duplicate_clearance_established':False,
         'test_ready_for_confirmatory_claim':False,
         'source_sha256':s['hashes'],
         'limitations':[
          'Lexical SimHash is not semantic embedding similarity and can miss paraphrases, translations, and short texts.',
          'Image dHash can miss crops, rotations, overlays, screenshots, or heavily edited images.',
          'A flagged image/text candidate may be legitimate reuse of generic disaster visuals; human review required.',
          'SHA-256 and exact-identity checks are reproducible; perceptual thresholds are heuristic and not a proof of independence.',
          'The original event test is historically annotation-exposed, not blind; this script does not access labels as a variable or evaluate models.',
          'If any image decode fails, no completeness claim may be made.',
          'The present audit checks humanitarian task only, not all other task manifests.',
         ]}
 return report,pairs,summary,failures

def candidate_image(rows,threshold=5,max_candidates=4000000):
 require(threshold==5,'Frozen dHash threshold must be five')
 buckets=defaultdict(list)
 for i,r in enumerate(rows):
  value=r['_dhash'];require(value is not None,'Null image hash')
  for b in range(8):buckets[(b,(value>>(8*b))&255)].append(i)
 cand=set()
 for ids in buckets.values():
  if len(ids)>3000:raise RuntimeError('Large image bucket; cannot guarantee full pair analysis')
  for i,j in itertools.combinations(ids,2):
   if rows[i]['split']==rows[j]['split']:continue
   cand.add((i,j))
   if len(cand)>max_candidates:raise RuntimeError('Image candidate capacity exceeded; refuse incomplete audit')
 return [(i,j,hamming(rows[i]['_dhash'],rows[j]['_dhash'])) for i,j in sorted(cand)
         if hamming(rows[i]['_dhash'],rows[j]['_dhash'])<=threshold]

def run(root,out,exclude_reserved=False,preflight=False):
 if preflight:
  s,rows=metadata(root,exclude_reserved)
  print('STEP88 PREFLIGHT PASS:',Counter(r['split'] for r in rows),'metadata projected; labels not used.')
  return
 require(not out.exists(),'Output exists; refusing overwrite: '+str(out)+'; run --verify instead')
 report,pairs,summary,failures=analyze(root,exclude_reserved)
 out.mkdir(parents=True)
 save_json(out/OUTPUTS[0],report)
 cols=['a_split','a_event','a_tweet_id','a_image_id','a_group_id','b_split','b_event','b_tweet_id','b_image_id','b_group_id',
       'exact_identity','exact_text','near_text','exact_image_bytes','near_image_dhash','text_hamming','image_hamming']
 save_csv(out/OUTPUTS[1],pairs,cols)
 save_csv(out/OUTPUTS[2],summary,['split','records','flagged_records','flagged_fraction'])
 save_csv(out/OUTPUTS[3],failures,['image_path','failure'])
 review=(f'# Step 88 — Cross-event duplicate audit\n\n**Status:** {report["status"]}\n\n'
         f'**Records:** {report["partition_record_counts"]}\n\n'
         f'**Flagged cross-partition record pairs:** {len(pairs)}\n\n'
         f'**Detection types (a pair may match several):** {report["pair_counts_by_detection_type"]}\n\n'
         f'**Image fingerprint failures:** {len(failures)}\n\n'
         'Flags are screening candidates, not confirmed train–test label leakage. Inspect before exclusion; do not tune with test labels.\n\n'
         'This stage processes metadata and text/image content from locked CSVs; original CSVs contain labels, but code discards them. '
         'Thus the test is not strictly blind. There is no model inference, class metric computation, or label inspection.\n\n'
         'Exact identity, normalized-text SHA and image-byte SHA find literal matches; lexical SimHash and image dHash screen near matches. '
         'They cannot rule out semantic/perceptual duplicates under other transformations.\n')
 (out/OUTPUTS[4]).write_text(review,encoding='utf-8')
 save_json(out/'step88_integrity.json',{'stage':88,'status':report['status'],'source_sha256':report['source_sha256'],
    'files_sha256':{name:sha(out/name) for name in OUTPUTS},'reserved_test_labels_used':False})
 print('STEP88 AUDIT COMPLETE:',out/OUTPUTS[0],'; cross-partition pairs:',len(pairs))

def verify(root,out):
 require(out.is_dir(),'Missing Step88 output directory')
 rep=json_read(out/OUTPUTS[0]);integrity=json_read(out/'step88_integrity.json')
 require(rep['status']=='CROSS_EVENT_NEAR_DUPLICATE_AUDIT_COMPLETE','Wrong Stage88 status')
 require(integrity.get('source_sha256')==rep.get('source_sha256'),'Source hashes not internally consistent')
 for name in OUTPUTS:require(sha(out/name)==integrity['files_sha256'][name],'Output changed: '+name)
 source_info=sources(root,exclude_reserved=not rep['reserved_test_metadata_accessed'])
 require(source_info['hashes']==rep['source_sha256'],'Locked source files changed')
 with (out/OUTPUTS[1]).open('r',encoding='utf-8',newline='') as f:
  require(len(list(csv.DictReader(f)))==rep['cross_partition_pair_count'],'Pair table count mismatch')
 print('STEP88 VERIFY PASS. Pair count:',rep['cross_partition_pair_count'])

def self_test():
 require(normalized('  Hello, WORLD!! ')== 'hello world','Normalize failed')
 require(hamming(0b101,0b001)==1,'Hamming failed')
 require(simhash('same words repeated')==simhash('same words repeated'),'SimHash nondeterministic')
 from PIL import Image
 import tempfile
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'test.png';Image.new('RGB',(32,32),(123,88,52)).save(p)
  require(isinstance(dhash(p),int),'Image dHash failed')
  rows=[{'split':'train','_dhash':12345678},{'split':'validation','_dhash':12345678},
        {'split':'test','_dhash':12345679}]
  require(len(candidate_image(rows))==3,'Image candidate coverage failed')
  t=[{'split':'train','v':111},{'split':'test','v':111}]
  require(len(candidate_pairs(t,'v',3))==1,'Text candidate coverage failed')
 print('STEP88 SELF-TEST PASS (Pillow, image hashing, similarity candidate coverage).')

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 mode=ap.add_mutually_exclusive_group(required=True)
 for flag in ('self-test','preflight','audit','verify'):mode.add_argument('--'+flag,action='store_true')
 ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
 ap.add_argument('--output',type=Path)
 ap.add_argument('--exclude-reserved',action='store_true',help='Do not open test CSV or Sri Lanka images; train versus validation only')
 a=ap.parse_args()
 root=a.root.resolve();out=a.output or root/'results'/OUTPUT
 if a.self_test:self_test()
 elif a.preflight:run(root,out,a.exclude_reserved,preflight=True)
 elif a.audit:run(root,out,a.exclude_reserved)
 else:verify(root,out)

if __name__=='__main__':
 try:main()
 except Exception as exc:
  print('STEP88 ERROR:',type(exc).__name__,str(exc),file=sys.stderr);sys.exit(1)
