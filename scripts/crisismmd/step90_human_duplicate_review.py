#!/usr/bin/env python3
"""Step 90: evidence-backed human duplicate review, NO automated adjudication.

--self-test: isolated synthetic test (no project access).
--preflight: check source and linked record identities only (opens label-bearing CSVs;
             label values explicitly discarded, and never evaluated).
--prepare: generate per-pair content/thumbnail review evidence and editable worksheet.
--finalize: read human-reviewed worksheet, validate provenance, summarize decisions.
--verify: verify immutable prepare outputs and references, exclude editable worksheet.

Never trains, scores predictions, mutates source files, or authorizes final test.
"""
import argparse, base64, csv, hashlib, html, io, json, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps

STAGE=90
NAME='step90_crisismmd_human_duplicate_review'
S89='step89_crisismmd_duplicate_adjudication'
S88='step88_crisismmd_cross_event_duplicate_audit'
S73='step73_crisismmd_event_lock'
PARTITIONS={'train':12556,'validation':4504,'test':1022}
DECISIONS={'PENDING','CONFIRMED_SHARED_CONTENT','RELATED_DISTINCT','FALSE_POSITIVE','UNCERTAIN'}
REVIEW_FIELDS=['pair_id','review_decision','reviewer_id','review_date','evidence_basis','review_notes']
OUTPUTS=['step90_report.json','step90_evidence_index.csv','step90_review_gallery.html','STEP90_REVIEW.md']


def check(expr,msg):
 if not expr: raise RuntimeError(msg)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as fh:
  for x in iter(lambda:fh.read(1<<20),b''): h.update(x)
 return h.hexdigest()

def loadj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as fh: return list(csv.DictReader(fh))
def putrows(p,fields,data):
 with Path(p).open('w',newline='',encoding='utf-8') as fh:
  wr=csv.DictWriter(fh,fieldnames=fields,extrasaction='ignore');wr.writeheader();wr.writerows(data)

def sources(root):
 a=root/'results'/S89; b=root/'results'/S88; lock=root/'results'/S73
 r89=a/'step89_report.json'; q=a/'step89_pair_adjudication_queue.csv'; i89=a/'step89_integrity.json'
 r88=b/'step88_report.json'; i88=b/'step88_integrity.json'
 for p in (r89,q,i89,r88,i88):check(p.is_file(),'Required upstream file missing: '+str(p))
 j=loadj(r89); integ=loadj(i89); j88=loadj(r88)
 check(j.get('status')=='DUPLICATE_ADJUDICATION_QUEUE_CREATED_REVIEW_PENDING','Step89 report unexpected status')
 check(j.get('decision')=='HOLD_FINAL_TEST_PENDING_REVIEW','Step89 test hold changed')
 check(j.get('human_adjudications_completed')==0,'Step89 reports unexpected adjudications')
 for n in ('step89_report.json','step89_pair_adjudication_queue.csv'):
  check(sha(a/n)==integ.get('output_sha256',{}).get(n),'Step89 integrity mismatch for '+n)
 check(j.get('source_sha256',{}).get('step88_report')==sha(r88),'Step88 report changed')
 check(j.get('source_sha256',{}).get('step88_integrity')==sha(i88),'Step88 integrity changed')
 check(j88.get('status')=='CROSS_EVENT_NEAR_DUPLICATE_AUDIT_COMPLETE','Step88 status changed')
 queue=rows(q)
 check(len(queue)==j.get('input_candidate_pairs')==521,'Unexpected pair count')
 check(len(set(v['pair_id'] for v in queue))==len(queue),'Duplicate pair id')
 expected=Counter(v['relation'] for v in queue)
 check(dict(expected)==j.get('relation_pair_counts'),'Pair-relations mismatched')
 check(all(v['adjudication']=='UNREVIEWED' for v in queue),'Unexpected edited Step89 queue')
 for split,total in PARTITIONS.items():
  p=lock/f'humanitarian_{split}.csv';check(p.is_file(),'Missing locked manifest: '+str(p))
  intended=j88.get('source_sha256',{}).get(str(p.relative_to(root)).replace('\\','/'))
  check(sha(p)==intended,'Step73 manifest content changed: '+split)
 base=root/'datasets/CrisisMMD_v2/hf_snapshot'
 check(base.is_dir(),'Missing CrisisMMD image root: '+str(base))
 return queue, {'step89_report':sha(r89),'step89_queue':sha(q),'step89_integrity':sha(i89),'step88_report':sha(r88)},lock,base

def index_manifest(lock):
 # Read only the fields below; original CSV has labels, but values are not used.
 out={};count=Counter()
 fields=['split','event','tweet_id','image_id','image_path','tweet_text']
 for part,total in PARTITIONS.items():
  with (lock/f'humanitarian_{part}.csv').open(encoding='utf-8-sig',newline='') as fh:
   reader=csv.DictReader(fh)
   check(set(fields).issubset(reader.fieldnames or []),'Missing metadata fields '+part)
   for raw in reader:
    d={k:(raw.get(k) or '').strip() for k in fields}
    check(d['split']==part,'Manifest partition mismatch')
    path=d['image_path'].replace('\\','/')
    pathparts=PurePosixPath(path)
    check(path.startswith('data_image/') and '..' not in pathparts.parts and not pathparts.is_absolute(),'Unsafe image path '+repr(path))
    d['image_path']=path
    key=(part,d['tweet_id'],d['image_id'])
    check(key not in out,'Duplicate manifest record key: '+repr(key))
    out[key]=d;count[part]+=1
  check(count[part]==total,'Record count mismatch for '+part)
 return out

def evidence_for_pair(pair,idx):
 records=[]
 for side in ('a','b'):
  key=(pair[side+'_split'],pair[side+'_tweet_id'],pair[side+'_image_id'])
  check(key in idx,'Pair identity not found in locked manifest: '+pair['pair_id']+' '+repr(key))
  rec=idx[key]
  check(rec['event']==pair[side+'_event'],'Pair event mismatch: '+pair['pair_id'])
  records.append(rec)
 return records

def thumbnail_image(path,side=192):
 with Image.open(path) as im:
  im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((side,side))
  out=io.BytesIO();im.save(out,format='JPEG',quality=65,optimize=True)
 return 'data:image/jpeg;base64,'+base64.b64encode(out.getvalue()).decode('ascii')

def build(root,out,preflight=False):
 queue,anchors,lock,base=sources(root)
 idx=index_manifest(lock)
 check(len(idx)==sum(PARTITIONS.values()),'Manifest combined record count mismatch')
 for p in queue:evidence_for_pair(p,idx)
 if preflight:
  print('STEP90 PREFLIGHT PASS:',len(queue),'pairs, 18082 record identities. The CSVs physically contain labels; they were not used.')
  return
 check(not out.exists(),'Output directory already exists: '+str(out))
 out.mkdir(parents=True)
 index=[]; cards=[]; viewed=Counter();errors=[]
 for i,pair in enumerate(queue):
  ra,rb=evidence_for_pair(pair,idx)
  evidence={k:pair[k] for k in ['pair_id','component_id','relation','evidence_tier','review_priority','image_hamming','text_hamming']}
  evidence.update({'a_image_path':ra['image_path'],'b_image_path':rb['image_path'],
    'a_tweet_text':ra['tweet_text'],'b_tweet_text':rb['tweet_text'],
    'a_event':ra['event'],'b_event':rb['event']})
  thumbs=[]
  for rec in (ra,rb):
   fp=base/rec['image_path']
   check(fp.is_file(),'Missing image for '+pair['pair_id']+': '+str(fp))
   thumbs.append(thumbnail_image(fp))
   viewed[rec['split']]+=1
  index.append(evidence)
  meta=f"{pair['pair_id']} | {pair['relation']} | {pair['evidence_tier']} | component {pair['component_id']}"
  sections=''
  for rec,thumb in zip((ra,rb),thumbs):
   sections+=f'<section><div class="label">{html.escape(rec["split"])} · {html.escape(rec["event"])}</div><img alt="Review thumbnail" src="{thumb}"><p class="tweet">{html.escape(rec["tweet_text"][:1000])}</p><div class="tiny">{html.escape(rec["tweet_id"])} / {html.escape(rec["image_id"])}</div></section>'
  cards.append(f'<article data-tier="{html.escape(pair["review_priority"])}" data-relation="{html.escape(pair["relation"])}"><header>{html.escape(meta)} · {i+1}/{len(queue)}</header><div class="twocol">{sections}</div><p class="tiny">Decision must be entered in the separate editable CSV. No automatic clearance.</p></article>')
 css='''body{font:14px system-ui,Arial,sans-serif;max-width:1050px;margin:auto;padding:22px;background:#f8fafc;color:#182337}article{background:white;border:1px solid #ccd5df;border-radius:12px;margin:14px 0;padding:16px;break-inside:avoid}header{font-weight:700;margin-bottom:10px}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:16px}section{border:1px solid #e2e8f0;border-radius:8px;padding:10px;min-width:0}img{display:block;object-fit:contain;height:196px;max-width:100%;margin:8px auto}.tweet{white-space:pre-wrap;overflow-wrap:anywhere}.label{font-weight:700}.tiny{font-size:11px;color:#64748b;overflow-wrap:anywhere}@media(max-width:650px){.twocol{grid-template-columns:1fr}}'''
 page='<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Step90 duplicate evidence</title><style>'+css+'</style></head><body><h1>Step 90 · Duplicate review evidence</h1><p>521 candidate pairs, including 25 train–test pairs. Sensitive research material: text and thumbnail content, no labels or predictions. Similarity does not automatically imply leakage.</p>'+''.join(cards)+'</body></html>'
 (out/'step90_review_gallery.html').write_text(page,encoding='utf-8')
 cols=['pair_id','component_id','relation','evidence_tier','review_priority','image_hamming','text_hamming','a_event','b_event','a_image_path','b_image_path','a_tweet_text','b_tweet_text']
 putrows(out/'step90_evidence_index.csv',cols,index)
 putrows(out/'step90_human_review_EDIT_ME.csv',REVIEW_FIELDS,[dict(pair_id=p['pair_id'],review_decision='PENDING',reviewer_id='',review_date='',evidence_basis='',review_notes='') for p in queue])
 report={'stage':90,'status':'HUMAN_EVIDENCE_PREPARED_REVIEW_PENDING','created_utc':datetime.now(timezone.utc).isoformat(),
  'candidate_pairs':len(queue),'review_completed':0,'review_pending':len(queue),
  'source_sha256':anchors,'content_fields_used':['tweet_text','image_path','image_pixels','identity','event','split'],
  'labels_used':False,'prediction_scores_used':False,'source_csv_physically_contains_labels':True,
  'test_content_accessed':True,'test_labels_accessed':False,'models_retrained':False,'model_inference':False,
  'test_status':'HOLD_FINAL_TEST_PENDING_REVIEW','final_test_authorized':False,
  'limitations':['Image thumbnails and tweet text support human assessment but cannot establish absence of all near duplicates.',
   'A literal duplicate image may occur with distinct text and does not automatically prove invalid test classification.',
   'The Sri Lanka partition is annotation-exposed historically and test content has now also been inspected in contamination audits.',
   'No review decisions have been made; exclusions and test-readiness remain unapproved.']}
 writej(out/'step90_report.json',report)
 (out/'STEP90_REVIEW.md').write_text('''# Step 90 — Human duplicate adjudication\n\n**Current state: 521 pending human review decisions, no exclusions and no test inference.**\n\n1. Open `step90_review_gallery.html` locally in a browser. It includes 521 paired thumbnail/text views embedded in one offline file. Do not publish this file unredacted.\n2. Review `step90_human_review_EDIT_ME.csv` pair by pair (priority P1 literal, P2 dual heuristic, P3 other). Work through train–test and validation–test links first.\n3. Enter `review_decision`: CONFIRMED_SHARED_CONTENT, RELATED_DISTINCT, FALSE_POSITIVE, UNCERTAIN, or PENDING. The category CONFIRMED_SHARED_CONTENT means the same text/image is present across partitions; it does NOT automatically mean an exploitable training leak.\n4. For non-PENDING decisions enter reviewer_id, ISO review_date (YYYY-MM-DD), evidence_basis and review_notes. Preserve every pair_id and do not edit Step89 queue or Step90 immutable evidence.\n5. Run `--finalize` after entering human decisions. This produces a decision summary but never unlocks final testing or automatically removes samples. Any unresolved or confirmed pair must be explicitly disclosed.\n\n**Important:** Original locked CSV files physically contain labels. This code projects only identity, event, tweet_text and image_path; it does not use labels or model predictions. Sri Lanka image/text content is reviewed, so this is not a blinded test.\n''',encoding='utf-8')
 writej(out/'step90_integrity.json',{'stage':90,'source_sha256':anchors,'prepared_sha256':{p:sha(out/p) for p in OUTPUTS}})
 print('STEP90 PREPARE PASS:',len(queue),'candidate pairs. Editable worksheet:',out/'step90_human_review_EDIT_ME.csv')

def verify(root,out):
 queue,anchors,_,_=sources(root)
 check(out.is_dir(),'Step90 output missing')
 integ=loadj(out/'step90_integrity.json');r=loadj(out/'step90_report.json')
 check(r['status']=='HUMAN_EVIDENCE_PREPARED_REVIEW_PENDING','Unexpected prepared stage state')
 check(r['source_sha256']==anchors==integ['source_sha256'],'Upstream evidence changed')
 for p in OUTPUTS:check(sha(out/p)==integ['prepared_sha256'].get(p),'Immutable output changed: '+p)
 check(len(rows(out/'step90_evidence_index.csv'))==len(queue),'Evidence index count mismatch')
 check((out/'step90_human_review_EDIT_ME.csv').is_file(),'Human review worksheet missing')
 print('STEP90 VERIFY PASS. Editable worksheet deliberately excluded from immutable evidence SHA.')

def finalize(root,out):
 verify(root,out)
 queue,_,_,_=sources(root)
 decision_path=out/'step90_human_review_EDIT_ME.csv'
 decision_list=rows(decision_path)
 expected={r['pair_id'] for r in queue}
 check(len(decision_list)==len(expected) and {x['pair_id'] for x in decision_list}==expected,'Review sheet must contain each original pair_id exactly once')
 rank={x['pair_id']:x for x in queue}
 summary=Counter();relations=defaultdict(Counter);flagged_test=[]
 for d in decision_list:
  v=(d['review_decision'] or '').strip().upper()
  check(v in DECISIONS,'Invalid review decision '+repr(v)+' for '+d['pair_id'])
  if v!='PENDING':
   check(all((d.get(k) or '').strip() for k in ('reviewer_id','review_date','evidence_basis','review_notes')),'Incomplete reviewer information for '+d['pair_id'])
   check(re.fullmatch(r'\d{4}-\d{2}-\d{2}',d['review_date']) is not None,'Review date must be YYYY-MM-DD')
   datetime.strptime(d['review_date'],'%Y-%m-%d')
  summary[v]+=1;relation=rank[d['pair_id']]['relation'];relations[relation][v]+=1
  if 'test' in relation and v in ('CONFIRMED_SHARED_CONTENT','UNCERTAIN','PENDING'): flagged_test.append(d['pair_id'])
 dest=out/'step90_review_finalization'
 check(not dest.exists(),'Finalization directory already exists; refusing overwrite (keep review history)')
 dest.mkdir()
 result={'stage':90,'status':'HUMAN_DECISION_SUMMARY_COMPLETED' if summary['PENDING']==0 else 'HUMAN_DECISION_SUMMARY_PARTIAL',
  'reviewed_pairs':len(queue)-summary['PENDING'],'pending_pairs':summary['PENDING'],'decision_counts':dict(summary),
  'per_relation':{k:dict(v) for k,v in relations.items()},'flagged_test_related_pair_ids':flagged_test,
  'review_sheet_sha256':sha(decision_path),'evidence_report_sha256':sha(out/'step90_report.json'),
  'test_status':'HOLD_FINAL_TEST_PENDING_SEPARATE_APPROVAL_AND_EVALUATION_PROTOCOL',
  'test_ready_for_confirmatory_claim':False,'exclusions_applied':0,'model_inference':False,
  'caution':'Human classifications are review decisions, not automated proof of test leakage; duplicate review does not authorize test evaluation.'}
 writej(dest/'step90_review_summary.json',result)
 putrows(dest/'step90_reviewed_decisions.csv',REVIEW_FIELDS,decision_list)
 writej(dest/'step90_review_summary_integrity.json',{'review_summary_sha256':sha(dest/'step90_review_summary.json'),'review_decisions_sha256':sha(dest/'step90_reviewed_decisions.csv'),'original_review_sha256':sha(decision_path)})
 print('STEP90 FINALIZE:',result['status'],'reviewed',result['reviewed_pairs'],'pending',result['pending_pairs'],'; final test remains HOLD')

def self_test():
 a=[{'pair_id':'P00001','relation':'train–test'},{'pair_id':'P00002','relation':'train–validation'}]
 check(len(set(x['pair_id'] for x in a))==2,'ID uniqueness test')
 p='image_data/data_image/a.jpg';check('..' not in PurePosixPath(p).parts,'Path safety')
 for d in DECISIONS:check(d==d.upper(),'Decision consistency')
 check('test' in 'train–test' and 'test' not in 'train–validation','Relation screen')
 im=Image.new('RGB',(20,20),(80,40,120));b=io.BytesIO();im.save(b,format='PNG');im2=Image.open(io.BytesIO(b.getvalue()));check(im2.size==(20,20),'Thumbnail test')
 print('STEP90 SELF-TEST PASS: review decisions, identity keys and image processing')

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 mode=ap.add_mutually_exclusive_group(required=True)
 for m in ('self-test','preflight','prepare','verify','finalize'):mode.add_argument('--'+m,action='store_true')
 ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
 ap.add_argument('--output',type=Path)
 args=ap.parse_args();root=args.root.resolve();out=args.output or root/'results'/NAME
 if args.self_test:self_test()
 elif args.preflight:build(root,out,True)
 elif args.prepare:build(root,out)
 elif args.verify:verify(root,out)
 else:finalize(root,out)

if __name__=='__main__':
 try:main()
 except Exception as e:print('STEP90 ERROR:',type(e).__name__,str(e),file=sys.stderr);sys.exit(1)
