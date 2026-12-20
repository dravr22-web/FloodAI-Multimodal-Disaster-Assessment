#!/usr/bin/env python3
"""Step89: read-only adjudication queue and cross-partition duplicate impact.

Consumes only Step88 identity-only candidate pairs and provenance reports; NEVER opens
locked record manifests, raw images, tweet text, labels or model outputs. Generates
candidate-specific review forms and conservative sensitivity inventories. Does not
approve exclusions or decide whether Sri Lanka is a blind holdout.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict

STAGE=89
STEP88_DIR='step88_crisismmd_cross_event_duplicate_audit'
STEP89_DIR='step89_crisismmd_duplicate_adjudication'
EXPECTED_88='CROSS_EVENT_NEAR_DUPLICATE_AUDIT_COMPLETE'
PAIR_COLS=['a_split','a_event','a_tweet_id','a_image_id','a_group_id','b_split','b_event','b_tweet_id','b_image_id','b_group_id','exact_identity','exact_text','near_text','exact_image_bytes','near_image_dhash','text_hamming','image_hamming']
SPLITS=('train','validation','test')
COUNTS={'train':12556,'validation':4504,'test':1022}
REQUIRED_88=['step88_report.json','step88_cross_partition_pairs.csv','step88_partition_summary.csv','step88_image_fingerprint_failures.csv','STEP88_REVIEW.md']
OUTPUTS=['step89_report.json','step89_relation_counts.csv','step89_pair_adjudication_queue.csv','step89_duplicate_components.csv','step89_partition_impact.csv','step89_sensitivity_record_ids.csv','step89_review_decisions_template.csv','STEP89_REVIEW.md']

def insist(cond,msg):
 if not cond:raise RuntimeError(msg)

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
 return h.hexdigest()

def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def putj(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def readcsv(p):
 with Path(p).open('r',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def putcsv(p,cols,rows):
 with Path(p).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)

def anchor(root):
 d=root/'results'/STEP88_DIR
 insist(d.is_dir(),'Missing Step88 output directory: '+str(d))
 report=readj(d/'step88_report.json'); integ=readj(d/'step88_integrity.json')
 insist(report.get('status')==EXPECTED_88,'Step88 report incomplete')
 insist(report.get('scopes')==list(SPLITS),'Step88 was not run on all three partitions')
 insist(report.get('image_fingerprint_failures')==0 and report.get('all_image_fingerprints_complete') is True,'Image fingerprinting incomplete')
 insist(report.get('model_inference_performed') is False and report.get('test_predictions_generated') is False,'Step88 accessed model prediction outputs')
 insist(report.get('reserved_test_labels_used') is False,'Step88 reports test-label access')
 insist(report.get('partition_record_counts')==COUNTS,'Unexpected partition counts')
 insist(integ.get('source_sha256')==report.get('source_sha256'),'Step88 source hash mismatch')
 for n in REQUIRED_88:
  insist((d/n).is_file(),'Step88 source file missing: '+n)
  insist(sha(d/n)==integ.get('files_sha256',{}).get(n),'Step88 source integrity mismatch: '+n)
 p=readcsv(d/'step88_cross_partition_pairs.csv')
 insist(len(p)==report.get('cross_partition_pair_count'),'Step88 candidate count mismatch')
 insist(all(set(PAIR_COLS).issubset(x.keys()) for x in p),'Step88 pair columns missing')
 return d,report,p

def node(row,side):
 return (row[f'{side}_split'],row[f'{side}_tweet_id'],row[f'{side}_image_id'])

def value_flag(row,k):
 v=row[k];insist(v in ('0','1'),'Invalid flag in pair file: '+k)
 return v=='1'

def pair_class(row):
 if value_flag(row,'exact_identity'):return 'exact_identity'
 if value_flag(row,'exact_image_bytes'):return 'exact_image_bytes'
 if value_flag(row,'exact_text'):return 'exact_normalized_text'
 if value_flag(row,'near_image_dhash') and value_flag(row,'near_text'):return 'dual_heuristic'
 if value_flag(row,'near_image_dhash'):return 'image_dhash_candidate'
 if value_flag(row,'near_text'):return 'text_simhash_candidate'
 raise RuntimeError('Pair with no detection signal')

def relation(a,b):
 return '–'.join(sorted((a,b),key=lambda v:SPLITS.index(v)))

class DSU:
 def __init__(self):self.p={};self.rank={}
 def find(self,x):
  if x not in self.p:self.p[x]=x;self.rank[x]=0
  if self.p[x]!=x:self.p[x]=self.find(self.p[x])
  return self.p[x]
 def union(self,x,y):
  a,b=self.find(x),self.find(y)
  if a==b:return
  if self.rank[a]<self.rank[b]:a,b=b,a
  self.p[b]=a
  if self.rank[a]==self.rank[b]:self.rank[a]+=1

def analyze_pairs(pairs):
 seen=set();dsu=DSU();classes=Counter();relations=Counter();exact_nodes=defaultdict(set);candidate_nodes=defaultdict(set);component_edges=defaultdict(list)
 queue=[]
 for i,row in enumerate(pairs,1):
  a,b=node(row,'a'),node(row,'b')
  insist(all(a) and all(b),'Blank pair identity')
  insist(a[0] in SPLITS and b[0] in SPLITS and a[0]!=b[0],'Not a valid cross-partition pair')
  insist(row['a_event'] != row['b_event'],'Same-event cross-partition anomaly')
  key=tuple(sorted((a,b)))
  insist(key not in seen,'Repeated pair in Step88 table');seen.add(key)
  category=pair_class(row)
  dsu.union(a,b)
  rel=relation(a[0],b[0])
  classes[category]+=1;relations[(rel,category)]+=1
  for nd in (a,b):candidate_nodes[nd[0]].add(nd)
  exact=value_flag(row,'exact_identity') or value_flag(row,'exact_image_bytes') or value_flag(row,'exact_text')
  if exact:
   for nd in (a,b):exact_nodes[nd[0]].add(nd)
  queue.append({'pair_id':f'P{i:05d}','relation':rel,'evidence_tier':category,
   'a_split':a[0],'a_event':row['a_event'],'a_tweet_id':a[1],'a_image_id':a[2],
   'b_split':b[0],'b_event':row['b_event'],'b_tweet_id':b[1],'b_image_id':b[2],
   'exact_image_bytes':int(value_flag(row,'exact_image_bytes')),'exact_text':int(value_flag(row,'exact_text')),
   'near_image_dhash':int(value_flag(row,'near_image_dhash')),'near_text':int(value_flag(row,'near_text')),
   'image_hamming':row['image_hamming'],'text_hamming':row['text_hamming'],
   'review_priority':'P1_LITERAL' if exact else ('P2_DUAL' if category=='dual_heuristic' else 'P3_HEURISTIC'),
   'adjudication':'UNREVIEWED','notes':''})
 # components
 comp=defaultdict(list)
 for nd in dsu.p:comp[dsu.find(nd)].append(nd)
 grouped=[]; comp_map={}
 for k,members in comp.items():
  grouped.append((tuple(sorted(members)),members))
 grouped.sort(key=lambda x:x[0]); components=[]
 for i,(_,members) in enumerate(grouped,1):
  cid=f'C{i:05d}';cs=Counter(m[0] for m in members)
  for m in members:comp_map[m]=cid
  components.append({'component_id':cid,'total_records':len(members),
   'train_records':cs['train'],'validation_records':cs['validation'],'test_records':cs['test'],
   'crosses_train_test':int(cs['train']>0 and cs['test']>0),
   'crosses_train_validation':int(cs['train']>0 and cs['validation']>0),
   'crosses_validation_test':int(cs['validation']>0 and cs['test']>0)})
 for q in queue:q['component_id']=comp_map[(q['a_split'],q['a_tweet_id'],q['a_image_id'])]
 # robust sensitive record IDs: explicit exact flags vs any heuristic candidate
 sens=[]; all_nodes=set().union(*candidate_nodes.values()) if candidate_nodes else set()
 exact_all=set().union(*exact_nodes.values()) if exact_nodes else set()
 for s,tweet,image in sorted(all_nodes):
  sens.append({'split':s,'tweet_id':tweet,'image_id':image,
   'component_id':comp_map[(s,tweet,image)],'has_literal_match':int((s,tweet,image) in exact_all),
   'has_any_flagged_match':1,
   'handling':'DO_NOT_EXCLUDE_AUTOMATICALLY'})
 impact=[]
 for split in SPLITS:
  n=len(candidate_nodes[split]);e=len(exact_nodes[split]);total=COUNTS[split]
  impact.append({'split':split,'total_records':total,'any_candidate_records':n,'any_candidate_fraction':n/total,
    'literal_match_records':e,'literal_match_fraction':e/total,
    'unflagged_if_broad_sensitivity':total-n,'unflagged_if_literal_sensitivity':total-e,
    'automatic_exclusion_approved':0})
 relation_rows=[]
 for rel in ('train–validation','train–test','validation–test'):
  for category in ('exact_identity','exact_image_bytes','exact_normalized_text','dual_heuristic','image_dhash_candidate','text_simhash_candidate'):
   relation_rows.append({'relation':rel,'evidence_tier':category,'pair_count':relations[(rel,category)]})
 return {'queue':queue,'components':components,'sensitivity':sens,'impact':impact,'relations':relation_rows,
  'class_counts':dict(classes),'relation_totals':dict(Counter(q['relation'] for q in queue)),
  'component_count':len(components),'exact_nodes':exact_nodes,'candidate_nodes':candidate_nodes}

def create(root,out,preflight=False):
 d,src,pairs=anchor(root)
 if preflight:
  print('STEP89 PREFLIGHT PASS:',len(pairs),'Step88 candidate pairs, all three partitions; no label or image access')
  return
 insist(not out.exists(),'Output directory already exists; refusing overwrite: '+str(out))
 a=analyze_pairs(pairs)
 # Double check Step88 per-partition flags independently from pairs
 for s in SPLITS:insist(len(a['candidate_nodes'][s])==src['flagged_records_by_partition'][s], 'Flagged record mismatch for '+s)
 # Independently recover multi-label per-signal counts (not exclusive categories)
 for k in ('exact_identity','exact_text','near_text','exact_image_bytes','near_image_dhash'):
  insist(sum(value_flag(r,k) for r in pairs)==src['pair_counts_by_detection_type'][k], 'Detection count mismatch '+k)
 out.mkdir(parents=True)
 gate={'stage':89,'status':'DUPLICATE_ADJUDICATION_QUEUE_CREATED_REVIEW_PENDING',
  'created_utc':datetime.now(timezone.utc).isoformat(), 'source_sha256':{
   'step88_report':sha(d/'step88_report.json'),'step88_integrity':sha(d/'step88_integrity.json'),
   'step88_pairs':sha(d/'step88_cross_partition_pairs.csv')},
  'input_candidate_pairs':len(pairs),'exclusive_evidence_tier_counts':a['class_counts'],
  'relation_pair_counts':a['relation_totals'],'connected_components':a['component_count'],
  'partition_impact':a['impact'],'pairs_requiring_adjudication':len(pairs),
  'human_adjudications_completed':0,'near_duplicate_clearance_established':False,
  'test_ready_for_confirmatory_claim':False,
  'model_inference_performed':False,'training_performed':False,'original_manifests_opened':False,
  'validation_or_test_labels_read':False,'test_images_or_text_read':False,
  'decision':'HOLD_FINAL_TEST_PENDING_REVIEW',
  'interpretation':'Exact-image-byte matches establish literal shared image content, not by themselves proof of training leakage. Heuristic near matches require human adjudication. No records excluded.',
  'sensitivity_warning':'Flag-based unflagged counts are potential descriptive sensitivity subsets only; removing records after inspecting outcomes can introduce bias. Freeze any protocol before use.',
  'limitations':['Results are computed from the Step88 pairs CSV only; cannot inspect pair content or ground truth.',
  'Step88 audit already accessed Sri Lanka unlabeled content; its publisher labels existed historically.',
  'Cross-partition near-duplicate heuristics can both overflag and miss important repetitions.',
  'A connected component may contain chains of pairwise similarities; not all members necessarily share identical content.',
  'Event independence and credible confirmatory generalization are not established by this queue.',
  'Neither existing model predictions nor validation/test labels were used here.']}
 putj(out/'step89_report.json',gate)
 queuecols=['pair_id','component_id','relation','evidence_tier','review_priority','a_split','a_event','a_tweet_id','a_image_id',
 'b_split','b_event','b_tweet_id','b_image_id','exact_image_bytes','exact_text','near_image_dhash','near_text','image_hamming','text_hamming','adjudication','notes']
 putcsv(out/'step89_pair_adjudication_queue.csv',queuecols,a['queue'])
 putcsv(out/'step89_relation_counts.csv',['relation','evidence_tier','pair_count'],a['relations'])
 putcsv(out/'step89_duplicate_components.csv',['component_id','total_records','train_records','validation_records','test_records','crosses_train_test','crosses_train_validation','crosses_validation_test'],a['components'])
 putcsv(out/'step89_partition_impact.csv',['split','total_records','any_candidate_records','any_candidate_fraction','literal_match_records','literal_match_fraction','unflagged_if_broad_sensitivity','unflagged_if_literal_sensitivity','automatic_exclusion_approved'],a['impact'])
 putcsv(out/'step89_sensitivity_record_ids.csv',['split','tweet_id','image_id','component_id','has_literal_match','has_any_flagged_match','handling'],a['sensitivity'])
 putcsv(out/'step89_review_decisions_template.csv',['pair_id','review_decision','reviewer_id','review_date','evidence_basis','review_notes'],
  [{'pair_id':q['pair_id'],'review_decision':'PENDING','reviewer_id':'','review_date':'','evidence_basis':'','review_notes':''} for q in a['queue']])
 txt=f'''# Step 89 — Cross-partition duplicate adjudication and impact\n\n**Status:** {gate['status']}\n\n**Source:** locked Step88 candidate file (SHA-256 verified). No raw CSV manifests, content, label or prediction outputs opened in this stage.\n\n**Candidate pairs:** {len(pairs)}. **Connected components:** {a['component_count']}.\n\n## Pair relations\n\n'''
 for rel,v in sorted(a['relation_totals'].items()):txt+=f'- {rel}: {v} candidate pairs\n'
 txt+='\n## Per-partition flags (NOT confirmed leaked records)\n\n'
 for x in a['impact']:txt+=f"- {x['split']}: {x['any_candidate_records']} any flags; {x['literal_match_records']} with literal evidence; denominator {x['total_records']}\n"
 txt+='''\n## Review protocol\n\n1. Review P1 literal evidence first, then dual heuristics, then individual visual/text heuristic candidates.\n2. Use `step89_review_decisions_template.csv` as the **editable human review form**, never change the original Step88 evidence or Step89 audit outputs. Each row must keep its immutable pair ID.\n3. Decisions should be VERIFIED_SAME_IMAGE, VERIFIED_SAME_TEXT, RELATED_NOT_DUPLICATE, UNCERTAIN, or NOT_DUPLICATE. These categories require human evidence; no automatic decisions have been made.\n4. Reviewers should document if content is generic stock/reused imagery, duplicated news, or repeated event imagery, and whether relevance to training/test contamination is established.\n5. Any later literal-only or broad sensitivity analysis must be separately predeclared; raw exclusion inventories here do not authorize removal, label inspection, inference or score comparison.\n\n**Critical:** Test labels must not be consulted to adjudicate duplicates. These flags are not evidence that the frozen model observed the exact test tweet during training.\n\nThe Step88 test content audit was not blind. The Stage89 script consumes identity metadata and record IDs from Step88 pairs but no original test content.\n'''
 (out/'STEP89_REVIEW.md').write_text(txt,encoding='utf-8')
 putj(out/'step89_integrity.json',{'stage':89,'status':gate['status'],'source_sha256':gate['source_sha256'],
 'output_sha256':{name:sha(out/name) for name in OUTPUTS}})
 print('STEP89 AUDIT COMPLETE:',out/'step89_report.json','; pairs:',len(pairs),'components:',a['component_count'])

def verify(root,out):
 insist(out.is_dir(),'Step89 output missing')
 d,src,pairs=anchor(root)
 rep=readj(out/'step89_report.json');integrity=readj(out/'step89_integrity.json')
 insist(rep['status']=='DUPLICATE_ADJUDICATION_QUEUE_CREATED_REVIEW_PENDING','Step89 not in expected state')
 for n in OUTPUTS:insist(sha(out/n)==integrity.get('output_sha256',{}).get(n),'Step89 output changed: '+n)
 insist(rep.get('source_sha256')==integrity.get('source_sha256'),'Step89 integrity source mismatch')
 insist(rep['source_sha256']=={'step88_report':sha(d/'step88_report.json'),'step88_integrity':sha(d/'step88_integrity.json'),
   'step88_pairs':sha(d/'step88_cross_partition_pairs.csv')},'Step88 source changed')
 insist(len(readcsv(out/'step89_pair_adjudication_queue.csv'))==len(pairs),'Adjudication queue row count changed')
 insist(len(readcsv(out/'step89_review_decisions_template.csv'))==len(pairs),'Review template count changed')
 print('STEP89 VERIFY PASS:',len(pairs),'candidate pairs; NO test label access')

def self_test():
 p=[{'a_split':'train','a_event':'x','a_tweet_id':'1','a_image_id':'a','a_group_id':'g1',
     'b_split':'test','b_event':'y','b_tweet_id':'2','b_image_id':'b','b_group_id':'g2',
     'exact_identity':'0','exact_text':'0','near_text':'0','exact_image_bytes':'1','near_image_dhash':'0','text_hamming':'','image_hamming':''},
    {'a_split':'validation','a_event':'z','a_tweet_id':'3','a_image_id':'c','a_group_id':'g3',
     'b_split':'test','b_event':'y','b_tweet_id':'2','b_image_id':'b','b_group_id':'g2',
     'exact_identity':'0','exact_text':'0','near_text':'1','exact_image_bytes':'0','near_image_dhash':'0','text_hamming':'2','image_hamming':''}]
 r=analyze_pairs(p)
 insist(len(r['queue'])==2 and r['component_count']==1,'Component/queue analysis incorrect')
 insist(len(r['exact_nodes']['test'])==1 and len(r['candidate_nodes']['test'])==1,'Literal/broad tiers incorrect')
 insist(r['relation_totals']=={'train–test':1,'validation–test':1},'Pair relation breakdown incorrect')
 print('STEP89 SELF-TEST PASS: classifications, components, literal/broad impact and pairing.')

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 modes=parser.add_mutually_exclusive_group(required=True)
 for m in ('self-test','preflight','audit','verify'):modes.add_argument('--'+m,action='store_true')
 parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
 parser.add_argument('--output',type=Path)
 a=parser.parse_args();root=a.root.resolve();out=a.output or (root/'results'/STEP89_DIR)
 if a.self_test:self_test()
 elif a.preflight:create(root,out,preflight=True)
 elif a.audit:create(root,out)
 else:verify(root,out)

if __name__=='__main__':
 try:main()
 except Exception as e:print('STEP89 ERROR:',type(e).__name__,str(e),file=sys.stderr);sys.exit(1)
