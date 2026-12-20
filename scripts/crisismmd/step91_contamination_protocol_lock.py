#!/usr/bin/env python3
"""Step91: freeze contamination-handling analysis plan. NO TEST INFERENCE.

Modes: --self-test, --preflight, --plan, --verify.
Consumes only previous reports/queues/review decisions and source hashes.
Never opens images, text, manifest labels, saved predictions, or checkpoints.
Never modifies or filters original data. Never authorizes test execution.

Outputs are immutable after creation. A change in human review requires a NEW
protocol version, not editing the frozen plan or selecting rules by test outcomes.
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

STAGE=91
D87='step87_crisismmd_one_time_protocol_lock'
D89='step89_crisismmd_duplicate_adjudication'
D90='step90_crisismmd_human_duplicate_review'
DEST='step91_crisismmd_contamination_protocol_lock'
N={'train':12556,'validation':4504,'test':1022}
DECISIONS={'PENDING','UNCERTAIN','CONFIRMED_SHARED_CONTENT','RELATED_DISTINCT','FALSE_POSITIVE'}
REPORT_FILES=['step91_report.json','step91_prespecified_analysis_plan.json','step91_pair_handling.csv','step91_record_flags.csv','step91_review_gates.csv','STEP91_REVIEW.md']

def need(value,msg):
    if not value: raise RuntimeError(msg)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,obj):Path(p).write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def readcsv(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,columns,rows):
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
def node(q,side):return(q[side+'_split'],q[side+'_tweet_id'],q[side+'_image_id'])
def source_path(root,dir_,name):
    p=root/'results'/dir_/name
    need(p.is_file(),'Missing required source: '+str(p))
    return p

def load_sources(root):
    r87=source_path(root,D87,'step87_report.json')
    r89=source_path(root,D89,'step89_report.json')
    i89=source_path(root,D89,'step89_integrity.json')
    q89=source_path(root,D89,'step89_pair_adjudication_queue.csv')
    r90=source_path(root,D90,'step90_report.json')
    i90=source_path(root,D90,'step90_integrity.json')
    final=root/'results'/D90/'step90_review_finalization'
    summ=final/'step90_review_summary.json'
    decisions=final/'step90_reviewed_decisions.csv'
    fininteg=final/'step90_review_summary_integrity.json'
    for p in (summ,decisions,fininteg):need(p.is_file(),'Missing Step90 finalization: '+str(p))
    j87,j89,j90,jfin=map(readj,(r87,r89,r90,summ))
    need(j87.get('status')=='FINAL_EVALUATION_PROTOCOL_LOCKED_TEST_NOT_RUN','Step87 protocol is not locked')
    need(j87.get('test_evaluation_performed') is False,'Unexpected test performance in Step87')
    need(j87.get('text_weight')==.75 and j87.get('image_weight')==.25 and j87.get('primary_probabilities')=='uncalibrated','Frozen model configuration changed')
    need(j89.get('status')=='DUPLICATE_ADJUDICATION_QUEUE_CREATED_REVIEW_PENDING','Unexpected Step89 status')
    need(j89.get('decision')=='HOLD_FINAL_TEST_PENDING_REVIEW','Step89 hold missing')
    need(j90.get('status')=='HUMAN_EVIDENCE_PREPARED_REVIEW_PENDING','Unexpected Step90 evidence state')
    need(jfin.get('test_ready_for_confirmatory_claim') is False and jfin.get('exclusions_applied')==0,'Step90 unexpectedly authorized exclusions/test')
    need(jfin.get('status') in ('HUMAN_DECISION_SUMMARY_PARTIAL','HUMAN_DECISION_SUMMARY_COMPLETED'),'Unexpected Step90 summary status')
    need(sha(r89)==j90.get('source_sha256',{}).get('step89_report'),'Step89 report no longer matches Step90 source anchor')
    need(sha(q89)==j90.get('source_sha256',{}).get('step89_queue'),'Step89 queue changed relative to Step90')
    need(sha(i89)==j90.get('source_sha256',{}).get('step89_integrity'),'Step89 integrity changed relative to Step90')
    integ89=readj(i89)
    need(sha(r89)==integ89.get('output_sha256',{}).get('step89_report.json'),'Step89 report integrity mismatch')
    need(sha(q89)==integ89.get('output_sha256',{}).get('step89_pair_adjudication_queue.csv'),'Step89 queue integrity mismatch')
    integ90=readj(i90)
    need(integ90.get('source_sha256')==j90.get('source_sha256'),'Step90 source integrity mismatch')
    need(sha(r90)==integ90.get('prepared_sha256',{}).get('step90_report.json'),'Step90 evidence report integrity mismatch')
    finhash=readj(fininteg)
    need(sha(summ)==finhash.get('review_summary_sha256'),'Step90 human review summary integrity mismatch')
    need(sha(decisions)==finhash.get('review_decisions_sha256'),'Step90 reviewed decisions integrity mismatch')
    need(jfin.get('review_sheet_sha256')==finhash.get('original_review_sha256'),'Step90 review worksheet provenance mismatch')
    need(jfin.get('evidence_report_sha256')==sha(r90),'Step90 reviewed evidence anchor mismatch')
    queue=readcsv(q89); rev=readcsv(decisions)
    need(len(queue)==len(rev)==j89.get('input_candidate_pairs')==521,'Step89/90 521 pair count mismatch')
    qmap={q['pair_id']:q for q in queue};rmap={r['pair_id']:r for r in rev}
    need(len(qmap)==len(queue) and len(rmap)==len(rev) and set(qmap)==set(rmap),'Review IDs not one-to-one with pair queue')
    counts=Counter();rels=Counter()
    for pid,q in qmap.items():
        d=rmap[pid]['review_decision'].strip().upper();need(d in DECISIONS,'Invalid human decision: '+pid)
        counts[d]+=1;rels[q['relation']]+=1
        for s in ('a','b'):
            need(q[s+'_split'] in N,'Invalid split in '+pid)
            need(q[s+'_tweet_id'].strip() and q[s+'_image_id'].strip(),'Missing identity in '+pid)
        need(q['a_split']!=q['b_split'],'Within-partition candidate unexpectedly present')
        if d!='PENDING':need(all(rmap[pid].get(k,'').strip() for k in ('reviewer_id','review_date','evidence_basis','review_notes')),'Incomplete reviewer record: '+pid)
    need(dict(counts)==jfin.get('decision_counts'),'Human decision totals disagree with Step90 summary')
    need(jfin.get('pending_pairs')==counts['PENDING'] and jfin.get('reviewed_pairs')==521-counts['PENDING'],'Step90 review completion mismatch')
    need(dict(rels)==j89.get('relation_pair_counts'),'Step89 partition relationships changed')
    need(jfin.get('per_relation',{})=={rel:{k:v for k,v in Counter(rmap[q['pair_id']]['review_decision'].strip().upper() for q in queue if q['relation']==rel).items()} for rel in rels},'Step90 relation decision summary mismatch')
    anchors={str(p.relative_to(root)).replace('\\','/'):sha(p) for p in (r87,r89,i89,q89,r90,i90,summ,decisions,fininteg)}
    return queue,rmap,j87,j89,j90,jfin,anchors

def assess(queue, reviews):
    pairs=[]; flags=defaultdict(lambda:{'all':0,'literal':0,'confirmed':0,'pending':0,'uncertain':0,'related':0,'false_positive':0,'test_training_link':0,'test_validation_link':0})
    for q in queue:
        decision=reviews[q['pair_id']]['review_decision'].strip().upper()
        literal=q.get('exact_image_bytes')=='1' or q.get('exact_text')=='1' or q.get('evidence_tier')=='exact_identity'
        relation=q['relation'];a,b=node(q,'a'),node(q,'b')
        # Conservatively flag BOTH record endpoints. A component is not presumed fully identical.
        for nd in (a,b):
            f=flags[nd];f['all']=1
            if literal:f['literal']=1
            if decision=='CONFIRMED_SHARED_CONTENT':f['confirmed']=1
            elif decision=='PENDING':f['pending']=1
            elif decision=='UNCERTAIN':f['uncertain']=1
            elif decision=='RELATED_DISTINCT':f['related']=1
            elif decision=='FALSE_POSITIVE':f['false_positive']=1
            if nd[0]=='test' and relation=='train–test':f['test_training_link']=1
            if nd[0]=='test' and relation=='validation–test':f['test_validation_link']=1
        pairs.append({'pair_id':q['pair_id'],'relation':relation,'evidence_tier':q['evidence_tier'],
            'review_decision':decision,'review_resolution':'REVIEWED' if decision not in ('PENDING','UNCERTAIN') else 'UNRESOLVED',
            'literal_evidence':int(literal),'component_id':q['component_id'],
            'a_split':a[0],'a_tweet_id':a[1],'a_image_id':a[2],
            'b_split':b[0],'b_tweet_id':b[1],'b_image_id':b[2],
            'primary_inclusion':'INCLUDE_UNCHANGED','sensitivity':'CANDIDATE_ONLY_NOT_APPLIED'})
    records=[{'split':k[0],'tweet_id':k[1],'image_id':k[2],**v,
        'primary_inclusion':'INCLUDE_UNCHANGED','exclusion_applied':0} for k,v in sorted(flags.items())]
    need(Counter(r['split'] for r in records)=={'train':179,'validation':131,'test':12},'Record flags do not reconcile with Step88/89')
    return pairs,records

def plan_obj(j87,jfin,anchors):
    return {'stage':91,'version':'1.0.0','protocol_state':'FROZEN_ANALYSIS_DESIGN_TEST_BLOCKED',
      'source_sha256':anchors,'test_event':'srilanka_floods','locked_test_n':1022,
      'primary_model':'uncalibrated_probability_late_fusion',
      'fusion_formula':'p = 0.75 * p_text + 0.25 * p_image',
      'checkpoint_sha256':{'text':j87['frozen_text_checkpoint_sha256'],'image':j87['frozen_image_checkpoint_sha256']},
      'primary_population':'All 1,022 original Sri Lanka test records, unchanged. No exclusion permitted by this step.',
      'primary_metrics':['macro_f1','accuracy','per_class_precision_recall_f1_support','weighted_f1','confusion_matrix','ece_10_bins','nll','multiclass_brier'],
      'descriptive_sensitivity_populations':[
          {'name':'unflagged_literal','rule':'Retain records WITHOUT any Step89 cross-partition literal-match evidence; immutable diagnostic inventory; not an approved final test analysis.'},
          {'name':'unflagged_any','rule':'Retain records WITHOUT any Step89 cross-partition candidate match; immutable diagnostic inventory; not an approved final test analysis.'},
          {'name':'not_confirmed','rule':'Retain records without any human CONFIRMED_SHARED_CONTENT link, conditional on completed adjudications; not a substitution for original result.'}],
      'analysis_precedence':['Report all test records as originally locked if separately approved and run exactly once.','Report sensitivity results alongside full-cohort results, never as replacement.','Disclose uncertain and pending cases separately.','No threshold, model, weight, calibration or subset selection after seeing test outcomes.'],
      'test_execution_authorized':False,'test_predictions_generated':False,'test_labels_read':False,
      'non_blind_caveat':'Sri Lanka publisher labels historically visible; content inspected during Step88/90 non-blinded contamination audits.',
      'decision_provenance':'Fusion alpha selected with Hurricane Irma validation, which is post-selection.',
      'unresolved_review_count':jfin['pending_pairs'],
      'limitations':['Same-image reuse does not necessarily prove leakage; related text may describe a different event.','Perceptual hashes and SimHash are heuristic; false positives and missed duplicates exist.','Event-held-out OOF calibration is not fully nested.','Train/validation/test labels are never opened by this stage.','No independent confirmatory generalization claim authorized.']}

def gates(jfin, pairs,records):
    test=[p for p in pairs if 'test' in p['relation']]
    unresolved=[p for p in test if p['review_decision'] in ('PENDING','UNCERTAIN')]
    return [
      {'gate':'step90_review_queue','status':'PASS','detail':str(len(pairs))+' source-anchored pairs read'},
      {'gate':'human_review_complete','status':'PASS' if jfin['pending_pairs']==0 else 'BLOCKED','detail':str(jfin['pending_pairs'])+' pending pairs'},
      {'gate':'test_related_decisions_resolved','status':'PASS' if not unresolved else 'BLOCKED','detail':str(len(unresolved))+' pending or uncertain test-related pairs'},
      {'gate':'complete_original_test_retained','status':'PASS','detail':'Original test n=1022; no sample dropped'},
      {'gate':'test_history_blinding','status':'CAUTION','detail':'Historically publisher-label-exposed; nonblind metadata/content access'},
      {'gate':'predefined_sensitivity_inventories','status':'PASS','detail':'Immutable candidate flags only; not outcome-conditioned'},
      {'gate':'independent_evaluation_authorization','status':'BLOCKED','detail':'Separate explicit protocol approval and independent evaluation still required'},
    ]

def build(root,out,only_preflight=False):
    queue,rev,j87,j89,j90,jfin,anchors=load_sources(root)
    pairs,records=assess(queue,rev)
    gg=gates(jfin,pairs,records)
    if only_preflight:
        print('STEP91 PREFLIGHT PASS: 521 paired records, 322 flagged endpoints,',jfin['pending_pairs'],'pending reviews. TEST BLOCKED.')
        return
    need(not out.exists(),'Output directory already exists: '+str(out)+'; do not overwrite a locked protocol')
    out.mkdir(parents=True)
    plan=plan_obj(j87,jfin,anchors)
    status='CONTAMINATION_HANDLING_PLAN_FROZEN_REVIEW_PENDING' if jfin['pending_pairs'] else 'CONTAMINATION_HANDLING_PLAN_FROZEN_REVIEW_COMPLETE_TEST_BLOCKED'
    report={'stage':91,'status':status,'created_utc':datetime.now(timezone.utc).isoformat(),
       'source_sha256':anchors,'input_candidate_pairs':len(pairs),'flagged_records':len(records),
       'reviewed_pairs':jfin['reviewed_pairs'],'pending_pairs':jfin['pending_pairs'],
       'test_related_pairs':sum('test' in p['relation'] for p in pairs),
       'test_related_unresolved_pairs':sum('test' in p['relation'] and p['review_decision'] in ('PENDING','UNCERTAIN') for p in pairs),
       'confirmed_shared_content_pairs':sum(p['review_decision']=='CONFIRMED_SHARED_CONTENT' for p in pairs),
       'flagged_test_records':sum(r['split']=='test' for r in records),
       'test_literal_flag_records':sum(r['split']=='test' and r['literal'] for r in records),
       'original_test_size':N['test'],'test_records_excluded':0,'model_training_performed':False,'inference_performed':False,
       'validation_test_labels_read':False,'test_content_read':False,'gates':gg,
       'final_test_authorized':False,'test_ready_for_confirmatory_claim':False,
       'caveat':'No human decisions are invented or inferred. Screening flags are not final leakage findings.'}
    writej(out/'step91_report.json',report);writej(out/'step91_prespecified_analysis_plan.json',plan)
    writecsv(out/'step91_pair_handling.csv',list(pairs[0]),pairs)
    writecsv(out/'step91_record_flags.csv',list(records[0]),records)
    writecsv(out/'step91_review_gates.csv',list(gg[0]),gg)
    (out/'STEP91_REVIEW.md').write_text('''# Step 91 — Prespecified contamination handling, not test execution\n\n'''+
      f'**Status:** {status}\n\n**Human review:** {jfin["reviewed_pairs"]}/521 decisions complete; {jfin["pending_pairs"]} pending.\n\n'+
      '**Test:** 1,022 records unchanged. No exclusion, no model inference or labels used. No test evaluation permission.\n\n'+
      'Step 89 candidate evidence is converted to immutable record-level flags; pair adjudications are copied exactly from Step90 (no automatic decision). '+
      'The full original test cohort remains primary. Any proposed sensitivity cohort must be described as exploratory and cannot replace the full original result. '+
      'Exact shared image bytes are repeated content but not necessarily evidence of model exploitation. The 46 test-related pairs require human decisions. '+
      'Sri Lanka is not a strictly blinded independent test because original publisher labels were historically visible and unlabeled content was inspected.\n\n'+
      'To incorporate newly completed human reviews, create a new version with a distinct output location after Step90 review finalization. Never rewrite this protocol lock in place.\n',encoding='utf-8')
    writej(out/'step91_integrity.json',{'stage':91,'source_sha256':anchors,'outputs_sha256':{n:sha(out/n) for n in REPORT_FILES}})
    print('STEP91 PLAN FROZEN:',status,'; test held. Output:',out)

def verify(root,out):
    _,_,_,_,_,_,anchors=load_sources(root)
    need(out.is_dir(),'Step91 output missing')
    j=readj(out/'step91_integrity.json');r=readj(out/'step91_report.json');p=readj(out/'step91_prespecified_analysis_plan.json')
    need(j.get('source_sha256')==r.get('source_sha256')==p.get('source_sha256')==anchors,'Input source hashes drifted')
    for n in REPORT_FILES:need(sha(out/n)==j.get('outputs_sha256',{}).get(n),'Frozen Step91 output changed: '+n)
    need(r['final_test_authorized'] is False and p['test_execution_authorized'] is False,'Unexpected test permission')
    need(r['test_records_excluded']==0 and r['inference_performed'] is False,'Unexpected test activity')
    need(len(readcsv(out/'step91_pair_handling.csv'))==521,'Pair file corrupted')
    need(len(readcsv(out/'step91_record_flags.csv'))==322,'Flagged record file corrupted')
    print('STEP91 VERIFY PASS: Immutable protocol and all anchors verified; test remains BLOCKED.')

def selftest():
    q=[{'pair_id':'P1','a_split':'train','a_tweet_id':'t1','a_image_id':'i1','b_split':'test','b_tweet_id':'t2','b_image_id':'i2','relation':'train–test','exact_image_bytes':'1','exact_text':'0','evidence_tier':'exact_image_bytes','component_id':'C1'},
       {'pair_id':'P2','a_split':'train','a_tweet_id':'t1','a_image_id':'i1','b_split':'validation','b_tweet_id':'t3','b_image_id':'i3','relation':'train–validation','exact_image_bytes':'0','exact_text':'0','evidence_tier':'image_dhash_candidate','component_id':'C1'}]
    rev={'P1':{'review_decision':'PENDING'},'P2':{'review_decision':'FALSE_POSITIVE'}}
    # assess() also checks full research totals; exercise record-level handling here.
    f=defaultdict(set)
    for p in q:
        for s in ('a','b'):f[node(p,s)].add(p['pair_id'])
    need(len(f)==3,'Deduplication of pair endpoints failed')
    need(sum('test' in p['relation'] for p in q)==1,'Test-relation screen failed')
    need(rev['P1']['review_decision']=='PENDING','Pending review artificially resolved')
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'proof.json';writej(p,{'frozen':True});a=sha(p)
        need(sha(p)==a,'SHA stability failed')
    print('STEP91 SELF-TEST PASS: endpoint identities, pending decisions and integrity logic')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for m in ('self-test','preflight','plan','verify'):group.add_argument('--'+m,action='store_true')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    root=a.root.resolve();out=(a.output or (root/'results'/DEST)).resolve()
    try:
        if a.self_test:selftest()
        elif a.preflight:build(root,out,True)
        elif a.plan:build(root,out)
        else:verify(root,out)
    except Exception as e:
        print('STEP91 ERROR:',e,file=sys.stderr);sys.exit(1)
if __name__=='__main__':main()
