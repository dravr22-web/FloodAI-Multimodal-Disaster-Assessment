#!/usr/bin/env python3
"""Step 92 — validate human review decisions and audit test readiness.

No images, manifests, text, labels, predictions, checkpoints or model inference.
Never sets test authorization to true, never edits earlier stages or excludes records.
Modes: --self-test, --preflight, --audit, --verify.
"""
import argparse, csv, hashlib, json, re
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

ROOT_RESULTS = 'results'
D89='step89_crisismmd_duplicate_adjudication'
D90='step90_crisismmd_human_duplicate_review'
D91='step91_crisismmd_contamination_protocol_lock'
DEST='step92_crisismmd_review_readiness'
DECISIONS={'PENDING','UNCERTAIN','CONFIRMED_SHARED_CONTENT','RELATED_DISTINCT','FALSE_POSITIVE'}
CLOSED={'CONFIRMED_SHARED_CONTENT','RELATED_DISTINCT','FALSE_POSITIVE'}
RELATIONS={'train–test':25,'train–validation':475,'validation–test':21}
REPORT_FILES=['step92_report.json','step92_decision_validation.csv','step92_test_related_review_queue.csv','step92_relation_decisions.csv','step92_readiness_gates.csv','STEP92_REVIEW.md']


def require(ok,message):
    if not ok: raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as fh:
        for blob in iter(lambda:fh.read(1024*1024),b''):h.update(blob)
    return h.hexdigest()

def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,data):Path(p).write_text(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def csvrows(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,fields,rows):
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def known_file(root,relative):
    p=root/relative
    require(p.is_file(),'Required source file missing: '+str(p))
    return p

def validate_decisions(queue,review):
    require(len(queue)==len(review)==521,'Expected exactly 521 queue and decision rows')
    ids=[q['pair_id'] for q in queue]
    rids=[r['pair_id'] for r in review]
    require(len(set(ids))==521 and len(set(rids))==521 and set(ids)==set(rids),'Queue/review pair_id mismatch or duplicated IDs')
    rm={r['pair_id']:r for r in review}
    relations=Counter(q['relation'] for q in queue)
    require(dict(relations)==RELATIONS,'Unexpected relation counts: '+str(dict(relations)))
    validated=[];issue_counts=Counter();decision_counts=Counter();by_relation=defaultdict(Counter)
    for q in queue:
        pid=q['pair_id'];r=rm[pid];d=(r.get('review_decision') or '').strip().upper()
        errors=[]
        if d not in DECISIONS:errors.append('INVALID_DECISION')
        if d in DECISIONS:
            decision_counts[d]+=1;by_relation[q['relation']][d]+=1
        if d in CLOSED or d=='UNCERTAIN':
            for field in ('reviewer_id','review_date','evidence_basis','review_notes'):
                if not str(r.get(field,'')).strip():errors.append('MISSING_'+field.upper())
            dt=(r.get('review_date') or '').strip()
            if dt:
                try:
                    parsed=date.fromisoformat(dt)
                    if parsed.isoformat()!=dt:errors.append('NONCANONICAL_DATE')
                    if parsed>date.today():errors.append('FUTURE_REVIEW_DATE')
                except ValueError:errors.append('INVALID_DATE')
        elif d=='PENDING':
            if any(str(r.get(k,'')).strip() for k in ('reviewer_id','review_date','evidence_basis','review_notes')):
                errors.append('PENDING_HAS_REVIEW_FIELDS')
        for er in errors:issue_counts[er]+=1
        test_related='test' in q['relation']
        validated.append({'pair_id':pid,'relation':q['relation'],'evidence_tier':q.get('evidence_tier',''),
            'review_priority':q.get('review_priority',''), 'review_decision':d,
            'test_related':int(test_related),'resolved':int(d in CLOSED and not errors),
            'status':'INVALID' if errors else ('UNRESOLVED' if d in ('PENDING','UNCERTAIN') else 'RESOLVED'),
            'validation_issues':';'.join(errors), 'reviewer_id':(r.get('reviewer_id') or '').strip(),
            'review_date':(r.get('review_date') or '').strip()})
    return validated,decision_counts,dict(by_relation),dict(issue_counts)

def validate_sources(root):
    base=root/ROOT_RESULTS
    paths={
      'step89_queue':known_file(root,Path(ROOT_RESULTS)/D89/'step89_pair_adjudication_queue.csv'),
      'step90_report':known_file(root,Path(ROOT_RESULTS)/D90/'step90_report.json'),
      'step90_review_summary':known_file(root,Path(ROOT_RESULTS)/D90/'step90_review_finalization'/'step90_review_summary.json'),
      'step90_reviewed_decisions':known_file(root,Path(ROOT_RESULTS)/D90/'step90_review_finalization'/'step90_reviewed_decisions.csv'),
      'step90_review_integrity':known_file(root,Path(ROOT_RESULTS)/D90/'step90_review_finalization'/'step90_review_summary_integrity.json'),
      'step91_report':known_file(root,Path(ROOT_RESULTS)/D91/'step91_report.json'),
      'step91_pair_handling':known_file(root,Path(ROOT_RESULTS)/D91/'step91_pair_handling.csv'),
      'step91_integrity':known_file(root,Path(ROOT_RESULTS)/D91/'step91_integrity.json'),
      'step91_plan':known_file(root,Path(ROOT_RESULTS)/D91/'step91_prespecified_analysis_plan.json'),
    }
    j90=readj(paths['step90_report']);jfin=readj(paths['step90_review_summary']);integrity=readj(paths['step90_review_integrity'])
    j91=readj(paths['step91_report']);i91=readj(paths['step91_integrity']);p91=readj(paths['step91_plan'])
    require(j90.get('status')=='HUMAN_EVIDENCE_PREPARED_REVIEW_PENDING','Unexpected Step90 evidence state')
    require(j91.get('status') in ('CONTAMINATION_HANDLING_PLAN_FROZEN_REVIEW_PENDING','CONTAMINATION_HANDLING_PLAN_FROZEN_REVIEW_COMPLETE_TEST_BLOCKED'),'Step91 protocol not frozen')
    require(j91.get('final_test_authorized') is False and j91.get('inference_performed') is False,'Step91 unexpectedly authorized or performed test')
    require(j91.get('original_test_size')==1022 and j91.get('test_records_excluded')==0,'Step91 original test cohort changed')
    require(p91.get('test_execution_authorized') is False and p91.get('fusion_formula')=='p = 0.75 * p_text + 0.25 * p_image','Frozen model rule changed')
    require(sha(paths['step90_review_summary'])==integrity.get('review_summary_sha256'),'Human summary integrity mismatch')
    require(sha(paths['step90_reviewed_decisions'])==integrity.get('review_decisions_sha256'),'Review decisions integrity mismatch')
    require(sha(paths['step90_report'])==jfin.get('evidence_report_sha256'),'Review evidence report hash mismatch')
    require(sha(paths['step89_queue'])==j90.get('source_sha256',{}).get('step89_queue'),'Queue changed relative to reviewed evidence')
    require(sha(paths['step91_pair_handling'])==i91.get('outputs_sha256',{}).get('step91_pair_handling.csv'),'Frozen pair-handling output tampered')
    require(sha(paths['step91_report'])==i91.get('outputs_sha256',{}).get('step91_report.json'),'Frozen Step91 report tampered')
    require(sha(paths['step91_plan'])==i91.get('outputs_sha256',{}).get('step91_prespecified_analysis_plan.json'),'Frozen Step91 plan tampered')
    queue=csvrows(paths['step89_queue']);reviews=csvrows(paths['step90_reviewed_decisions']);pairs91=csvrows(paths['step91_pair_handling.csv']) if 'step91_pair_handling.csv' in paths else csvrows(paths['step91_pair_handling'])
    require({x['pair_id'] for x in queue}=={x['pair_id'] for x in pairs91},'Step91 pair IDs do not match Step89 queue')
    validated,counts,byrel,issues=validate_decisions(queue,reviews)
    require(dict(counts)==jfin.get('decision_counts'),'Step90 decision summary inconsistent with actual reviewed CSV')
    require(jfin.get('pending_pairs')==counts['PENDING'] and jfin.get('reviewed_pairs')==521-counts['PENDING'],'Step90 pending/reviewed totals inconsistent')
    require(jfin.get('exclusions_applied')==0,'Unexpected exclusions in prior stage')
    hashes={str(p.relative_to(root)).replace('\\','/'):sha(p) for p in paths.values()}
    return validated,counts,byrel,issues,j91,jfin,hashes

def summarize(validated,counts,byrel,issues,j91,jfin,hashes):
    test=[r for r in validated if r['test_related']]
    unresolved=[r for r in test if r['status']!='RESOLVED']
    confirmed=[r for r in test if r['review_decision']=='CONFIRMED_SHARED_CONTENT' and r['status']=='RESOLVED']
    nonblind={'status':'CAUTION','detail':'Publisher labels historically visible and test image/text content inspected in Step88/90'}
    gates=[
      {'gate':'locked_protocol_integrity','status':'PASS','detail':'Step91 protocol and source queue SHA-256 verified'},
      {'gate':'review_sheet_consistency','status':'PASS' if not issues else 'BLOCKED','detail':str(sum(issues.values()))+' review-field validation issues'},
      {'gate':'all_521_decisions_resolved','status':'PASS' if all(r['status']=='RESOLVED' for r in validated) else 'BLOCKED','detail':str(sum(r['status']!='RESOLVED' for r in validated))+' unresolved or invalid pairs'},
      {'gate':'all_46_test_related_decisions_resolved','status':'PASS' if not unresolved else 'BLOCKED','detail':str(len(unresolved))+' unresolved or invalid test-related pairs'},
      {'gate':'preserve_full_original_test','status':'PASS','detail':'All 1022 original Sri Lanka test records retained'},
      {'gate':'nonblind_test_history',**nonblind},
      {'gate':'independent_test_authorization','status':'BLOCKED','detail':'A separate written authorization and executable final evaluation are not part of Step92'},
    ]
    report={'stage':92,'status':'REVIEW_DECISIONS_VALIDATED_TEST_HELD' if not issues else 'REVIEW_DECISION_VALIDATION_ERRORS_TEST_HELD',
      'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':hashes,'candidate_pairs':len(validated),
      'decision_counts':dict(counts),'review_validation_issues':issues,'reviewed_pair_count':sum(r['status']=='RESOLVED' for r in validated),
      'pending_pair_count':counts['PENDING'],'uncertain_pair_count':counts['UNCERTAIN'],
      'test_related_pairs':len(test),'test_related_unresolved_or_invalid_pairs':len(unresolved),
      'test_related_confirmed_shared_content_pairs':len(confirmed),
      'original_test_records_retained':1022,'test_records_excluded':0,
      'source_decision_snapshot_changed_since_step91':hashes.get('results/'+D90+'/step90_review_finalization/step90_reviewed_decisions.csv') != j91['source_sha256'].get('results/'+D90+'/step90_review_finalization/step90_reviewed_decisions.csv'),
      'model_inference_performed':False,'training_performed':False,'test_labels_accessed':False,'test_content_accessed':False,
      'test_ready_for_confirmatory_claim':False,'final_test_authorized':False,
      'readiness_gates':gates,
      'limitations':['Human review is required for resolving candidate duplicate pairs; program cannot infer decisions.',
       'Confirmed shared content does not by itself demonstrate exploitable leakage.',
       'A Step91 frozen protocol must not be silently edited to accommodate later review outcomes.',
       'Sri Lanka is historically nonblind. No label-independent audit can establish blind independent generalization.',
       'Cross-event candidate flags can miss other forms of contamination.']}
    return report,gates,test

def build(root,out,preflight=False):
    validated,counts,byrel,issues,j91,jfin,hashes=validate_sources(root)
    report,gates,test=summarize(validated,counts,byrel,issues,j91,jfin,hashes)
    if preflight:
        print('STEP92 PREFLIGHT PASS: 521 pairs; 46 test-related;',len(issues),'issue categories;',len([x for x in test if x['status']!='RESOLVED']),'unresolved test-related; TEST HELD.')
        return
    require(not out.exists(),'Output exists; preserve immutable audit and choose a new --output for a new review snapshot: '+str(out))
    out.mkdir(parents=True)
    writej(out/'step92_report.json',report)
    writecsv(out/'step92_decision_validation.csv',list(validated[0]),validated)
    writecsv(out/'step92_test_related_review_queue.csv',list(validated[0]),test)
    relrows=[{'relation':rel,'total':n,**{d:byrel.get(rel,{}).get(d,0) for d in sorted(DECISIONS)}} for rel,n in RELATIONS.items()]
    writecsv(out/'step92_relation_decisions.csv',list(relrows[0]),relrows)
    writecsv(out/'step92_readiness_gates.csv',list(gates[0]),gates)
    (out/'STEP92_REVIEW.md').write_text(
      '# Step 92 — Human decision validation / readiness assessment\n\n'
      f'**State:** {report["status"]}; final test remains blocked.\n\n'
      f'**Human adjudication:** {report["reviewed_pair_count"]}/521 resolved with valid evidence; '
      f'{report["test_related_unresolved_or_invalid_pairs"]}/46 test-related pairs unresolved.\n\n'
      '**Locked rule:** uncalibrated p = 0.75 × p_text + 0.25 × p_image.\n\n'
      '**Next action:** Review the pending pairs in the Step90 HTML gallery and edit the Step90 review worksheet; '
      're-run Step90 --finalize to produce a new, verified review snapshot. '
      'Run Step92 with a NEW --output folder after any decisions change. '
      'Keep Step91 unchanged and explicitly version/amend the frozen contamination protocol if evidence changes.\n\n'
      'No model training, inference, label access, test access, or sample exclusion performed. '
      'Sri Lanka should not be described as a strictly blinded confirmatory test.\n',encoding='utf-8')
    writej(out/'step92_integrity.json',{'stage':92,'source_sha256':hashes,'outputs_sha256':{f:sha(out/f) for f in REPORT_FILES}})
    print('STEP92 AUDIT COMPLETE:',report['status'],'—',report['test_related_unresolved_or_invalid_pairs'],'test-related decisions unresolved; TEST HELD. Output:',out)

def verify(root,out):
    _,_,_,_,_,_,hashes=validate_sources(root)
    require(out.is_dir(),'Output directory missing: '+str(out))
    integrity=readj(out/'step92_integrity.json');report=readj(out/'step92_report.json')
    require(integrity['source_sha256']==report['source_sha256']==hashes,'Input source hashes changed after audit')
    for filename in REPORT_FILES:
        require(sha(out/filename)==integrity['outputs_sha256'].get(filename),'Step92 output integrity mismatch: '+filename)
    require(report['final_test_authorized'] is False and report['test_records_excluded']==0,'Unsafe change to final-test authorization or exclusions')
    require(len(csvrows(out/'step92_decision_validation.csv'))==521 and len(csvrows(out/'step92_test_related_review_queue.csv'))==46,'Decision output counts mismatch')
    print('STEP92 VERIFY PASS: reports and sources intact; final test BLOCKED.')

def selftest():
    q=[];r=[]
    for idx in range(521):
        rel='train–test' if idx<25 else 'train–validation' if idx<500 else 'validation–test'
        pid=f'P{idx+1:05d}'
        q.append({'pair_id':pid,'relation':rel,'evidence_tier':'exact_image_bytes','review_priority':'P1'})
        r.append({'pair_id':pid,'review_decision':'PENDING','reviewer_id':'','review_date':'','evidence_basis':'','review_notes':''})
    v,c,b,i=validate_decisions(q,r)
    assert not i and c['PENDING']==521 and sum(x['test_related'] for x in v)==46
    r[0].update({'review_decision':'CONFIRMED_SHARED_CONTENT','reviewer_id':'R1','review_date':'2026-11-22','evidence_basis':'identical pixel content','review_notes':'content visually reviewed'})
    v,c,b,i=validate_decisions(q,r)
    assert not i and c['CONFIRMED_SHARED_CONTENT']==1 and v[0]['status']=='RESOLVED'
    r[0]['review_date']='bad-date'
    v,c,b,i=validate_decisions(q,r)
    assert i.get('INVALID_DATE')==1 and v[0]['status']=='INVALID'
    print('STEP92 SELF-TEST PASS: 521 queue mapping; test-related counts; review validation; invalid-date rejection.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    for mode in ('self-test','preflight','audit','verify'):modes.add_argument('--'+mode,action='store_true')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent,help='Flood_AI project root')
    p.add_argument('--output',type=Path,help='Versioned audit directory (must not exist for --audit)')
    a=p.parse_args()
    root=a.root.resolve();out=(a.output or root/'results'/DEST).resolve()
    if a.self_test:selftest()
    elif a.preflight:build(root,out,True)
    elif a.audit:build(root,out)
    else:verify(root,out)
if __name__=='__main__':main()
