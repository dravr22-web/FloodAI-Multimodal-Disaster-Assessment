#!/usr/bin/env python3
"""Step 78: READ-ONLY paired fusion reliability analysis on Hurricane Irma validation.

Runs --preflight, --audit, --verify or --self-test. Never opens Sri Lanka test,
never trains, reruns inference, tunes weights, or performs calibration fitting.
Requires Step77 frozen probability CSV files and Step73/74/75/77 source reports.

The Step77 alpha=.75 is frozen from SAME validation data; confidence intervals and
statistics here are descriptive/post-selection, not independent fusion evidence.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS = ['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
          'missing_or_found_people','not_humanitarian','other_relevant_information',
          'rescue_volunteering_or_donation_effort','vehicle_damage']
P_COLS = [f'p{i}' for i in range(8)]
N = 4504
EVENT = 'hurricane_irma'
TEST_EVENT = 'srilanka_floods'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True)+'\n',encoding='utf-8')
    tmp.replace(path)


def read_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path,rows,cols):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


def record_key(r):
    return (r['event'],str(r['tweet_id']),str(r['image_id']))


def safe_float(v):
    z=float(v)
    if not math.isfinite(z):raise RuntimeError('Nonfinite probability')
    return z


def collect_inputs(root):
    l=root/'results'/'step73_crisismmd_event_lock'
    t=root/'results'/'step74_crisismmd_text_baseline'
    i=root/'results'/'step75_crisismmd_image_baseline'
    f=root/'results'/'step77_crisismmd_frozen_fusion'
    paths={
       'lock_report':l/'step73_report.json','lock_integrity':l/'step73_integrity.json',
       'manifest':l/'humanitarian_validation.csv',
       'text_report':t/'step74_report.json','text_original':t/'best_validation_predictions.csv',
       'image_report':i/'step75_report.json','image_original':i/'best_validation_predictions.csv',
       'fusion_report':f/'step77_report.json','fusion_integrity':f/'step77_integrity.json',
       'text_prob':f/'text_validation_probabilities.csv','image_prob':f/'image_validation_probabilities.csv',
       'fusion_prob':f/'step77_selected_fusion_validation_predictions.csv',
       'fusion_grid':f/'step77_fusion_grid.csv','extraction':f/'step77_extraction_status.json'
    }
    for name,p in paths.items():
        if not p.is_file():raise RuntimeError(f'Missing {name}: {p}')
    lock=read_json(paths['lock_report'])
    sr=read_json(paths['fusion_report'])
    li=read_json(paths['lock_integrity'])
    fi=read_json(paths['fusion_integrity'])
    if lock.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED' or lock.get('validation_event')!=EVENT or lock.get('test_event')!=TEST_EVENT:
        raise RuntimeError('Step73 original prospective lock missing or modified')
    if lock.get('test_is_blind') is not False or sr.get('test_accessed') is not False or sr.get('test_event_reserved')!=TEST_EVENT:
        raise RuntimeError('Reserved test provenance mismatch')
    if sr.get('status')!='VALIDATION_LATE_FUSION_COMPLETE' or sr.get('n_validation')!=N or sr.get('validation_event')!=EVENT:
        raise RuntimeError('Step77 validation report/status mismatch')
    alpha=float(sr.get('selected_text_weight',-1))
    if alpha!=.75 or sr.get('selection_metric')!='validation_macro_f1':
        raise RuntimeError('Step77 selected alpha/metric not as reported; this script will not retune')
    if li.get('locked_files_sha256',{}).get('humanitarian_validation.csv')!=digest(paths['manifest']) or li.get('locked_files_sha256',{}).get('step73_report.json')!=digest(paths['lock_report']):
        raise RuntimeError('Step73 lock SHA mismatch')
    for name,expected in fi.get('files_sha256',{}).items():
        source=f/name
        if not source.is_file() or digest(source)!=expected:raise RuntimeError(f'Step77 integrity failure: {name}')
    if len(fi.get('files_sha256',{}))!=6:
        raise RuntimeError('Incomplete Step77 integrity manifest')
    prob_sha=sr.get('probability_files_sha256',{})
    if prob_sha.get('text')!=digest(paths['text_prob']) or prob_sha.get('image')!=digest(paths['image_prob']):
        raise RuntimeError('Step77 probability SHA mismatch')
    source_sha=sr.get('source_sha256',{})
    for rel,expected in source_sha.items():
        p=root/rel
        if not p.is_file() or digest(p)!=expected:
            raise RuntimeError('Step77 source SHA mismatch: '+rel)
    for task,name in [('text','text_report'),('image','image_report')]:
        base=read_json(paths[name])
        if base.get('status')!='TRAINING_COMPLETE' or base.get('reserved_test_accessed') is not False:
            raise RuntimeError(task+' baseline provenance invalid')
        if base.get('labels')!=LABELS or base.get('provenance',{}).get('validation_csv_sha256')!=digest(paths['manifest']):
            raise RuntimeError(task+' class/manifest provenance mismatch')
    manifest=read_csv(paths['manifest'])
    if len(manifest)!=N or len(set(map(record_key,manifest)))!=N:
        raise RuntimeError('Wrong validation count/duplicate identities')
    if any(r.get('event')!=EVENT or r.get('split')!='validation' or r.get('task')!='humanitarian' or r.get('label') not in LABELS or not r.get('group_id') for r in manifest):
        raise RuntimeError('Wrong validation event/task/label/group')
    return paths,manifest,sr


def load_aligned_probability(path,manifest):
    import numpy as np
    rows=read_csv(path)
    if len(rows)!=len(manifest):raise RuntimeError('Probability count mismatch: '+str(path))
    idx={}
    for r in rows:
        k=record_key(r)
        if k in idx:raise RuntimeError('Duplicate probability row')
        idx[k]=r
    probs=[]
    for r in manifest:
        k=record_key(r)
        x=idx.get(k)
        if x is None or x.get('true_label')!=r['label'] or x.get('group_id')!=r['group_id']:
            raise RuntimeError('Misaligned probability and manifest row: '+str(k))
        probs.append([safe_float(x[z]) for z in P_COLS])
    p=np.asarray(probs,dtype=np.float64)
    if p.shape!=(len(manifest),8) or (p<0).any() or (p>1.00001).any() or not np.allclose(p.sum(1),1,atol=2e-5):
        raise RuntimeError('Invalid probability vector: '+str(path))
    return p


def confusion_and_f1(y,pred):
    import numpy as np
    mat=np.bincount(8*y+pred,minlength=64).reshape(8,8)
    tp=np.diag(mat).astype(float)
    support=mat.sum(1)
    predicted=mat.sum(0)
    den=support+predicted
    f1=np.divide(2*tp,den,out=np.zeros(8,dtype=float),where=den>0)
    return mat,f1


def summary(y,p):
    import numpy as np
    pred=p.argmax(1)
    mat,f1=confusion_and_f1(y,pred)
    n=len(y);support=mat.sum(1)
    return {'n':n,'accuracy':float((y==pred).mean()),'macro_f1':float(f1.mean()),
            'weighted_f1':float((f1*support).sum()/n),
            'brier_multiclass':float(np.mean(np.sum((p-np.eye(8)[y])**2,axis=1))),
            'nll':float(-np.log(np.clip(p[np.arange(n),y],1e-15,1)).mean()),
            'confusion_matrix':mat.tolist(),
            'per_class_f1':{s:float(x) for s,x in zip(LABELS,f1)}}


def calibration(y,p,bins=10):
    import numpy as np
    pred=p.argmax(1);conf=p.max(1);correct=(pred==y).astype(float)
    ece=0.;sce=0.;rows=[]
    for j in range(bins):
        lo=j/bins;hi=(j+1)/bins
        sel=(conf>=lo)&(conf<=hi if j==bins-1 else conf<hi)
        n=int(sel.sum())
        a=float(correct[sel].mean()) if n else None
        c=float(conf[sel].mean()) if n else None
        if n:ece+=n/len(y)*abs(a-c);sce+=n/len(y)*(a-c)**2
        rows.append({'bin':j+1,'lower_inclusive':lo,'upper':hi,'count':n,'accuracy':a,'mean_confidence':c,'absolute_gap':abs(a-c) if n else None})
    return {'ece_10_bins':float(ece),'rmsce_10_bins':float(math.sqrt(sce)),
            'mean_top_confidence':float(conf.mean()),'mean_accuracy':float(correct.mean()),
            'bins':rows,
            'note':'Descriptive uncalibrated confidence diagnostics; no temperature fitting or calibration claim'}


def selective_risk(y,p,coverages=(1.,.9,.8,.7,.5,.3)):
    import numpy as np
    conf=p.max(1);pred=p.argmax(1)
    order=np.argsort(-conf,kind='stable')
    n=len(y);rows=[]
    for coverage in coverages:
        kept=max(1,int(math.floor(coverage*n)))
        ids=order[:kept]
        rows.append({'coverage':kept/n,'requested_coverage':coverage,'retained_n':kept,
                     'accuracy':float((pred[ids]==y[ids]).mean()),
                     'selective_error_rate':float((pred[ids]!=y[ids]).mean())})
    return rows


def audit(root,bootstrap,seed):
    import numpy as np
    from scipy.stats import binomtest
    paths,rows,report=collect_inputs(root)
    out=root/'results'/'step78_crisismmd_fusion_reliability'
    if (out/'step78_report.json').exists() or (out/'step78_integrity.json').exists():
        raise RuntimeError('Step78 results already exist; refusing to overwrite')
    out.mkdir(parents=True,exist_ok=True)
    y=np.asarray([LABELS.index(r['label']) for r in rows],dtype=np.int64)
    t=load_aligned_probability(paths['text_prob'],rows)
    i=load_aligned_probability(paths['image_prob'],rows)
    fused=load_aligned_probability(paths['fusion_prob'],rows)
    alpha=float(report['selected_text_weight'])
    if not np.allclose(alpha*t+(1-alpha)*i,fused,rtol=1e-5,atol=2e-5):
        raise RuntimeError('Frozen Step77 fusion probabilities are not reproducible from inputs')
    expected=report['selected_validation_metrics']
    models={'text':t,'image':i,'fusion':fused}
    scores={k:summary(y,p) for k,p in models.items()}
    for k,ref in [('text','text_validation_metrics_from_frozen_logits'),('image','image_validation_metrics_from_frozen_logits'),('fusion','selected_validation_metrics')]:
        for metric in ('accuracy','macro_f1','weighted_f1','nll','brier_multiclass'):
            if abs(scores[k][metric]-float(report[ref][metric]))>2e-7:
                raise RuntimeError(f'Step77 metric replay mismatch {k} {metric}')
    preds={name:p.argmax(1) for name,p in models.items()}
    ok={name:(prediction==y) for name,prediction in preds.items()}
    pair={}
    for a,b in [('fusion','text'),('fusion','image'),('text','image')]:
        gain=int(np.sum(ok[a]&~ok[b]));loss=int(np.sum(~ok[a]&ok[b]))
        pair[a+'_vs_'+b]={'a_only_correct':gain,'b_only_correct':loss,
              'both_correct':int(np.sum(ok[a]&ok[b])), 'both_wrong':int(np.sum(~ok[a]&~ok[b])),
              'mcnemar_exact_two_sided_p':float(binomtest(min(gain,loss),gain+loss,p=.5,alternative='two-sided').pvalue) if gain+loss else 1.,
              'accuracy_difference_pp':float(100*(scores[a]['accuracy']-scores[b]['accuracy'])),
              'macro_f1_difference_pp':float(100*(scores[a]['macro_f1']-scores[b]['macro_f1']))}
    groups=defaultdict(list)
    for idx,row in enumerate(rows):groups[row['group_id']].append(idx)
    group_members=list(groups.values())
    # Source-identity cluster bootstrap for paired fusion-vs-text difference (post-selection,
    # within same event and with fixed selected alpha): descriptive only.
    rng=np.random.default_rng(seed)
    deltas=[]
    for _ in range(bootstrap):
        chosen=rng.integers(0,len(group_members),size=len(group_members))
        indices=np.fromiter((v for g in chosen for v in group_members[g]),dtype=np.int64)
        yf=y[indices]
        _,ff=confusion_and_f1(yf,preds['fusion'][indices]);_,tf=confusion_and_f1(yf,preds['text'][indices])
        deltas.append(float(100*(ff.mean()-tf.mean())))
    low,high=np.percentile(deltas,[2.5,97.5])
    ci={'fusion_minus_text_macro_f1_delta_pp':pair['fusion_vs_text']['macro_f1_difference_pp'],
        'identity_group_count':len(group_members),'bootstrap_resamples':bootstrap,'seed':seed,
        'percentile_95ci_pp':[float(low),float(high)],
        'warning':'Post-selection conditional interval on the SAME validation event; not independent significance or across-event generalization'}
    classes=[]
    for ix,label in enumerate(LABELS):
        sel=y==ix
        classes.append({'label':label,'support':int(sel.sum()),
             'text_f1':scores['text']['per_class_f1'][label],
             'image_f1':scores['image']['per_class_f1'][label],
             'fusion_f1':scores['fusion']['per_class_f1'][label],
             'fusion_vs_text_f1_pp':100*(scores['fusion']['per_class_f1'][label]-scores['text']['per_class_f1'][label]),
             'fusion_rescued_text_errors':int(np.sum(sel&ok['fusion']&~ok['text'])),
             'fusion_harmed_text_correct':int(np.sum(sel&~ok['fusion']&ok['text']))})
    calib={k:calibration(y,p) for k,p in models.items()}
    risks={k:selective_risk(y,p) for k,p in models.items()}
    diffs=[]
    for row,yp,pt,pi,pf in zip(rows,y,preds['text'],preds['image'],preds['fusion']):
        if pf!=pt:
            diffs.append({'event':row['event'],'tweet_id':row['tweet_id'],'image_id':row['image_id'],
                          'group_id':row['group_id'],'true_label':LABELS[yp],
                          'text_pred':LABELS[pt],'image_pred':LABELS[pi],'fusion_pred':LABELS[pf],
                          'effect':'fusion_rescued' if pf==yp else ('fusion_harmed' if pt==yp else 'both_wrong')})
    # Replay diagnostics compare ORIGINAL saved label output vs fresh frozen probabilities.
    replay=[]
    for name,path in [('text',paths['text_original']),('image',paths['image_original'])]:
        originals={record_key(x):x for x in read_csv(path)}
        if len(originals)!=N:raise RuntimeError('Original baseline prediction count mismatch')
        for r,pred in zip(rows,preds[name]):
            v=originals.get(record_key(r))
            if v is None or v['true_label']!=r['label']:raise RuntimeError('Original baseline identity mismatch')
            if v['predicted_label']!=LABELS[pred]:
                replay.append({'model':name,'event':r['event'],'tweet_id':r['tweet_id'],
                     'image_id':r['image_id'],'original_pred':v['predicted_label'],
                     'frozen_replay_pred':LABELS[pred]})
    found=Counter(x['model'] for x in replay)
    for name,old in [('text','argmax_disagreements_with_step74'),('image','argmax_disagreements_with_step75')]:
        if found[name]!=report['checkpoint_replay'][name][old]:
            raise RuntimeError('Replay disagreement count changed for '+name)
    save_csv(out/'step78_per_class_help_harm.csv',classes,list(classes[0]))
    save_csv(out/'step78_changed_predictions.csv',diffs,['event','tweet_id','image_id','group_id','true_label','text_pred','image_pred','fusion_pred','effect'])
    save_csv(out/'step78_checkpoint_replay_disagreements.csv',replay,['model','event','tweet_id','image_id','original_pred','frozen_replay_pred'])
    calrows=[]
    for name,result in calib.items():
        for r in result['bins']:calrows.append({'model':name,**r})
    save_csv(out/'step78_calibration_bins.csv',calrows,list(calrows[0]))
    riskrows=[]
    for name,result in risks.items():
        for r in result:riskrows.append({'model':name,**r})
    save_csv(out/'step78_risk_coverage.csv',riskrows,list(riskrows[0]))
    report_out={'stage':78,'status':'READ_ONLY_VALIDATION_RELIABILITY_AUDIT_COMPLETE',
      'created_utc':datetime.now(timezone.utc).isoformat(),'validation_event':EVENT,'validation_n':N,
      'reserved_test_event':TEST_EVENT,'test_accessed':False,'training_performed':False,
      'inference_performed':False,'fusion_tuning_performed':False,'calibration_fitted':False,
      'frozen_text_weight':alpha,'validation_selection_already_occurred_in_step77':True,
      'model_metrics':scores,'paired_outcomes':pair,'group_bootstrap':ci,
      'confidence_diagnostics':{k:{z:v for z,v in d.items() if z!='bins'} for k,d in calib.items()},
      'selective_risk':risks,'per_class_help_harm':classes,'original_vs_checkpoint_replay_disagreements':dict(found),
      'fusion_vs_text_changed_count':len(diffs),
      'source_sha256':{k:digest(v) for k,v in paths.items()},
      'limitations':[
       'All analysis uses Hurricane Irma validation, already used for selection of alpha=0.75; retrospective statistical tests and bootstraps are post-selection and not confirmatory.',
       'The 10-bin ECE is a diagnostic of uncalibrated outputs; no calibration model has been fitted.',
       'Identity-group bootstrap is conditional on a single disaster event and cannot measure between-event generalization.',
       'Confidence-based selective risk is descriptive; no operational abstention rule selected or tested.',
       'Rare classes have very low support. No cross-lingual evaluation performed.',
       'No independent Sri Lanka test used, no new training, no inference, no new weight or threshold selection.',
       'Exact identity-group disjointness does not establish absence of semantic or perceptual near-duplicates.']}
    save_json(out/'step78_report.json',report_out)
    tracked=['step78_report.json','step78_per_class_help_harm.csv','step78_changed_predictions.csv',
             'step78_checkpoint_replay_disagreements.csv','step78_calibration_bins.csv','step78_risk_coverage.csv']
    save_json(out/'step78_integrity.json',{'stage':78,'files_sha256':{n:digest(out/n) for n in tracked}})
    print('PASS: Step78 complete, report:',out/'step78_report.json')
    print('Validation fusion macro-F1:',scores['fusion']['macro_f1'])
    print('Frozen fusion vs text improvement (pp):',pair['fusion_vs_text']['macro_f1_difference_pp'])
    print('Post-selection interval is exploratory, not independent verification.')


def verify(root):
    paths,rows,sr=collect_inputs(root)
    out=root/'results'/'step78_crisismmd_fusion_reliability'
    r=read_json(out/'step78_report.json');integrity=read_json(out/'step78_integrity.json')
    if r.get('status')!='READ_ONLY_VALIDATION_RELIABILITY_AUDIT_COMPLETE' or r.get('test_accessed') is not False or r.get('training_performed') is not False or r.get('fusion_tuning_performed') is not False:
        raise RuntimeError('Step78 read-only provenance invalid')
    if r.get('source_sha256')!={k:digest(v) for k,v in paths.items()}:
        raise RuntimeError('Step78 input hashes modified')
    if len(integrity.get('files_sha256',{}))!=6:
        raise RuntimeError('Incomplete Step78 integrity manifest')
    for name,h in integrity['files_sha256'].items():
        if digest(out/name)!=h:raise RuntimeError('Step78 output SHA mismatch: '+name)
    if abs(r['model_metrics']['fusion']['macro_f1']-sr['selected_validation_metrics']['macro_f1'])>2e-7:
        raise RuntimeError('Step78 fusion score no longer matches Step77')
    print('PASS: frozen inputs and Step78 output integrity verified; Sri Lanka test not read')


def self_test():
    import numpy as np
    y=np.array([0,1,0,1,2,2],dtype=np.int64)
    probs=np.eye(8)[[0,1,0,0,2,2]]*.8+.2/8
    s=summary(y,probs)
    assert s['n']==6 and 0<s['macro_f1']<1
    assert abs(s['accuracy']-5/6)<1e-12
    cal=calibration(y,probs)
    assert sum(x['count'] for x in cal['bins'])==6
    assert selective_risk(y,probs)[0]['retained_n']==6
    print('PASS: metric, confidence, risk-coverage self-test')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    for x in ['preflight','audit','verify','self-test']:mode.add_argument('--'+x,action='store_true')
    p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    try:
        if a.self_test:self_test();return
        if a.preflight:
            paths,rows,sr=collect_inputs(a.root)
            for k in ['text_prob','image_prob','fusion_prob']:
                load_aligned_probability(paths[k],rows)
            print('PASS: Step77 locked source integrity and all 4504 validation probability records; no reserved test access')
        elif a.audit:
            if not 100<=a.bootstrap<=10000:raise RuntimeError('--bootstrap must be 100..10000')
            audit(a.root,a.bootstrap,a.seed)
        else:verify(a.root)
    except Exception as e:
        print('STEP78 ERROR:',str(e),file=sys.stderr)
        sys.exit(1)

if __name__=='__main__':main()
