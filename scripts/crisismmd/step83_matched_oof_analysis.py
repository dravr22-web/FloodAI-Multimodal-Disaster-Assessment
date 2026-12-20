#!/usr/bin/env python3
"""Step 83: read-only, matched, event-held-out CrisisMMD text/image OOF audit.

Only opens Step 73 TRAIN manifest, Step 81/82 consolidated reports,
integrity manifests and OOF probability CSVs. NEVER reads validation/test.
No model inference, refitting, alpha optimization, or calibration fitting.

python step83_matched_oof_analysis.py --self-test
python step83_matched_oof_analysis.py --preflight
python step83_matched_oof_analysis.py --analyze
python step83_matched_oof_analysis.py --verify
"""
import argparse, csv, hashlib, json, math, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EVENTS=('california_wildfires','hurricane_harvey','hurricane_maria','iraq_iran_earthquake','mexico_earthquake')
LABELS=('affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people','missing_or_found_people',
        'not_humanitarian','other_relevant_information','rescue_volunteering_or_donation_effort','vehicle_damage')
ALPHA=.75  # Frozen Step77 validation-selected text weight: diagnostic, NOT reselected here.
TRAIN_SHA='833460b1b7d2368f93987f8cc46b275036105a5c78a0b41e7b8488401819e5c2'
PFX=('p_'+s for s in LABELS)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def read_csv(p):
    with Path(p).open('r',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(p)
def write_csv(p,records,cols):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(records)
    tmp.replace(p)

def require(condition,message):
    if not condition:raise RuntimeError(message)

def source_check(root):
    lock=root/'results'/'step73_crisismmd_event_lock'/'humanitarian_train.csv'
    require(lock.is_file(),'Locked Step73 training manifest missing: '+str(lock))
    require(sha(lock)==TRAIN_SHA,'Step73 training source hash changed')
    m=read_csv(lock)
    require(len(m)==12556,'Step73 training manifest has unexpected row count')
    cols={'split','task','event','tweet_id','image_id','group_id','label'}
    require(bool(m) and cols.issubset(m[0]),'Step73 manifest missing required columns')
    ids={}; groups={}; counts=Counter()
    for r in m:
        require(r['split']=='train' and r['task']=='humanitarian','Non-development record in Step73 training manifest')
        require(r['event'] in EVENTS and r['label'] in LABELS,'Unexpected event or label in locked training manifest')
        key=(r['tweet_id'],r['image_id']);require(key not in ids,'Duplicate Step73 identity')
        ids[key]=r
        group=r['group_id'];require(group not in groups or groups[group]==r['event'],'Group shared across event folds')
        groups[group]=r['event'];counts[r['event']]+=1
    require(set(counts)==set(EVENTS),'Missing event in locked training manifest')
    return ids,{'train_manifest_sha256':sha(lock),'training_event_counts':dict(counts)}

def upstream(root,stage,status,filename):
    base=root/'results'/('step81_crisismmd_xlmr_oof' if stage==81 else 'step82_crisismmd_swin_oof')
    report=base/f'step{stage}_report.json';integrity=base/f'step{stage}_integrity.json';prob=base/filename
    for p in (report,integrity,prob):require(p.is_file(),'Missing upstream Step%d file: %s'%(stage,p))
    rr=read_json(report);ii=read_json(integrity)
    for k,v in [('stage',stage),('status',status),('fold_count',5),('oof_record_count',12556),
                ('validation_records_read',False),('test_records_read',False),('no_training_on_own_held_out_event',True),
                ('calibration_fitted',False),('fusion_fitted',False)]:
        require(rr.get(k)==v,f'Step{stage} report invalid field {k}: {rr.get(k)}')
    require(ii.get('stage')==stage,'Upstream integrity manifest stage mismatch')
    hashes=ii.get('files_sha256',{})
    require(isinstance(hashes,dict) and f'step{stage}_report.json' in hashes and filename in hashes and f'step{stage}_fold_summary.csv' in hashes,'Upstream integrity list incomplete')
    for ev in EVENTS:require('folds/'+ev+f'/step{stage}_integrity.json' in hashes,'Missing upstream fold integrity: '+ev)
    for name,digest in hashes.items():
        p=base/name
        require(p.is_file() and sha(p)==digest,f'Step{stage} source SHA-256 mismatch: {name}')
    records=read_csv(prob)
    require(len(records)==12556,f'Step{stage} probabilities have wrong row count')
    cols={'event','tweet_id','image_id','group_id','true_label','predicted_label','fold_held_event'}|set('p_'+s for s in LABELS)
    require(bool(records) and cols.issubset(records[0]),f'Step{stage} probabilities missing columns')
    require(rr.get('input_provenance',{}).get('train_csv_sha256')==TRAIN_SHA,'Upstream training source hash mismatch')
    return records,{'report_sha256':sha(report),'integrity_sha256':sha(integrity),'probabilities_sha256':sha(prob)}

def align(root):
    manifest,prov=source_check(root)
    t,pt=upstream(root,81,'TEXT_OOF_ALL_FIVE_FOLDS_COMPLETE','step81_all_text_oof_probabilities.csv')
    i,pi=upstream(root,82,'IMAGE_OOF_ALL_FIVE_FOLDS_COMPLETE','step82_all_image_oof_probabilities.csv')
    require(pi and pt,'Missing modality source hashes')
    # Step82 explicitly bound its input Step81 provenance; check that link as well.
    p82=read_json(root/'results'/'step82_crisismmd_swin_oof'/'step82_report.json')
    ip=p82['input_provenance']
    require(ip.get('step81_report_sha256')==pt['report_sha256'] and ip.get('step81_integrity_sha256')==pt['integrity_sha256'] and ip.get('step81_text_probabilities_sha256')==pt['probabilities_sha256'],'Step82 does not reference the current frozen Step81 files')
    def index(rows,modality):
        out={}
        for r in rows:
            key=(r['tweet_id'],r['image_id'])
            require(key not in out,f'{modality} duplicate identity: {key}')
            require(key in manifest,f'{modality} unknown identity: {key}')
            src=manifest[key]
            for col,sc in [('event','event'),('group_id','group_id'),('true_label','label')]:
                require(r[col]==src[sc],f'{modality} {col} mismatch for {key}')
            require(r['fold_held_event']==r['event'],f'{modality} fold-held event does not match prediction event')
            p=[float(r['p_'+label]) for label in LABELS]
            require(all(math.isfinite(x) and 0<=x<=1 for x in p) and abs(sum(p)-1)<1e-5,f'{modality} malformed probabilities: {key}')
            require(r['predicted_label']==LABELS[max(range(8),key=lambda j:p[j])],f'{modality} wrong predicted label: {key}')
            out[key]=(r,p)
        require(len(out)==len(manifest),f'{modality} missing locked development records')
        return out
    tm=index(t,'text');im=index(i,'image')
    require(set(tm)==set(im)==set(manifest),'OOF modalities have different identities')
    rows=[]
    for key in sorted(manifest,key=lambda k:(EVENTS.index(manifest[k]['event']),k)):
        src=manifest[key];tr,tp=tm[key];ir,iprob=im[key]
        require(tr['event']==ir['event'] and tr['true_label']==ir['true_label'] and tr['group_id']==ir['group_id'],'Text/image OOF identity misalignment')
        fused=[ALPHA*a+(1-ALPHA)*b for a,b in zip(tp,iprob)]
        rows.append({'event':src['event'],'tweet_id':key[0],'image_id':key[1],'group_id':src['group_id'],'true_label':src['label'],
                     'text_prob':tp,'image_prob':iprob,'fusion_prob':fused})
    prov.update({'step81':pt,'step82':pi,'text_weight':ALPHA,'oof_n':len(rows)})
    return rows,prov

def metrics(rows,modality):
    n=len(rows);require(n>0,'Empty metric cohort')
    truth=[LABELS.index(r['true_label']) for r in rows]
    prob=[r[modality+'_prob'] for r in rows]
    pred=[max(range(8),key=lambda j:p[j]) for p in prob]
    cm=[[0]*8 for _ in range(8)]
    for a,b in zip(truth,pred):cm[a][b]+=1
    pc=[]
    for j,label in enumerate(LABELS):
        tp=cm[j][j];sup=sum(cm[j]);pred_n=sum(cm[k][j] for k in range(8))
        pr=tp/pred_n if pred_n else 0.;rec=tp/sup if sup else 0.
        f1=2*tp/(sup+pred_n) if sup+pred_n else 0.
        pc.append({'label':label,'support':sup,'predicted_count':pred_n,'precision':pr,'recall':rec,'f1':f1})
    correct=sum(a==b for a,b in zip(truth,pred));accur=correct/n
    weighted=sum(z['f1']*z['support'] for z in pc)/n
    nll=-sum(math.log(max(p[y],1e-15)) for p,y in zip(prob,truth))/n
    brier=sum(sum((v-(j==y))**2 for j,v in enumerate(p)) for p,y in zip(prob,truth))/n
    bins=[]
    for b in range(10):
        ix=[j for j,p in enumerate(prob) if min(9,int(max(p)*10))==b]
        m=len(ix);acc=sum(pred[j]==truth[j] for j in ix)/m if m else None
        conf=sum(max(prob[j]) for j in ix)/m if m else None
        bins.append({'bin':b,'lower':b/10,'upper':(b+1)/10,'count':m,'accuracy':acc,'mean_confidence':conf,
                     'abs_gap':abs(acc-conf) if m else None})
    ece=sum(z['count']/n*z['abs_gap'] for z in bins if z['count'])
    out={'n':n,'accuracy':accur,'macro_f1':sum(z['f1'] for z in pc)/8,'weighted_f1':weighted,
         'nll':nll,'brier_multiclass':brier,'ece_10_bins':ece,'confusion_matrix':cm,'classes':pc,
         'mean_top_confidence':sum(max(p) for p in prob)/n}
    return out,bins,truth,pred

def paired(rows,mod_a,mod_b):
    one=two=both=neither=changed=0
    for r in rows:
        y=LABELS.index(r['true_label'])
        a=max(range(8),key=lambda j:r[mod_a+'_prob'][j]);b=max(range(8),key=lambda j:r[mod_b+'_prob'][j])
        x=a==y;z=b==y
        if x and z:both+=1
        elif x:one+=1
        elif z:two+=1
        else:neither+=1
        changed+=a!=b
    return {'a':mod_a,'b':mod_b,'both_correct':both,'a_only_correct':one,'b_only_correct':two,
            'both_wrong':neither,'prediction_changed':changed,'net_correct_difference':one-two,
            'note':'Descriptive event-held-out OOF paired outcomes; not independent post-selection inference.'}

def analyze_rows(rows,prov):
    scores={};bins_out=[];classes=[];events=[];matrix=[]
    for ev in ('ALL',)+EVENTS:
        subset=rows if ev=='ALL' else [r for r in rows if r['event']==ev]
        for mod in ('text','image','fusion'):
            met,bins,_,_=metrics(subset,mod)
            # Keep full per-event confusion and classes in report (interpretable sparse classes).
            scores.setdefault(ev,{})[mod]=met
            events.append({'event':ev,'model':mod,'n':met['n'],'accuracy':met['accuracy'],
                           'macro_f1':met['macro_f1'],'weighted_f1':met['weighted_f1'],'ece_10_bins':met['ece_10_bins'],
                           'nll':met['nll'],'brier_multiclass':met['brier_multiclass']})
            for c in met['classes']:classes.append({'event':ev,'model':mod,**c})
            for b in bins:bins_out.append({'event':ev,'model':mod,**b})
        for a,b in [('fusion','text'),('fusion','image'),('text','image')]:
            matrix.append({'event':ev,**paired(subset,a,b)})
    # Explicitly separate pooled, record-weighted metrics from equal-event macro averages.
    event_mean={mod:{key:sum(scores[e][mod][key] for e in EVENTS)/5 for key in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass')} for mod in ('text','image','fusion')}
    # Purely descriptive selective prediction diagnostics: no thresholds are selected.
    risk=[]
    for mod in ('text','image','fusion'):
        ordered=sorted(rows,key=lambda r:max(r[mod+'_prob']),reverse=True)
        for frac in (1.,.9,.8,.7,.5,.3):
            k=math.floor(len(ordered)*frac+.0000001);require(k>0,'Invalid coverage count')
            retained=ordered[:k]
            correct=sum(LABELS[max(range(8),key=lambda j:r[mod+'_prob'][j])]==r['true_label'] for r in retained)
            risk.append({'model':mod,'requested_coverage':frac,'actual_coverage':k/len(rows),
                         'retained_n':k,'retained_accuracy':correct/k,'selective_error_rate':1-correct/k})
    report={'stage':83,'status':'MATCHED_TEXT_IMAGE_OOF_ANALYSIS_COMPLETE','created_utc':datetime.now(timezone.utc).isoformat(),
            'dataset':'CrisisMMD Step73 humanitarian TRAIN events only','n':len(rows),'event_count':5,
            'frozen_text_weight':ALPHA,'fusion_rule':'p_fusion = 0.75*p_text + 0.25*p_image',
            'source_sha256':prov,'model_metrics':scores,'equal_event_macro_means':event_mean,
            'paired_summary':{'fusion_vs_text':paired(rows,'fusion','text'),
                              'fusion_vs_image':paired(rows,'fusion','image'),
                              'text_vs_image':paired(rows,'text','image')},
            'training_performed':False,'inference_performed':False,'calibration_fitted':False,
            'weights_selected_on_oof':False,'validation_records_read':False,'test_records_read':False,
            'limitations':[
                'Step77 alpha=0.75 was previously selected using Hurricane Irma validation; fixed-weight OOF results are retrospective/exploratory, not a new independent prospective validation.',
                'Five OOF event-fold models per modality are not the final all-development-data model; calibration transfer to the original full-data checkpoint is not established.',
                'Pooled record-weighted results are dominated by large events; equal-event means are descriptive across only five events.',
                'Labels for held-out events are used in this retrospective audit, not for their fold-specific model training; no fitting/calibration/selection performed here.',
                'Observed ECE is not a fitted calibrator or proof of calibrated confidence.',
                'No confidence-coverage operating threshold is selected; selective-risk diagnostics are descriptive.',
                'Rare classes can be absent in individual event folds, but F1 macro denominator remains all eight locked classes.',
                'Neither Hurricane Irma validation nor Sri Lanka prospectively reserved test is accessed; no cross-lingual or attention-model claim.'
            ]}
    return report,events,classes,bins_out,matrix,risk

def write_outputs(out,report,events,classes,bins,matrix,risk):
    require(not out.exists() or not any(out.iterdir()),'Output directory is nonempty; refusing to overwrite frozen analysis')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'step83_report.json',report)
    write_csv(out/'step83_event_metrics.csv',events,['event','model','n','accuracy','macro_f1','weighted_f1','ece_10_bins','nll','brier_multiclass'])
    write_csv(out/'step83_per_class_metrics.csv',classes,['event','model','label','support','predicted_count','precision','recall','f1'])
    write_csv(out/'step83_confidence_bins.csv',bins,['event','model','bin','lower','upper','count','accuracy','mean_confidence','abs_gap'])
    write_csv(out/'step83_paired_outcomes.csv',matrix,['event','a','b','both_correct','a_only_correct','b_only_correct','both_wrong','prediction_changed','net_correct_difference','note'])
    write_csv(out/'step83_selective_risk.csv',risk,['model','requested_coverage','actual_coverage','retained_n','retained_accuracy','selective_error_rate'])
    summary=['# Step 83 — Matched Development-Only OOF Analysis','',
             'Read-only paired audit. No new training, model inference, fusion-weight selection or calibration fitting.',
             'Only five Step73 training events were read; Hurricane Irma and Sri Lanka partitions were not opened.',
             '',f"Paired records: **{report['n']}**. Frozen text weight: **0.75**.",'',
             '| Model | Pooled Accuracy | Pooled Macro-F1 | ECE (10 bins) |', '|---|---:|---:|---:|']
    for mod in ('text','image','fusion'):
        m=report['model_metrics']['ALL'][mod];summary.append(f"| {mod} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['ece_10_bins']:.4f} |")
    summary+=['','## Interpretation','The five folds are genuinely event-held-out for the corresponding trained models. However, the fixed fusion weight had previously been selected on Hurricane Irma; this is retrospective evaluation and not an independent prospective test.','',
              'Event-wise metric variability, rare classes, and checkpoint-to-OOF calibrator transfer should be considered before fitting any calibration model.','',
              'The original all-development XLM-R and Swin-T checkpoints were not modified or accessed.']
    (out/'STEP83_REVIEW.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    files=sorted(p for p in out.iterdir() if p.is_file())
    write_json(out/'step83_integrity.json',{'stage':83,'status':'FROZEN_OUTPUT_INTEGRITY_CREATED',
               'created_utc':datetime.now(timezone.utc).isoformat(),
               'files_sha256':{p.name:sha(p) for p in files},'source_sha256':report['source_sha256']})

def verify(root,out):
    rows,prov=align(root)
    integrity=read_json(out/'step83_integrity.json');report=read_json(out/'step83_report.json')
    require(integrity.get('stage')==83 and report.get('stage')==83 and report.get('status')=='MATCHED_TEXT_IMAGE_OOF_ANALYSIS_COMPLETE','Step83 report/integrity status incorrect')
    require(report.get('source_sha256')==prov and integrity.get('source_sha256')==prov,'Step83 upstream provenance changed')
    hashes=integrity.get('files_sha256',{})
    mandatory={'step83_report.json','step83_event_metrics.csv','step83_per_class_metrics.csv','step83_confidence_bins.csv','step83_paired_outcomes.csv','step83_selective_risk.csv','STEP83_REVIEW.md'}
    require(mandatory==set(hashes),'Step83 integrity file list differs from expected')
    for name,digest in hashes.items():require((out/name).is_file() and sha(out/name)==digest,'Step83 result file checksum changed: '+name)
    require(report.get('n')==len(rows)==12556 and report.get('validation_records_read') is False and report.get('test_records_read') is False,'Step83 dataset invariant failed')
    # Recompute all scalar metrics to detect self-consistent tampering with only the report.
    fresh,*_=analyze_rows(rows,prov)
    for ev in ('ALL',)+EVENTS:
        for mod in ('text','image','fusion'):
            for field in ('n','accuracy','macro_f1','weighted_f1','ece_10_bins','nll','brier_multiclass'):
                a=report['model_metrics'][ev][mod][field];b=fresh['model_metrics'][ev][mod][field]
                require((a==b if field=='n' else abs(a-b)<1e-12),f'Step83 recomputed {ev}/{mod}/{field} mismatch')
    print('STEP83 VERIFIED: 12,556 matched OOF rows, complete integrity, read-only, no validation/test records read.')

def selftest():
    samples=[]
    for ev in EVENTS:
        for k in range(10):
            j=(k+EVENTS.index(ev))%8
            a=[.04]*8;b=[.04]*8;a[j]=.72;b[j]=.72
            samples.append({'event':ev,'true_label':LABELS[j],'text_prob':a,'image_prob':b,'fusion_prob':[ALPHA*x+(1-ALPHA)*y for x,y in zip(a,b)]})
    m,bin_,_,_=metrics(samples,'fusion')
    assert m['accuracy']==1 and m['macro_f1']==1 and abs(sum(z['count'] for z in bin_)-50)<1e-12
    assert paired(samples,'fusion','text')['both_correct']==50
    assert sum(ALPHA*x+(1-ALPHA)*y for x,y in zip(samples[0]['text_prob'],samples[0]['image_prob']))==1
    print('PASS: Step83 metrics, fixed fusion, pairing and confidence-bin self-tests (no local data accessed).')

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    g=ap.add_mutually_exclusive_group(required=True)
    for op in ('self-test','preflight','analyze','verify'):g.add_argument('--'+op,action='store_true')
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--output',type=Path,default=None)
    args=ap.parse_args();out=args.output or args.root/'results'/'step83_crisismmd_matched_oof'
    try:
        if args.self_test:selftest();return
        if args.preflight:
            rows,prov=align(args.root)
            print('STEP83 PREFLIGHT PASSED: paired records:',len(rows),'event counts:',prov['training_event_counts'])
            print('Frozen alpha:',ALPHA,'; no Hurricane Irma validation or Sri Lanka test accessed.')
        elif args.analyze:
            rows,prov=align(args.root)
            data=analyze_rows(rows,prov);write_outputs(out,*data)
            print('STEP83 COMPLETE. Report:',out/'step83_report.json')
            for name in ('text','image','fusion'):
                m=data[0]['model_metrics']['ALL'][name]
                print(name,'accuracy',round(m['accuracy'],6),'macro-F1',round(m['macro_f1'],6),'ECE',round(m['ece_10_bins'],6))
        elif args.verify:verify(args.root,out)
    except Exception as exc:
        print('STEP83 FAILED:',type(exc).__name__,str(exc),file=sys.stderr)
        raise SystemExit(1)
if __name__=='__main__':main()
