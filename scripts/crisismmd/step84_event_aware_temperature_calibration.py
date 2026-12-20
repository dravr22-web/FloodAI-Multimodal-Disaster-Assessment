#!/usr/bin/env python3
"""Step 84: event-separated, OOF temperature-calibration experiment.

Requires unchanged Step73/81/82/83 outputs and Step83 Python script in project root.
ONLY reads locked TRAIN data through Step83, never validation/test, no GPU.
Predeclared method: power/temperature recalibration of probabilities,
 q_j = p_j**(1/T) / sum_k p_k**(1/T), T in [0.5,5].
Fit T on four development events, evaluate the fifth. Comparison is exploratory;
not independent validation of alpha, fold-model training is partially intertwined.

 python step84_event_aware_temperature_calibration.py --self-test
 python step84_event_aware_temperature_calibration.py --preflight
 python step84_event_aware_temperature_calibration.py --calibrate
 python step84_event_aware_temperature_calibration.py --verify
"""
import argparse, csv, hashlib, json, math, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import step83_matched_oof_analysis as s83
except ImportError as e:
    raise SystemExit('Missing step83_matched_oof_analysis.py in E:\\Flood_AI. Restore the original Step83 script; do not replace it.') from e

EVENTS=s83.EVENTS
LABELS=s83.LABELS
MODELS=('text','image','fusion')
LOW,HIGH=0.5,5.0
FIT_ITERS=56
OUTPUT_NAME='step84_crisismmd_event_calibration'

def demand(c,msg):
    if not c: raise RuntimeError(msg)

def digest(p):return s83.sha(p)
def readjson(p):return s83.read_json(p)
def writejson(p,x):s83.write_json(p,x)
def writecsv(p,x,cols):s83.write_csv(p,x,cols)

def get_inputs(root):
    # Step83 validates original Step73 TRAIN checksum and original Step81/82 reports,
    # fold-integrity hashes and exact record identities. Does not read valid/test.
    rows,source=s83.align(root)
    out83=root/'results'/'step83_crisismmd_matched_oof'
    rep=out83/'step83_report.json';integ=out83/'step83_integrity.json'
    for p in (rep,integ):demand(p.is_file(),'Missing required Step83 file: '+str(p))
    ir=readjson(integ); rr=readjson(rep)
    demand(ir.get('stage')==83 and rr.get('status')=='MATCHED_TEXT_IMAGE_OOF_ANALYSIS_COMPLETE','Step83 status invalid')
    demand(rr.get('n')==len(rows)==12556,'Step83 count mismatch')
    demand(rr.get('source_sha256')==source and ir.get('source_sha256')==source,'Step83 provenance does not match locked model outputs')
    demand(rr.get('validation_records_read') is False and rr.get('test_records_read') is False,'Upstream data partition violation')
    expect={'step83_report.json','step83_event_metrics.csv','step83_per_class_metrics.csv','step83_confidence_bins.csv','step83_paired_outcomes.csv','step83_selective_risk.csv','STEP83_REVIEW.md'}
    hashes=ir.get('files_sha256',{})
    demand(set(hashes)==expect,'Step83 integrity inventory changed')
    for name,h in hashes.items():demand((out83/name).is_file() and digest(out83/name)==h,'Step83 source checksum mismatch: '+name)
    counts=Counter(r['event'] for r in rows)
    demand(set(counts)==set(EVENTS),'Missing calibration event')
    src={'step83_report_sha256':digest(rep),'step83_integrity_sha256':digest(integ),'step83_upstream':source,'event_counts':dict(counts)}
    return rows,src

def arrays(rows,mode):
    p=np.asarray([r[mode+'_prob'] for r in rows],dtype=np.float64)
    y=np.asarray([LABELS.index(r['true_label']) for r in rows],dtype=np.int64)
    demand(p.ndim==2 and p.shape[1]==8 and len(y)==len(p),'Invalid probability shape')
    demand(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1,atol=1e-5),'Malformed probabilities')
    return p,y

def recalibrate(p,temp):
    demand(math.isfinite(temp) and temp>0,'Invalid temperature')
    logp=np.log(np.clip(p,1e-12,1.0)) / temp
    logp-=logp.max(axis=1,keepdims=True)
    q=np.exp(logp)
    q/=q.sum(axis=1,keepdims=True)
    return q

def nll_from_logp(logp,y,temp):
    z=logp/temp
    m=z.max(axis=1)
    logsum=m+np.log(np.exp(z-m[:,None]).sum(axis=1))
    return float(np.mean(logsum-z[np.arange(len(y)),y]))

def fit_temperature(p,y):
    demand(len(p)>0,'Cannot fit on empty event collection')
    lp=np.log(np.clip(p,1e-12,1.0))
    # Deterministic bounded golden-section optimizer: fit NLL only on other events.
    ratio=(math.sqrt(5)-1)/2
    a,b=LOW,HIGH
    c=b-ratio*(b-a);d=a+ratio*(b-a)
    fc=nll_from_logp(lp,y,c);fd=nll_from_logp(lp,y,d)
    for _ in range(FIT_ITERS):
        if fc<=fd:
            b,d,fd=d,c,fc;c=b-ratio*(b-a);fc=nll_from_logp(lp,y,c)
        else:
            a,c,fc=c,d,fd;d=a+ratio*(b-a);fd=nll_from_logp(lp,y,d)
    options=[(nll_from_logp(lp,y,x),x) for x in (LOW,HIGH,(a+b)/2)]
    _,t=min(options)
    return t

def diagnostic(p,y):
    n=len(y);demand(n>0,'Empty evaluation set')
    pred=p.argmax(axis=1)
    cm=np.zeros((8,8),dtype=np.int64)
    np.add.at(cm,(y,pred),1)
    sup=cm.sum(axis=1);prn=cm.sum(axis=0);tp=cm.diagonal()
    f1=np.divide(2*tp,sup+prn,out=np.zeros(8),where=(sup+prn)!=0)
    conf=p.max(axis=1)
    bins=np.minimum((conf*10).astype(int),9)
    bc=np.bincount(bins,minlength=10)
    ece=0.0
    for j in range(10):
        if bc[j]:
            mask=(bins==j)
            ece+=float(bc[j]/n*abs(np.mean(pred[mask]==y[mask])-conf[mask].mean()))
    return {'n':int(n),'accuracy':float((pred==y).mean()),'macro_f1':float(f1.mean()),
            'weighted_f1':float(np.dot(f1,sup)/n),
            'ece_10_bins':ece,
            'nll':float(-np.log(np.clip(p[np.arange(n),y],1e-12,1.0)).mean()),
            'brier_multiclass':float(np.mean(np.sum((p-np.eye(8)[y])**2,axis=1))),
            'mean_top_confidence':float(conf.mean())}

def calculate(rows,source):
    event=np.asarray([r['event'] for r in rows],dtype=object)
    reports=[]; predrows=[];temp_rows=[]
    model_cache={m:arrays(rows,m) for m in MODELS}
    for mode in MODELS:
        p,y=model_cache[mode]
        for ev in EVENTS:
            train=event!=ev;test=~train
            demand(train.sum()+test.sum()==len(rows) and train.sum()>0 and test.sum()>0,'Empty/invalid event split')
            T=fit_temperature(p[train],y[train])
            original=p[test];calib=recalibrate(original,T)
            old=diagnostic(original,y[test]);new=diagnostic(calib,y[test])
            demand(np.array_equal(original.argmax(axis=1),calib.argmax(axis=1)),'Temperature scaling unexpectedly changed predicted class')
            result={'model':mode,'held_out_event':ev,'fitting_events':','.join(x for x in EVENTS if x!=ev),
                    'fit_records':int(train.sum()),'evaluation_records':int(test.sum()),
                    'temperature':float(T),'temperature_lower_bound':LOW,'temperature_upper_bound':HIGH,
                    'before':old,'after':new,
                    'delta_nll':new['nll']-old['nll'],'delta_ece':new['ece_10_bins']-old['ece_10_bins'],
                    'delta_brier':new['brier_multiclass']-old['brier_multiclass']}
            reports.append(result)
            temp_rows.append({'model':mode,'held_out_event':ev,'fit_records':int(train.sum()),'evaluation_records':int(test.sum()),'temperature':float(T),
                              **{'before_'+x:old[x] for x in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass')},
                              **{'after_'+x:new[x] for x in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass')}})
            # Store only validation-stage predictions; all records are original Step73 TRAIN.
            indices=np.where(test)[0]
            for local,idx in enumerate(indices):
                row=rows[int(idx)]
                rec={'model':mode,'held_out_event':ev,'tweet_id':row['tweet_id'],'image_id':row['image_id'],
                     'group_id':row['group_id'],'true_label':row['true_label'],
                     'predicted_label':LABELS[int(original[local].argmax())],
                     'temperature':float(T)}
                for j,label in enumerate(LABELS):
                    rec['p_'+label]=float(calib[local,j])
                predrows.append(rec)
    # Summaries across event-held-out predictions; fit for each event on the other events.
    pooled={}; eventmeans={}
    for mode in MODELS:
        entries=[z for z in reports if z['model']==mode]
        pp=model_cache[mode][0];y=model_cache[mode][1]
        qq=np.empty_like(pp)
        for er in entries:
            ev=er['held_out_event'];mask=event==ev
            qq[mask]=recalibrate(pp[mask],er['temperature'])
        pooled[mode]={'uncalibrated':diagnostic(pp,y),'event_held_out_temperature':diagnostic(qq,y)}
        eventmeans[mode]={tag:{field:float(np.mean([r[tag][field] for r in entries])) for field in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass')}
                          for tag in ('before','after')}
    report={'stage':84,'status':'EVENT_AWARE_OOF_TEMPERATURE_ANALYSIS_COMPLETE',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'task':'CrisisMMD humanitarian eight-class classification',
            'calibration_method':'single scalar temperature on log clipped probabilities: softmax(log(max(p,1e-12))/T)',
            'fit_objective':'negative log-likelihood','temperature_search_interval':[LOW,HIGH],
            'fit_iterations':FIT_ITERS,'alpha':0.75,'alpha_selected_here':False,
            'event_count':5,'record_count':len(rows),'n_calibration_fits':len(reports),
            'fold_results':reports,'pooled_metrics':pooled,'equal_event_means':eventmeans,
            'source_sha256':source,
            'models_retrained':False,'model_inference_performed':False,
            'new_calibration_fitted_on_development':True,
            'validation_records_read':False,'test_records_read':False,
            'limitations':[
                'Calibration is fitted on four Step73 development-event OOF predictions and assessed on the fifth, with no held-out evaluation labels used in the corresponding fit.',
                'Important cross-fold dependence: base models producing calibrator-training OOF scores can have trained on the event held out for calibration assessment. Thus this is not a fully independent nested evaluation; results remain exploratory.',
                'Alpha=0.75 was previously selected using Hurricane Irma. Neither that event nor Sri Lanka is read here.',
                'These probability-level temperatures are fitted for OOF fold-specific models, not validated for transfer to the original all-development checkpoints.',
                'Same-class ranking and argmax predictions are invariant under positive scalar temperature scaling. Any change in accuracy or F1 is a bug.',
                'Single disaster events and sparse rare classes limit reliability, across-event CIs, and calibration generalization.',
                'Calibrators are fitted on OOF probabilities, which differ from logits; clipping and the method must be reported.',
                'No attention-based multimodal model, cross-lingual evaluation, final test access, or operational abstention claims.'
            ]}
    return report,temp_rows,predrows

def write_outputs(out,report,summary,probs):
    demand(not out.exists() or not any(out.iterdir()),'Step84 output folder is nonempty: refusing to overwrite prior analysis')
    out.mkdir(parents=True,exist_ok=True)
    writejson(out/'step84_report.json',report)
    cols=['model','held_out_event','fit_records','evaluation_records','temperature']
    cols += [t+'_'+z for t in ('before','after') for z in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass')]
    writecsv(out/'step84_fold_calibration_metrics.csv',summary,cols)
    pcols=['model','held_out_event','tweet_id','image_id','group_id','true_label','predicted_label','temperature']+['p_'+x for x in LABELS]
    writecsv(out/'step84_calibrated_development_oof_probabilities.csv',probs,pcols)
    review=['# Step 84 — Development-Only Event-Aware Temperature Scaling','',
            'Fitted one positive scalar T per model per held-out development event. No new base-model training or inference.','',
            'The scalar transformation is softmax(log(clip(p, 1e-12, 1))/T), minimizing NLL on the other four events.','',
            '| Modality | Pooled original NLL | Event-held-out calibrated NLL | Original ECE | Calibrated ECE |','|---|---:|---:|---:|---:|']
    for mod in MODELS:
        x=report['pooled_metrics'][mod]
        review.append(f"| {mod} | {x['uncalibrated']['nll']:.5f} | {x['event_held_out_temperature']['nll']:.5f} | {x['uncalibrated']['ece_10_bins']:.5f} | {x['event_held_out_temperature']['ece_10_bins']:.5f} |")
    review+=['','## Interpretation','These results are exploratory and not fully independent: base OOF models contributing calibrator-training probabilities may have been trained using the currently held-out assessment event.','',
              'Temperature scaling preserves argmax, so accuracy and F1 cannot improve here. Better NLL/ECE does not establish cross-event deployment calibration.','',
              'The original full-training checkpoints have not been recalibrated. Keep Hurricane Irma and Sri Lanka untouched for this experiment.']
    (out/'STEP84_REVIEW.md').write_text('\n'.join(review)+'\n',encoding='utf-8')
    files=sorted(p for p in out.iterdir() if p.is_file())
    writejson(out/'step84_integrity.json',{'stage':84,'files_sha256':{p.name:digest(p) for p in files},
                                         'source_sha256':report['source_sha256']})

def verify(root,out):
    rows,source=get_inputs(root)
    rep=readjson(out/'step84_report.json');integrity=readjson(out/'step84_integrity.json')
    demand(rep.get('status')=='EVENT_AWARE_OOF_TEMPERATURE_ANALYSIS_COMPLETE' and rep.get('source_sha256')==source,'Step84 report provenance invalid')
    demand(integrity.get('stage')==84 and integrity.get('source_sha256')==source,'Step84 integrity provenance invalid')
    hashes=integrity.get('files_sha256',{})
    expected={'step84_report.json','step84_fold_calibration_metrics.csv','step84_calibrated_development_oof_probabilities.csv','STEP84_REVIEW.md'}
    demand(set(hashes)==expected,'Step84 file inventory mismatch')
    for name,h in hashes.items():demand((out/name).is_file() and digest(out/name)==h,'Step84 output modified: '+name)
    demand(rep.get('record_count')==len(rows)==12556 and rep.get('n_calibration_fits')==15,'Step84 coverage invalid')
    demand(rep.get('validation_records_read') is False and rep.get('test_records_read') is False,'Step84 partition access invalid')
    # Recompute fitted temperatures and numerical metrics, not only file checksums.
    fresh,_,_=calculate(rows,source)
    for m in MODELS:
        for state in ('uncalibrated','event_held_out_temperature'):
            for field in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass'):
                demand(abs(rep['pooled_metrics'][m][state][field]-fresh['pooled_metrics'][m][state][field])<1e-11,
                       'Step84 recomputation mismatch '+m+'/'+state+'/'+field)
    for a,b in zip(rep['fold_results'],fresh['fold_results']):
        demand(a['model']==b['model'] and a['held_out_event']==b['held_out_event'] and abs(a['temperature']-b['temperature'])<1e-11,
               'Step84 temperature recomputation mismatch')
    print('STEP84 VERIFIED: 15 event-held-out scalar temperature fits; complete 12,556-record coverage; sources and results unchanged.')

def selftest():
    p=np.array([[.7,.1,.1,.1,0,0,0,0],[.2,.4,.2,.2,0,0,0,0],[.1,.1,.1,.7,0,0,0,0]],dtype=float)
    y=np.array([0,1,3],dtype=int)
    for t in (0.5,1.,1.5,5.):
        q=recalibrate(p,t)
        assert np.allclose(q.sum(axis=1),1.) and np.array_equal(q.argmax(1),p.argmax(1))
    assert np.allclose(recalibrate(p,1),p)
    t=fit_temperature(p,y)
    assert LOW<=t<=HIGH
    res=diagnostic(recalibrate(p,t),y)
    assert res['n']==3 and res['accuracy']==1.
    assert abs(nll_from_logp(np.log(np.clip(p,1e-12,1)),y,t)-res['nll'])<1e-9
    print('PASS: Step84 bounded temperature optimization, probability normalization, metrics, and decision invariance self-tests.')

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','preflight','calibrate','verify'):group.add_argument('--'+flag,action='store_true')
    parser.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args();out=args.output or args.root/'results'/OUTPUT_NAME
    try:
        if args.self_test: selftest();return
        if args.preflight:
            rows,source=get_inputs(args.root)
            print('STEP84 PREFLIGHT PASSED:',len(rows),'aligned development-only OOF records,',len(EVENTS),'events.')
            print('Step83 checksum:',source['step83_report_sha256'])
            print('No Hurricane Irma/Sri Lanka partitions accessed.')
        elif args.calibrate:
            rows,source=get_inputs(args.root)
            report,summary,probs=calculate(rows,source)
            write_outputs(out,report,summary,probs)
            print('STEP84 COMPLETE:',out/'step84_report.json')
            for mod in MODELS:
                z=report['pooled_metrics'][mod]
                print(mod,'NLL before/after',round(z['uncalibrated']['nll'],5),round(z['event_held_out_temperature']['nll'],5),
                      'ECE before/after',round(z['uncalibrated']['ece_10_bins'],5),round(z['event_held_out_temperature']['ece_10_bins'],5))
        else: verify(args.root,out)
    except Exception as e:
        print('STEP84 FAILED:',type(e).__name__,str(e),file=sys.stderr)
        raise SystemExit(1)
if __name__=='__main__':main()
