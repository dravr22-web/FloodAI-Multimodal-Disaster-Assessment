#!/usr/bin/env python3
"""Step 85: read-only robustness and transfer-readiness analysis of Step84 event calibration.

Windows:
 python step85_calibration_robustness_audit.py --self-test
 python step85_calibration_robustness_audit.py --preflight
 python step85_calibration_robustness_audit.py --audit
 python step85_calibration_robustness_audit.py --verify

No training, inference, temperature fitting, threshold or fusion selection, validation or test access.
"""
import argparse,csv,hashlib,json,math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import step84_event_aware_temperature_calibration as s84

EVENTS=s84.EVENTS
MODES=s84.MODELS
LABELS=s84.LABELS
OUTPUT='step85_crisismmd_calibration_robustness'
STEP84='step84_crisismmd_event_calibration'

def check(x,msg):
    if not x: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_json(p):
    with open(p,encoding='utf-8') as f:return json.load(f)

def save_json(p,o):p.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')

def save_csv(p,rows,fields):
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def get_sources(root):
    # Step84's source loader independently aligns original TRAIN probabilities and verifies
    # Step73/81/82/83 immutable provenance. NO *_validation or *_test reads.
    rows,upstream=s84.get_inputs(root)
    od=root/'results'/STEP84
    rep_path=od/'step84_report.json';int_path=od/'step84_integrity.json'
    check(rep_path.is_file() and int_path.is_file(),'Missing Step84 report/integrity')
    r=load_json(rep_path);it=load_json(int_path)
    check(r.get('stage')==84 and r.get('status')=='EVENT_AWARE_OOF_TEMPERATURE_ANALYSIS_COMPLETE','Step84 status invalid')
    check(r.get('source_sha256')==upstream and it.get('source_sha256')==upstream,'Step84 upstream mismatch')
    check(r.get('record_count')==len(rows)==12556 and r.get('n_calibration_fits')==15,'Step84 record/fit count invalid')
    check(r.get('validation_records_read') is False and r.get('test_records_read') is False,'Step84 leaked source partitions')
    expect={'step84_report.json','step84_fold_calibration_metrics.csv','step84_calibrated_development_oof_probabilities.csv','STEP84_REVIEW.md'}
    hashes=it.get('files_sha256',{})
    check(set(hashes)==expect,'Unexpected Step84 file inventory')
    for name,h in hashes.items():check((od/name).is_file() and sha(od/name)==h,'Step84 file checksum mismatch '+name)
    source={'step84_report_sha256':sha(rep_path),'step84_integrity_sha256':sha(int_path),
            'step84_files_sha256':hashes,'upstream':upstream}
    return rows,r,source

def diagnostics(p,y,coverage):
    # Rank by maximum predicted class probability; no fitted rejection threshold.
    c=p.max(axis=1);order=np.argsort(-c,kind='stable')
    k=max(1,int(math.floor(len(y)*coverage+1e-9)))
    subset=order[:k]
    return {'requested_coverage':float(coverage),'coverage':float(k/len(y)),'retained_n':int(k),
            'accuracy':float((p[subset].argmax(1)==y[subset]).mean()),
            'error_rate':float((p[subset].argmax(1)!=y[subset]).mean()),
            'lowest_retained_confidence':float(c[subset].min())}

def ece_bins(p,y,bins=10):
    conf=p.max(1);good=(p.argmax(1)==y)
    idx=np.minimum((conf*bins).astype(int),bins-1)
    out=[]
    for i in range(bins):
        mask=idx==i;n=int(mask.sum())
        acc=float(good[mask].mean()) if n else None
        avg=float(conf[mask].mean()) if n else None
        out.append({'bin':i,'bin_lower':i/bins,'bin_upper':(i+1)/bins,
                    'n':n,'mean_confidence':avg,'accuracy':acc,
                    'gap':abs(acc-avg) if n else None})
    return out

def audit(rows,r,source):
    events=np.asarray([z['event'] for z in rows],dtype=object)
    y=np.asarray([LABELS.index(z['true_label']) for z in rows],dtype=np.int64)
    folds={(z['model'],z['held_out_event']):z for z in r['fold_results']}
    check(len(folds)==15,'Duplicate/missing fold calibration records')
    results={}; temps=[];event_deltas=[];curves=[];bins=[];prediction_change=[]
    for model in MODES:
        p,_=s84.arrays(rows,model)
        calibrated=np.zeros_like(p)
        temp_by_event=[]
        for ev in EVENTS:
            z=folds[(model,ev)];t=float(z['temperature']);mask=events==ev
            check(0.5<=t<=5.0 and int(mask.sum())==z['evaluation_records'],'Invalid event temperature/coverage')
            calibrated[mask]=s84.recalibrate(p[mask],t)
            check(np.array_equal(p[mask].argmax(1),calibrated[mask].argmax(1)),'Predictions changed in temperature scaling')
            a=s84.diagnostic(p[mask],y[mask]);b=s84.diagnostic(calibrated[mask],y[mask])
            for name,val in [('before',a),('after',b)]:
                for metric in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass'):
                    check(abs(float(z[name][metric])-val[metric])<1e-9,'Step84 metrics inconsistent '+model+'/'+ev+'/'+metric)
            temp_by_event.append(t)
            event_deltas.append({'model':model,'event':ev,'n':int(mask.sum()),'temperature':t,
                                 'ece_before':a['ece_10_bins'],'ece_after':b['ece_10_bins'],
                                 'ece_delta':b['ece_10_bins']-a['ece_10_bins'],
                                 'brier_before':a['brier_multiclass'],'brier_after':b['brier_multiclass'],
                                 'brier_delta':b['brier_multiclass']-a['brier_multiclass'],
                                 'nll_before':a['nll'],'nll_after':b['nll'],
                                 'nll_delta':b['nll']-a['nll'],
                                 'classification_unchanged':True})
            temps.append({'model':model,'event':ev,'n':int(mask.sum()),'temperature':t,'log_temperature':math.log(t)})
        initial=s84.diagnostic(p,y);final=s84.diagnostic(calibrated,y)
        for state,metrics,key in [('uncalibrated',initial,'uncalibrated'),('event_held_out_temperature',final,'event_held_out_temperature')]:
            for k in ('accuracy','macro_f1','ece_10_bins','nll','brier_multiclass'):
                check(abs(float(r['pooled_metrics'][model][key][k])-metrics[k])<1e-9,
                      'Step84 pooled metric mismatch '+model+'/'+k)
            pp=p if state=='uncalibrated' else calibrated
            for frac in (1.0,0.9,0.8,0.7,0.5,0.3):
                curves.append({'model':model,'state':state,**diagnostics(pp,y,frac)})
            for b in ece_bins(pp,y):bins.append({'model':model,'state':state,**b})
            for ev in EVENTS:
                mask=events==ev
                for frac in (1.0,0.8,0.5):
                    curves.append({'model':model,'state':state,'event':ev,**diagnostics(pp[mask],y[mask],frac)})
        pred_changes=int(np.count_nonzero(p.argmax(1)!=calibrated.argmax(1)))
        prediction_change.append({'model':model,'argmax_changes':pred_changes})
        tt=np.asarray(temp_by_event)
        results[model]={'temperature_mean':float(tt.mean()),'temperature_sd_sample':float(tt.std(ddof=1)),
                        'temperature_min':float(tt.min()),'temperature_max':float(tt.max()),
                        'temperature_range':float(np.ptp(tt)),
                        'temperature_coefficient_of_variation':float(tt.std(ddof=1)/tt.mean()),
                        'events_ece_improved':sum(z['ece_delta']<0 for z in event_deltas if z['model']==model),
                        'events_brier_improved':sum(z['brier_delta']<0 for z in event_deltas if z['model']==model),
                        'events_nll_improved':sum(z['nll_delta']<0 for z in event_deltas if z['model']==model),
                        'pooled_before':initial,'pooled_after':final,'argmax_changes':pred_changes}
    # Not a formal across-event confidence interval: only five heterogeneous events.
    report={'stage':85,'status':'CALIBRATION_ROBUSTNESS_READ_ONLY_COMPLETE',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'n':len(rows),'events':list(EVENTS),'models':list(MODES),
            'analysis':'Temperature stability; ECE/NLL/Brier event deltas; descriptive top-confidence risk coverage; confidence-bin audit',
            'results':results,'event_deltas':event_deltas,'prediction_change':prediction_change,
            'source_sha256':source,'no_new_fits':True,'no_classification_model_training':True,
            'model_inference_performed':False,'fusion_weight_modified':False,
            'validation_records_read':False,'test_records_read':False,
            'transfer_readiness':{
                'transfer_to_original_full_training_checkpoints_validated':False,
                'fresh_independent_test_evaluation_performed':False,
                'fusion_temperature_nll_pooled_improved':results['fusion']['pooled_after']['nll']<results['fusion']['pooled_before']['nll'],
                'recommendation':'Keep uncalibrated fusion as primary probability baseline unless a fully independent evaluation supports calibration. Report Step84 temperature fits as exploratory diagnostics.'},
            'limitations':[
                'OOF base models overlap in training histories across events; temperature assessment is not fully nested independent validation.',
                'Fusion alpha 0.75 was chosen on Hurricane Irma; these OOF results are retrospective and must not be called independent confirmation.',
                'Risk-coverage uses within-sample confidence rankings; it does not define a transferable abstention threshold or prove deployment risk.',
                'Five disaster events are too few for strong across-event uncertainty generalization claims.',
                'Step84 OOF temperature fits have not been validated for original all-development training checkpoints.',
                'A single scalar temperature preserves argmax and thus cannot recover unpredicted rare classes.',
                'No validation or Sri Lanka test records accessed. No cross-lingual or attention-based multimodal model evaluated.'
            ]}
    return report,temps,event_deltas,curves,bins

def write_outputs(out,rep,temps,deltas,curves,bins):
    check(not out.exists() or not any(out.iterdir()),'Output directory nonempty. Refusing to overwrite: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'step85_report.json',rep)
    save_csv(out/'step85_temperature_stability.csv',temps,['model','event','n','temperature','log_temperature'])
    save_csv(out/'step85_event_calibration_deltas.csv',deltas,['model','event','n','temperature','ece_before','ece_after','ece_delta','brier_before','brier_after','brier_delta','nll_before','nll_after','nll_delta','classification_unchanged'])
    save_csv(out/'step85_risk_coverage.csv',curves,['model','state','event','requested_coverage','coverage','retained_n','accuracy','error_rate','lowest_retained_confidence'])
    save_csv(out/'step85_confidence_bins.csv',bins,['model','state','bin','bin_lower','bin_upper','n','mean_confidence','accuracy','gap'])
    report=['# Step 85 — Calibration robustness and transfer readiness','',
            'Read-only review of Step84 developmental OOF temperature scaling. No fitting, new model inference, or validation/test access.','',
            '| Model | Temperature mean ± SD | ECE improvements | Brier improvements | NLL improvements | Pooled NLL before → after |',
            '|---|---:|---:|---:|---:|---:|']
    for m in MODES:
        z=rep['results'][m]
        report.append(f"| {m} | {z['temperature_mean']:.4f} ± {z['temperature_sd_sample']:.4f} | {z['events_ece_improved']}/5 | {z['events_brier_improved']}/5 | {z['events_nll_improved']}/5 | {z['pooled_before']['nll']:.5f} → {z['pooled_after']['nll']:.5f} |")
    report+=['','## Limitations','','Temperature evaluations are exploratory: overlapping OOF base-model training-event histories make the procedure non-nested. No performance claims on Hurricane Irma or Sri Lanka are made.','',
             'Temperature scaling does not alter predicted labels, classification accuracy, or class-wise F1. The risk-coverage tables are descriptive; no threshold has been selected.','',
             '## Next protocol','','For publication-quality independent claims, predefine a final full-model calibration strategy and validate on a genuinely new independent disaster event. Avoid selecting models, calibration, or thresholds on the prospectively reserved Sri Lanka test.']
    (out/'STEP85_REVIEW.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    names=sorted(p for p in out.iterdir() if p.is_file())
    save_json(out/'step85_integrity.json',{'stage':85,'source_sha256':rep['source_sha256'],
              'files_sha256':{p.name:sha(p) for p in names}})

def verify(root,out):
    rows,r,source=get_sources(root)
    rep=load_json(out/'step85_report.json');integ=load_json(out/'step85_integrity.json')
    check(rep.get('status')=='CALIBRATION_ROBUSTNESS_READ_ONLY_COMPLETE' and rep.get('source_sha256')==source,'Step85 report source mismatch')
    check(integ.get('stage')==85 and integ.get('source_sha256')==source,'Step85 integrity source mismatch')
    expected={'step85_report.json','step85_temperature_stability.csv','step85_event_calibration_deltas.csv','step85_risk_coverage.csv','step85_confidence_bins.csv','STEP85_REVIEW.md'}
    check(set(integ.get('files_sha256',{}))==expected,'Step85 file inventory changed')
    for name,h in integ['files_sha256'].items():check((out/name).is_file() and sha(out/name)==h,'Step85 file hash mismatch '+name)
    new,temps,deltas,curves,bins=audit(rows,r,source)
    for model in MODES:
        a=rep['results'][model];b=new['results'][model]
        for k in ('temperature_mean','temperature_sd_sample','temperature_min','temperature_max', 'events_ece_improved','events_brier_improved','events_nll_improved','argmax_changes'):
            check(abs(a[k]-b[k])<1e-9,'Step85 recompute mismatch '+model+'/'+k)
    check(len(temps)==15 and len(deltas)==15 and len(curves)==3*2*(6+5*3) and len(bins)==60,'Output cardinality mismatch')
    print('STEP85 VERIFIED: frozen source hashes, 15 temperatures, event metrics, and full 12,556-record calculation.')

def selftest():
    p=np.asarray([[.8,.2,0,0,0,0,0,0],[.3,.7,0,0,0,0,0,0],[.45,.55,0,0,0,0,0,0]],float)
    y=np.array([0,1,0]);q=s84.recalibrate(p,1.5)
    check(np.array_equal(p.argmax(1),q.argmax(1)),'Temperature changed labels')
    check(diagnostics(p,y,.5)['retained_n']==1,'Risk coverage count incorrect')
    check(sum(x['n'] for x in ece_bins(p,y))==3,'ECE-bin records missing')
    check(np.allclose(q.sum(axis=1),1),'Temperature invalid simplex')
    print('PASS: normalization, decision invariance, confidence bins, risk coverage, numerical checks.')

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    g=ap.add_mutually_exclusive_group(required=True)
    for name in ('self-test','preflight','audit','verify'):g.add_argument('--'+name,action='store_true')
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--output',type=Path)
    a=ap.parse_args();out=a.output or a.root/'results'/OUTPUT
    try:
        if a.self_test:selftest()
        elif a.preflight:
            rows,r,source=get_sources(a.root)
            check(len(r['fold_results'])==15,'Missing temperature fits')
            print('PREFLIGHT PASS: upstream SHA-256 verified, 12,556 original TRAIN records, 15 Step84 calibration fits. No test/validation access.')
        elif a.audit:
            rows,r,source=get_sources(a.root)
            rep,temps,deltas,curves,bins=audit(rows,r,source)
            write_outputs(out,rep,temps,deltas,curves,bins)
            print('STEP85 COMPLETE:',out/'step85_report.json')
            for m,z in rep['results'].items():
                print(m,'mean_T',round(z['temperature_mean'],4),'ECE improved',z['events_ece_improved'],'NLL improved',z['events_nll_improved'])
        else:verify(a.root,out)
    except (RuntimeError,FileNotFoundError,ValueError,KeyError,AssertionError) as e:
        ap.exit(2,'ERROR: '+str(e)+'\n')

if __name__=='__main__':main()
