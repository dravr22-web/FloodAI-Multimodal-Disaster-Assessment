#!/usr/bin/env python3
"""Step 65 — read-only diagnosis of the COMPLETED Germany external evaluation.

Uses ONLY archived Step 64 report/per-source count CSV and Step 60 Louisiana report.
Does not read Germany images/manifests, perform inference, tune thresholds, or modify
any historical experiment output. Do not use this diagnostic to adjust the locked
model and re-score Germany as though it were a new independent test.

Windows Anaconda Prompt:
  conda activate flood_ai
  cd /d E:\\Flood_AI
  python step65_external_failure_analysis.py --preflight
  python step65_external_failure_analysis.py --run

Optional: --root E:\\Flood_AI --out E:\\Flood_AI\\results\\spacenet8_step65_failure_analysis
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path(r'E:\Flood_AI')
CLASSES = ('benchmark_nonflood_building','benchmark_flood_building',
           'benchmark_nonflood_road','benchmark_flood_road')
EXPECTED_CHECKPOINT = '8c1bbf3a23c2602ba94bf0ec9714eb5877d2c2dcd9a1dd874b081248b543be77'
EXPECTED_MANIFEST = '92bf785d63724c5421d50a1e49a5b5ba73a3b5c287abcdc65686e17b8f03835e'
THRESHOLDS = {'benchmark_nonflood_building':.9, 'benchmark_flood_building':.2,
              'benchmark_nonflood_road':.8, 'benchmark_flood_road':.7}


def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def load_json(p):
    with p.open('r',encoding='utf-8-sig') as f: return json.load(f)

def check(expr, reason):
    if not expr: raise RuntimeError(reason)

def ratio(a,b): return a/b if b else None

def aggregate_metrics(m, valid):
    tp,fp,fn,tn=(int(m[k]) for k in ('tp','fp','fn','tn'))
    check(min(tp,fp,fn,tn)>=0,'Negative confusion counts')
    check(tp+fp+fn+tn==valid,'Confusion counts do not equal valid pixel count')
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,
                support_positive=tp+fn,predicted_positive=tp+fp,
                truth_prevalence=ratio(tp+fn,valid),
                prediction_fraction=ratio(tp+fp,valid),
                iou=ratio(tp,tp+fp+fn),dice=ratio(2*tp,2*tp+fp+fn),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                false_positive_rate=ratio(fp,fp+tn),
                false_negative_rate=ratio(fn,fn+tp),
                prediction_to_truth_positive_ratio=ratio(tp+fp,tp+fn))

def audit_inputs(root):
    base=root/'results'
    f64=base/'spacenet8_step64_germany_one_time'/'step64_report.json'
    f60=base/'spacenet8_step60_numerical_overlap'/'step60_report.json'
    check(f64.is_file() and f60.is_file(), 'Missing archived Step64 or Step60 report')
    ext=load_json(f64); val=load_json(f60)
    check(ext.get('stage')==64 and ext.get('status')=='COMPLETE_ONE_TIME_GERMANY_EXTERNAL_DOMAIN', 'Step64 is not a completed one-time run')
    check(val.get('stage')==60 and val.get('step57_validation_reproduced') is True, 'Step60 Louisiana reference not reproduced')
    check(ext.get('training_performed') is False and ext.get('germany_based_tuning_performed') is False, 'External run reports training or Germany tuning')
    check(ext.get('checkpoint_epoch')==7 and ext.get('checkpoint_sha256')==EXPECTED_CHECKPOINT,'External checkpoint mismatch')
    check(ext.get('germany_manifest_sha256')==EXPECTED_MANIFEST, 'External manifest mismatch')
    check(ext.get('policy')=='flood_priority' and ext.get('thresholds')==THRESHOLDS, 'External prediction policy changed')
    check(ext.get('amp')=='cuda_fp16_autocast','External inference precision differs')
    check(ext.get('germany_tiles_processed')==1272 and ext.get('germany_sources_analyzed')==202,'External dataset count mismatch')
    check(ext.get('within_pair_conflicts')=={'building':0,'road':0},'External predictions contain within-pair conflicts')
    check(val.get('locked_thresholds')==THRESHOLDS and val.get('locked_predictor_rule')=='flood_priority','Louisiana reference policy differs')
    check(val.get('validation_tiles_processed')==1005,'Incomplete Louisiana validation reference')
    check(abs(val['macro_iou']-ext['louisiana_validation_macro_iou_reference'])<1e-12,'Louisiana reference differs')
    check(abs((ext['macro_iou']-val['macro_iou'])*100-ext['delta_vs_louisiana_validation_pp'])<1e-9,'Reported domain delta inconsistent')
    check(set(ext['per_class_metrics'])==set(CLASSES) and set(val['per_class_metrics'])==set(CLASSES), 'Missing metrics')
    check(ext.get('valid_pixels',0)>0,'No valid Germany pixels')
    check(ext.get('source_bootstrap_resamples_valid')==2000,'Existing external bootstrap incomplete')
    return f64,f60,ext,val

def per_source_analysis(path, ext, expected):
    if not path.is_file():
        return {'status':'NOT_AVAILABLE','reason':'Optional archived Step64 per-source CSV not present. No Germany files were read.'}, []
    with path.open('r',newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    needed={'source_label','tiles','valid_pixels','class','tp','fp','fn','tn','building_road_overlap_pixels'}
    check(bool(rows) and needed.issubset(rows[0]),'Step64 per-source CSV schema differs')
    bysrc=defaultdict(dict)
    for r in rows:
        sid=r['source_label']; cl=r['class']
        check(sid and cl in CLASSES and cl not in bysrc[sid], 'Duplicate/unknown source-class row')
        bysrc[sid][cl]=r
    check(len(bysrc)==ext['germany_sources_analyzed'], 'Per-source CSV source count differs')
    summed={cl:{k:0 for k in ('tp','fp','fn','tn')} for cl in CLASSES}
    summaries=[]
    for sid, d in sorted(bysrc.items()):
        check(set(d)==set(CLASSES),f'Missing class for source {sid}')
        tiles={int(v['tiles']) for v in d.values()}
        valid={int(v['valid_pixels']) for v in d.values()}
        overlaps={int(v['building_road_overlap_pixels']) for v in d.values()}
        check(len(tiles)==len(valid)==len(overlaps)==1, f'Nonmatching source metadata: {sid}')
        nvalid=next(iter(valid))
        entry={'source_label':sid,'tiles':next(iter(tiles)),'valid_pixels':nvalid,
               'building_road_overlap_pixels':next(iter(overlaps))}
        for cl in CLASSES:
            rr=d[cl]; counts={k:int(rr[k]) for k in ('tp','fp','fn','tn')}
            calc=aggregate_metrics(counts,nvalid)
            for k in ('tp','fp','fn','tn'): summed[cl][k]+=counts[k]
            entry[cl]={'tp':counts['tp'],'fp':counts['fp'],'fn':counts['fn'],
                       'gt_positive':calc['support_positive'],
                       'predicted_positive':calc['predicted_positive'],
                       'iou':calc['iou'],'recall':calc['recall']}
        summaries.append(entry)
    check(sum(s['tiles'] for s in summaries)==1272,'Per-source total tile count mismatch')
    check(sum(s['valid_pixels'] for s in summaries)==ext['valid_pixels'],'Per-source valid pixels mismatch')
    check(sum(s['building_road_overlap_pixels'] for s in summaries)==ext['cross_category_overlap']['building_road_overlap_pixels'], 'Per-source category overlap mismatch')
    for cl in CLASSES:
        check(summed[cl]=={k:int(ext['per_class_metrics'][cl][k]) for k in summed[cl]}, f'Per-source sums do not reproduce Germany {cl} confusion matrix')
    stats={}
    for cl in CLASSES:
        relevant=[s for s in summaries if s[cl]['gt_positive']>0]
        vals=[s[cl]['iou'] for s in relevant if s[cl]['iou'] is not None]
        zero_tp=sum(1 for s in relevant if s[cl]['tp']==0)
        zero_pred=sum(1 for s in relevant if s[cl]['predicted_positive']==0)
        stats[cl]={'sources_with_gt_positive':len(relevant),
                   'sources_with_zero_tp_among_gt_positive':zero_tp,
                   'sources_with_zero_predictions_among_gt_positive':zero_pred,
                   'median_source_iou_when_gt_positive':statistics.median(vals) if vals else None,
                   'source_iou_quartiles_when_gt_positive':percentiles(vals,[25,75]) if vals else None,
                   'note':'Unweighted source-IoU summaries differ from aggregate (micro) pixel IoU.'}
    return {'status':'VERIFIED_AGAINST_STEP64','source_count':len(summaries),
            'source_level_diagnostics':stats,'csv_sha256':sha256(path)}, summaries

def percentiles(arr, pct):
    a=sorted(arr)
    if not a:return [None for _ in pct]
    out=[]
    for p in pct:
        pos=(len(a)-1)*p/100;lo=int(pos);hi=min(lo+1,len(a)-1);w=pos-lo
        out.append(a[lo]*(1-w)+a[hi]*w)
    return out

def build_report(root):
    f64,f60,ext,val=audit_inputs(root)
    perpath=root/'results'/'spacenet8_step64_germany_one_time'/'step64_per_source_counts.csv'
    per,sources=per_source_analysis(perpath,ext,None)
    germany={cl:aggregate_metrics(ext['per_class_metrics'][cl],ext['valid_pixels']) for cl in CLASSES}
    louisiana={cl:aggregate_metrics(val['per_class_metrics'][cl],sum(int(val['per_class_metrics'][CLASSES[0]][k]) for k in ('tp','fp','fn','tn'))) for cl in CLASSES}
    diff={cl:{'louisiana_iou':louisiana[cl]['iou'],'germany_iou':germany[cl]['iou'],
              'iou_delta_percentage_points':100*(germany[cl]['iou']-louisiana[cl]['iou']),
              'louisiana_recall':louisiana[cl]['recall'],
              'germany_recall':germany[cl]['recall'],
              'recall_delta_percentage_points':100*(germany[cl]['recall']-louisiana[cl]['recall'])}
          for cl in CLASSES}
    fr=germany['benchmark_flood_road']; fb=germany['benchmark_flood_building']
    observations=[
        {'finding':'flooded_road_low_sensitivity','evidence':{'recall':fr['recall'], 'false_negatives':fr['fn'], 'true_positives':fr['tp'],'ground_truth_positive':fr['support_positive']},'interpretation':'Few reference-positive flooded-road pixels were recovered. This is established by confusion counts.'},
        {'finding':'flooded_road_low_prediction_prevalence','evidence':{'predicted_positive':fr['predicted_positive'],'truth_positive':fr['support_positive'],'prediction_to_truth_ratio':fr['prediction_to_truth_positive_ratio']}, 'interpretation':'Predicted flooded-road positives are much fewer than reference positives. This does NOT identify the cause (threshold suppression, image distribution, labels, or model representation).'},
        {'finding':'flooded_building_recall_drop','evidence':{'louisiana_recall':louisiana['benchmark_flood_building']['recall'],'germany_recall':fb['recall']},'interpretation':'Flooded-building recall is lower in the external geography.'}
    ]
    return ({'stage':65,'created_utc':datetime.now(timezone.utc).isoformat(),
             'status':'COMPLETE_READ_ONLY_POST_TEST_DIAGNOSTIC',
             'no_new_germany_inference':True,'no_model_training':True,'no_threshold_optimization':True,
             'no_germany_manifest_or_image_access':True,
             'input_reports_sha256':{'step64':sha256(f64),'step60':sha256(f60)},
             'optional_per_source_file_status':per['status'],
             'germany':{'valid_pixels':ext['valid_pixels'],'sources':ext['germany_sources_analyzed'],
                        'tiles':ext['germany_tiles_processed'],'macro_iou':ext['macro_iou'],
                        'macro_iou_bootstrap_95ci':ext['source_bootstrap_percentile_95_ci_macro_iou'],
                        'classes':germany},
             'louisiana_reference':{'macro_iou':val['macro_iou'],'classes':louisiana},
             'cross_domain_comparison':diff,
             'macro_iou_delta_percentage_points':ext['delta_vs_louisiana_validation_pp'],
             'source_analysis':per,'observations':observations,
             'causal_explanations_not_identifiable_from_aggregate_confusion_counts':[
                 'Whether flood-priority thresholds suppress correct Germany predictions',
                 'Whether imagery intensity or resolution differences caused errors',
                 'Whether Germany labels have different conventions',
                 'Whether domain adaptation would improve performance'],
             'scientific_reporting_guardrails':[
                 'Germany has already been used as the one-time external test. Do not select or tune a model on Germany and still call it an untouched independent test.',
                 'Performance differences between Louisiana and Germany are descriptive and not paired or controlled.',
                 'Nonflood benchmark labels are not verified negatives.',
                 'Louisiana train/validation acquisition independence remains unverified.',
                 'Source-level bootstrap does not establish acquisition independence.',
                 'A new independently reserved test cohort is required for unbiased assessment of any revised method.'
             ]},sources)

def write_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    os.replace(tmp,path)

def fmt(p):return f'{100*p:.2f}%' if p is not None else 'N/A'

def md_report(data):
    lines=['# Step 65 — Read-only Germany external-domain failure analysis','',
           '**No Germany inference or retraining performed.** This report uses previously archived results only.','',
           f"- Germany macro IoU: **{fmt(data['germany']['macro_iou'])}**",
           f"- Louisiana validation macro IoU: **{fmt(data['louisiana_reference']['macro_iou'])}**",
           f"- Descriptive macro difference: **{data['macro_iou_delta_percentage_points']:+.2f} percentage points**",'',
           '| Class | Louisiana IoU | Germany IoU | Change (pp) | Germany recall | Germany predicted/ground-truth positives |',
           '|---|---:|---:|---:|---:|---:|']
    for cl in CLASSES:
        d=data['cross_domain_comparison'][cl];g=data['germany']['classes'][cl]
        lines.append(f"| {cl} | {fmt(d['louisiana_iou'])} | {fmt(d['germany_iou'])} | {d['iou_delta_percentage_points']:+.2f} | {fmt(g['recall'])} | {g['predicted_positive']:,} / {g['support_positive']:,} |")
    lines+=['', '## Source analysis', f"- Status: `{data['source_analysis']['status']}`",'']
    if data['source_analysis']['status']=='VERIFIED_AGAINST_STEP64':
        lines+=['| Class | Sources containing GT positives | Sources with zero true positives | Median per-source IoU |','|---|---:|---:|---:|']
        for cl in CLASSES:
            d=data['source_analysis']['source_level_diagnostics'][cl]
            lines.append(f"| {cl} | {d['sources_with_gt_positive']} | {d['sources_with_zero_tp_among_gt_positive']} | {fmt(d['median_source_iou_when_gt_positive'])} |")
    lines+=['','## Interpretation','',
            'The flooded-road channel exhibits the largest detection failure in Germany, especially low recall. Its predicted-positive count is substantially lower than the benchmark-positive count. These data establish what failed, not why.',
            '', 'The archived confusion counts do **not** identify whether the causes include policy thresholds, acquisition conditions, annotation variation, or model representation. Investigating these hypotheses must not lead to retuning on Germany while still calling Germany an independent test.',
            '', '## Scientific safeguards','']
    lines += ['- '+x for x in data['scientific_reporting_guardrails']]
    lines+=['','## Inputs','',f"- Step 64 SHA-256: `{data['input_reports_sha256']['step64']}`",
            f"- Step 60 SHA-256: `{data['input_reports_sha256']['step60']}`",'']
    return '\n'.join(lines)

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    f64,f60,ext,val=audit_inputs(args.root)
    print('PASS: archived Step64 and Step60 reports verified; Step64 Germany data already accessed in completed one-time evaluation.')
    path=args.root/'results'/'spacenet8_step64_germany_one_time'/'step64_per_source_counts.csv'
    print('Archived per-source CSV:', 'FOUND' if path.is_file() else 'NOT FOUND (optional)')
    if args.preflight:
        print('PREFLIGHT ONLY: no new results generated; no Germany images/manifests read.')
        return
    data,sources=build_report(args.root)
    out=args.out or (args.root/'results'/'spacenet8_step65_failure_analysis')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'step65_report.json',data)
    (out/'STEP65_REVIEW.md').write_text(md_report(data),encoding='utf-8')
    if sources:
        with (out/'step65_per_source_summary.csv').open('w',newline='',encoding='utf-8') as f:
            cols=['source_label','tiles','valid_pixels','class','gt_positive','predicted_positive','tp','fp','fn','iou','recall']
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
            for r in sources:
                for cl in CLASSES:
                    d=r[cl]
                    w.writerow({'source_label':r['source_label'],'tiles':r['tiles'],'valid_pixels':r['valid_pixels'],
                               'class':cl,**d})
    print('COMPLETE: Germany macro IoU:',fmt(data['germany']['macro_iou']))
    print('Flood road recall:',fmt(data['germany']['classes']['benchmark_flood_road']['recall']))
    print('Report:',out/'step65_report.json')
    print('NO inference, no image access, no tuning. Existing Step64 results remain unchanged.')

if __name__=='__main__':
    try:run()
    except Exception as e:
        print(f'STEP65 FAILED: {type(e).__name__}: {e}',flush=True)
        raise
