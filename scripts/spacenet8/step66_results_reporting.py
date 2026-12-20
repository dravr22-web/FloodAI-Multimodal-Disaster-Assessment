#!/usr/bin/env python3
"""Step 66: manuscript-ready, read-only results package from frozen Flood_AI reports.

NO training, NO inference, NO dataset reads, NO post-test tuning, NO approval gates.
Reads only existing report JSONs. Uses Step57 lock SHA256 to reject preliminary
Step54 reports (including misleading small engineering subsets).

Usage (Anaconda Prompt):
  conda activate flood_ai
  cd /d E:\\Flood_AI
  python step66_results_reporting.py --preflight
  python step66_results_reporting.py --create
  python step66_results_reporting.py --verify

Optional: --root E:\\Flood_AI --output E:\\Flood_AI\\results\\spacenet8_step66_results
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone

ORDER = ["benchmark_nonflood_building", "benchmark_flood_building", "benchmark_nonflood_road", "benchmark_flood_road"]
PRETTY = ["Benchmark non-flood building", "Benchmark flood building", "Benchmark non-flood road", "Benchmark flood road"]

def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20), b''):h.update(chunk)
    return h.hexdigest()

def load(path: Path):
    with path.open('r',encoding='utf-8') as f:return json.load(f)

def atomic(path:Path,data:str):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(data,encoding='utf-8')
    os.replace(temp,path)

def tojson(x):return json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n'

def pct(v):return f'{100*v:.2f}%'

def pp(v):return f'{v:+.2f} pp'

def roughly(x,y,tol=1e-9):return abs(float(x)-float(y)) <= tol

def check(condition,message):
    if not condition:raise ValueError(message)

def write_csv(path,fields,rows):
    import io
    f=io.StringIO(newline='')
    w=csv.DictWriter(f, fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(path,f.getvalue())

def root_paths(root:Path):
    res=root/'results'
    lock=res/'spacenet8_step57_candidate_lock'/'step57_candidate_lock.json'
    return {
        'lock':lock,
        'step54':res/'spacenet8_step54_paired_bootstrap'/'step54_report.json',
        'step56':res/'spacenet8_step56_status_aware'/'step56_report.json',
        'step60':res/'spacenet8_step60_numerical_overlap'/'step60_report.json',
        'step64':res/'spacenet8_step64_germany_one_time'/'step64_report.json',
        'step65':res/'spacenet8_step65_failure_analysis'/'step65_report.json',
        'step52':res/'spacenet8_step52_comparison'/'step52_report.json',
    }

def resolve(root:Path):
    paths=root_paths(root)
    for n in ('lock','step54','step56','step60','step64','step65'):
        check(paths[n].is_file(),f'Missing {n}: {paths[n]}. Do not substitute a subset/engineering report.')
    data={n:load(paths[n]) for n in ('lock','step54','step56','step60','step64','step65')}
    lk=data['lock']; provenance=lk['provenance']['sha256']
    check(digest(paths['step54']) == provenance['step54_report'], 'Step54 SHA mismatch. The FULL locked 1005-tile report is required (not 24-tile subset).')
    check(digest(paths['step56']) == provenance['step56_report'], 'Step56 SHA mismatch against Step57 candidate lock.')
    check(digest(paths['step60']) == data['step65']['input_reports_sha256']['step60'], 'Step60 does not match Step65 provenance.')
    check(digest(paths['step64']) == data['step65']['input_reports_sha256']['step64'], 'Step64 does not match Step65 provenance.')
    s54,s56,s60,s64,s65=(data[n] for n in ('step54','step56','step60','step64','step65'))
    check(s54['status']=='PAIRED_FULL_VALIDATION_COMPLETE' and s54['validation_tiles_processed']==1005,'Step54 must be complete full validation.')
    check(s64['status']=='COMPLETE_ONE_TIME_GERMANY_EXTERNAL_DOMAIN' and s64['germany_tiles_processed']==1272,'Step64 full one-time evaluation required.')
    check(s64['germany_based_tuning_performed'] is False and s64['training_performed'] is False,'Step64 indicates test-time tuning/training.')
    check(s65['no_new_germany_inference'] is True and s65['no_threshold_optimization'] is True,'Step65 must be read-only diagnostics.')
    check(s60['step57_validation_reproduced'] is True,'Step60 did not reproduce locked validation.')
    check(s64['checkpoint_sha256']==lk['model']['checkpoint_sha256'],'Germany model differs from locked checkpoint.')
    check(s64['policy']==lk['predictor']['rule'],'Germany prediction policy differs from lock.')
    for k,v in lk['predictor']['thresholds'].items():check(roughly(s64['thresholds'][k],v),'Germany threshold differs from locked protocol: '+k)
    check(roughly(s60['macro_iou'],lk['validation_evidence']['macro_iou_candidate_validation_only']),'Step60 macro IoU mismatch with lock.')
    check(roughly(s64['macro_iou'],s65['germany']['macro_iou']),'Step64 and Step65 disagree on Germany macro IoU.')
    check(roughly(s64['delta_vs_louisiana_validation_pp'],100*(s64['macro_iou']-s60['macro_iou'])),'Geographic macro delta inconsistent.')
    check(s56['selection_status']=='EXPLORATORY_VALIDATION_SELECTION_ONLY_NOT_FROZEN','Step56 selection provenance unexpected.')
    check(s56['best_exclusive_policy_on_same_validation']=='perclass_flood_priority','Candidate prediction policy mismatch.')
    check(roughly(s56['best_exclusive_macro_iou'],s60['macro_iou']),'Step56 and Step60 candidate score mismatch.')
    for k in ORDER:
        cm=s64['per_class_metrics'][k]
        check(cm['tp']+cm['fp']+cm['fn']+cm['tn']==s64['valid_pixels'],'Step64 per-class valid count mismatch: '+k)
        denom=cm['tp']+cm['fp']+cm['fn']
        check(roughly(cm['iou'],cm['tp']/denom if denom else 0),'Step64 class IoU arithmetic mismatch: '+k)
    optional52=None
    if paths['step52'].exists():
        try:
            optional52=load(paths['step52'])
        except Exception:optional52=None
    data['step52_optional']=optional52
    return paths,data

def construct(data):
    lk,s54,s56,s60,s64,s65=(data[n] for n in ('lock','step54','step56','step60','step64','step65'))
    la=s65['louisiana_reference'];de=s65['germany']
    class_rows=[]
    for k,name in zip(ORDER,PRETTY):
        l=la['classes'][k];g=de['classes'][k]
        class_rows.append({'class':name,'key':k,'louisiana_iou':l['iou'],'germany_iou':g['iou'],
            'delta_iou_pp':100*(g['iou']-l['iou']),'louisiana_dice':l['dice'],'germany_dice':g['dice'],
            'louisiana_precision':l['precision'],'germany_precision':g['precision'],
            'louisiana_recall':l['recall'],'germany_recall':g['recall'],
            'germany_tp':g['tp'],'germany_fp':g['fp'],'germany_fn':g['fn'],'germany_tn':g['tn'],
            'germany_reference_positives':g['support_positive'],'germany_predicted_positives':g['predicted_positive']})
    base=s54['point_estimates']['step48_bce'];improved=s54['point_estimates']['step51_balanced_dice'];boot=s54['paired_bootstrap_differences']
    comparison=[{'method':'Step48 pretrained Siamese Swin-T; BCE','evaluation':'Louisiana full validation; independent channels at 0.50','macro_iou':base['macro_iou'],'qualification':'Validation-selected checkpoint'},
        {'method':'Step51 same architecture; balanced BCE + soft Dice','evaluation':'Louisiana full validation; independent channels at 0.50','macro_iou':improved['macro_iou'],'qualification':'Validation-selected checkpoint; different loss'},
        {'method':'Step51 flood-priority, per-class thresholds','evaluation':'Louisiana full validation; validation-selected decision policy','macro_iou':s60['macro_iou'],'qualification':'Optimistically selected on same Louisiana validation'},
        {'method':'Step51 identical frozen flood-priority policy','evaluation':'Germany one-time external-domain benchmark','macro_iou':s64['macro_iou'],'qualification':'Germany not used for tuning; observational geographic comparison'}]
    policy_rows=[]
    for name,policy in s56['policies'].items():
        policy_rows.append({'policy':name,'macro_iou':policy['macro_iou'],'exclusive':policy.get('exclusive'),
            'building_overlap_pixels':policy.get('building_overlap_pixels'),
            'road_overlap_pixels':policy.get('road_overlap_pixels'),'selection':policy.get('selection')})
    source=s65.get('source_analysis',{}).get('source_level_diagnostics',{})
    source_rows=[]
    for k,name in zip(ORDER,PRETTY):
        if k in source:
            d=source[k]
            source_rows.append({'class':name,'sources_with_reference_positive':d['sources_with_gt_positive'],
                'sources_with_zero_true_positives':d['sources_with_zero_tp_among_gt_positive'],
                'sources_with_zero_predictions':d['sources_with_zero_predictions_among_gt_positive'],
                'median_source_iou_given_positive':d['median_source_iou_when_gt_positive']})
    return class_rows,comparison,policy_rows,source_rows,boot

def report_text(data,rows,comparison,policy_rows,source_rows,boot):
    s54,s60,s64,s65=(data[n] for n in ('step54','step60','step64','step65'))
    b=boot['macro_iou'];ci=s64['source_bootstrap_percentile_95_ci_macro_iou']
    lines=[
        '# Step 66 — Reproducible Results and Geographic Domain-Shift Report','',
        '**Scope:** Archived, completed experiments only. No new model inference, training, threshold optimization or Germany-data reads.','',
        '## Results overview','',
        f'- BCE pretrained baseline (Louisiana, fixed independent threshold 0.50): **{pct(comparison[0]["macro_iou"])}** macro IoU.',
        f'- Balanced BCE + soft Dice (Louisiana, fixed independent threshold 0.50): **{pct(comparison[1]["macro_iou"])}** macro IoU.',
        f'- Paired source-bootstrap difference at the predeclared 0.50 threshold: **{pp(b["delta_pp"])}**, percentile 95% CI **[{b["percentile_95_ci_delta_pp"][0]:+.2f}, {b["percentile_95_ci_delta_pp"][1]:+.2f}] percentage points**, {s54["bootstrap_source_resamples_valid"]:,} valid resamples of {s54["validation_sources_analyzed"]} geographic source units. This is conditional on source grouping and the Louisiana split.',
        f'- Validation-selected flood-priority postprocessing: **{pct(s60["macro_iou"])}** macro IoU, zero within building/road status-pair contradictions. **Not an independent validation estimate.**',
        f'- One-time frozen Germany benchmark external evaluation: **{pct(s64["macro_iou"])}** macro IoU, {s64["germany_tiles_processed"]:,} tiles and {s64["germany_sources_analyzed"]} sources.',
        f'- Germany source-bootstrap macro-IoU interval: **{pct(ci[0])}–{pct(ci[1])}**, {s64["source_bootstrap_resamples_valid"]:,} resamples; assumes sampled source units and does not prove acquisition independence.',
        f'- Germany minus Louisiana candidate macro IoU: **{pp(s64["delta_vs_louisiana_validation_pp"])}**, descriptive across differing geographies, not paired or causal.',
        '', '## Table 1. Completed model and decision-policy comparisons', '',
        '| Method | Evaluation | Macro IoU | Caveat |','|---|---|---:|---|']
    for x in comparison:lines.append(f'| {x["method"]} | {x["evaluation"]} | {pct(x["macro_iou"])} | {x["qualification"]} |')
    lines += ['','**Interpretation:** The Step48-versus-Step51 comparison changes the training loss, but uses separately selected checkpoints and is exploratory rather than a fully controlled multi-seed loss ablation. The Step51 model is not reselected on Germany.','',
      '## Table 2. Class-wise Louisiana validation and Germany external results','',
      '| Class | Louisiana IoU | Germany IoU | Change (pp) | Germany Dice | Germany Precision | Germany Recall |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["class"]} | {pct(r["louisiana_iou"])} | {pct(r["germany_iou"])} | {pp(r["delta_iou_pp"])} | {pct(r["germany_dice"])} | {pct(r["germany_precision"])} | {pct(r["germany_recall"])} |')
    lines += ['','## Table 3. Germany external-domain confusion counts','',
      '| Class | TP | FP | FN | TN | Reference-positive pixels | Predicted-positive pixels |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["class"]} | {r["germany_tp"]:,} | {r["germany_fp"]:,} | {r["germany_fn"]:,} | {r["germany_tn"]:,} | {r["germany_reference_positives"]:,} | {r["germany_predicted_positives"]:,} |')
    lines += ['','## Table 4. Existing Louisiana threshold/decision-rule comparisons (exploratory)','',
        '| Step56 policy | Macro IoU | Building within-pair overlap | Road within-pair overlap |','|---|---:|---:|---:|']
    for r in policy_rows:lines.append(f'| {r["policy"]} | {pct(r["macro_iou"])} | {r["building_overlap_pixels"]:,} | {r["road_overlap_pixels"]:,} |')
    lines+=['','All decision policies in Table 4 were evaluated on Louisiana validation. The best policy was selected using that validation data; Table 4 is not a set of independent test results.','',
        '## Table 5. External failure analysis by reference-positive source','',
        '| Class | Sources with GT positives | Sources with zero TP | Sources with zero predictions | Median source IoU |',
        '|---|---:|---:|---:|---:|']
    for r in source_rows:lines.append(f'| {r["class"]} | {r["sources_with_reference_positive"]} | {r["sources_with_zero_true_positives"]} | {r["sources_with_zero_predictions"]} | {pct(r["median_source_iou_given_positive"])} |')
    lines += ['','**Source-level medians** are unweighted and are not interchangeable with pixel-aggregated (micro) class IoU.','',
        '## Findings supported by existing evidence','',
        '- Performance declines strongly in the Germany geographic domain, especially for benchmark flooded road and flooded building classes.',
        '- The Germany flooded-road category exhibits extremely low recall and a low predicted-positive fraction relative to ground-truth positives.',
        '- Zero within-status-pair contradictions are confirmed for both geographies under the frozen flood-priority decision rule.',
        f'- Louisiana had {s60["cross_category_overlap"]["building_road_overlap_pixels"]:,} predicted building–road overlap pixels; Germany had {s64["cross_category_overlap"]["building_road_overlap_pixels"]:,}. Cross-category overlap is not prohibited by the frozen multilabel formulation.',
        '- Confusion counts alone cannot identify whether differences originate in sensor conditions, geographic appearance, label characteristics, decision thresholds, or representations. No causal root cause is established.',
        '', '## Boundaries on claims and missing experiments','',
        '- This is benchmark-defined segmentation, not verified causal flood-damage assessment or humanitarian priority ranking.',
        '- Benchmark non-flood labels include convention-mapped unknown status; do not call them verified negative observations.',
        '- Louisiana source partitions are geographically blocked, but independent satellite acquisitions are unverified.',
        '- The selected checkpoint and per-class policy used Louisiana validation; its 25.94% macro IoU is optimistically selected.',
        '- Germany was evaluated one time with the frozen checkpoint/thresholds, and should not be reused for model selection if subsequently reporting an independent test.',
        '- The loss comparison is exploratory (two separately selected checkpoints); a complete factorial ablation, repeated retraining, ablations of model components, and independent future-test validation have NOT been performed.',
        '- No cross-lingual text model, social-media encoder, multimodal fusion, risk prioritization, or humanitarian decision-system result is established by these SpaceNet8 four-class segmentation reports.',
        '- Do not report source-bootstrap intervals as independently acquisition-clustered uncertainty.',
        '', '## Implementation and audit provenance','',
        f'- Checkpoint SHA-256: `{s64["checkpoint_sha256"]}`; epoch {s64["checkpoint_epoch"]}.',
        f'- Frozen policy: `{s64["policy"]}`, thresholds in channel order `[0.90, 0.20, 0.80, 0.70]`, precision `{s64["amp"]}`.',
        f'- Germany manifest SHA-256: `{s64["germany_manifest_sha256"]}`.',
        f'- Model source digest: `{s64["protocol_evidence"]["architecture_code_sha256"]}`.',
        f'- Policy source digest: `{s64["protocol_evidence"]["policy_code_sha256"]}`.',
        '- Pinned full Step54 report SHA-256 is recorded in the package integrity manifest.',
        '', '## Suggested manuscript placement','',
        'Methods: locked splits, source-selection caveats, four-channel benchmark labeling, model/loss, fixed inference policy, no-Germany-tuning rule.',
        'Results: Tables 1–5 and Figures 1–3 (if generated); use “Louisiana validation” and “Germany external-domain benchmark” consistently.',
        'Discussion: geographic generalization failure and low flooded-road sensitivity; distinguish observed errors from hypothesized causes.',
        'Limitations: acquisition provenance, benchmark label semantics, validation selection, source-bootstrap assumptions, and unused modalities.',
        '', '## Experiment status','',
        '**COMPLETE:** Steps 48/51 checkpoint comparison; full fixed-threshold Step54 bootstrap; Step56 policy exploration; Step60 locked Louisiana numerical reproduction; Step64 one-time Germany test; Step65 read-only post-test diagnosis.',
        '**NOT COMPLETE:** separate model-component ablation series, independent acquisition-stratified evaluation, new external test of a revised method, operational end-to-end multimodal framework benchmark.',
        ''
    ]
    return '\n'.join(lines)

def plots(output,rows,comp):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return ['matplotlib or numpy unavailable; skipped charts (CSV and Markdown results remain complete).']
    labels=['Non-flood\nbuilding','Flood\nbuilding','Non-flood\nroad','Flood\nroad']
    x=np.arange(4);width=.36
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x-width/2,[100*r['louisiana_iou'] for r in rows],width,label='Louisiana validation')
    ax.bar(x+width/2,[100*r['germany_iou'] for r in rows],width,label='Germany external')
    ax.set_xticks(x,labels);ax.set_ylabel('IoU (%)');ax.set_title('Figure 1. Geographic comparison: IoU by benchmark class');ax.legend()
    fig.tight_layout();fig.savefig(output/'Figure1_Geographic_IoU.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x-width/2,[100*r['louisiana_recall'] for r in rows],width,label='Louisiana validation')
    ax.bar(x+width/2,[100*r['germany_recall'] for r in rows],width,label='Germany external')
    ax.set_xticks(x,labels);ax.set_ylabel('Recall (%)');ax.set_title('Figure 2. Geographic comparison: recall by benchmark class');ax.legend()
    fig.tight_layout();fig.savefig(output/'Figure2_Geographic_Recall.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    labs=['BCE (LA, 0.50)','BCE+Dice (LA, 0.50)','Flood priority (LA)','Frozen external (DE)']
    vals=[100*r['macro_iou'] for r in comp]
    rects=ax.bar(labs,vals)
    for rect,v in zip(rects,vals):ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+.3,f'{v:.2f}%',ha='center')
    ax.set_ylim(0,max(vals)*1.2);ax.set_ylabel('Macro IoU (%)');ax.set_title('Figure 3. Completed model and protocol results')
    fig.tight_layout();fig.savefig(output/'Figure3_Method_Comparison.png',dpi=220);plt.close(fig)
    return []

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--create',action='store_true')
    group.add_argument('--verify',action='store_true')
    p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    root=args.root;out=args.output or root/'results'/'spacenet8_step66_results'
    if args.verify:
        mpath=out/'step66_integrity.json';check(mpath.exists(),'Integrity manifest missing. Run --create first.')
        manifest=load(mpath)
        for n,sha in manifest['outputs_sha256'].items():
            path=out/n
            check(path.is_file() and digest(path)==sha,'Output missing or modified: '+n)
        sourcepaths=manifest['inputs']
        for n,rec in sourcepaths.items():
            q=Path(rec['path']);check(q.is_file() and digest(q)==rec['sha256'],'Input file modified: '+n)
        print('PASS: Step66 outputs and all input evidence unchanged.');return
    paths,data=resolve(root)
    print('PASS: full locked Step54, Step56, Step60, Step64, Step65 and Step57 lock verified.')
    print('PASS: Germany was evaluated once with frozen checkpoint; no Germany tuning reported.')
    print('Louisiana validation macro IoU: %.4f%%; Germany external macro IoU: %.4f%%.' % (100*data['step60']['macro_iou'],100*data['step64']['macro_iou']))
    if args.preflight:return
    check(not out.exists() or not (out/'step66_integrity.json').exists(),'Existing immutable Step66 package detected: '+str(out)+'; use --verify, do not overwrite.')
    out.mkdir(parents=True,exist_ok=True)
    rows,comp,policies,sources,boot=construct(data)
    write_csv(out/'Table1_Completed_Methods.csv',['method','evaluation','macro_iou','qualification'],comp)
    write_csv(out/'Table2_Classwise_Geographic_Comparison.csv',list(rows[0]),rows)
    write_csv(out/'Table3_Exploratory_Validation_Policies.csv',list(policies[0]),policies)
    if sources:write_csv(out/'Table4_Source_Level_Failures.csv',list(sources[0]),sources)
    err=plots(out,rows,comp)
    atomic(out/'STEP66_RESULTS_FOR_MANUSCRIPT.md',report_text(data,rows,comp,policies,sources,boot))
    summary={
        'stage':66,'status':'READ_ONLY_REPORTING_PACKAGE_CREATED','created_utc':datetime.now(timezone.utc).isoformat(),
        'training_performed':False,'inference_performed':False,'germany_images_or_manifest_read':False,'threshold_tuning_performed':False,
        'louisiana_macro_iou_fixed050_baseline':comp[0]['macro_iou'],
        'louisiana_macro_iou_fixed050_balanced_dice':comp[1]['macro_iou'],
        'paired_delta_pp':boot['macro_iou']['delta_pp'],
        'paired_delta_95ci_pp':boot['macro_iou']['percentile_95_ci_delta_pp'],
        'louisiana_macro_iou_validation_selected_policy':data['step60']['macro_iou'],
        'germany_macro_iou_frozen_external':data['step64']['macro_iou'],
        'germany_macro_iou_95ci':data['step64']['source_bootstrap_percentile_95_ci_macro_iou'],
        'delta_germany_minus_louisiana_pp':data['step64']['delta_vs_louisiana_validation_pp'],
        'germany_flood_road_recall':data['step64']['per_class_metrics']['benchmark_flood_road']['recall'],
        'publication_claim_constraints':['No verified negative non-flood labels','No verified Louisiana acquisition independence','Selection bias on Louisiana validation','No tuning on Germany','No demonstrated cross-lingual/multimodal humanitarian priority model'],
        'source_report_sha256':{n:digest(paths[n]) for n in ('lock','step54','step56','step60','step64','step65')},
        'figure_warnings':err,
    }
    atomic(out/'step66_report.json',tojson(summary))
    files=[q for q in out.iterdir() if q.is_file() and q.name!='step66_integrity.json']
    integ={'stage':66,'input_note':'Step54 must be full locked report, not 24-tile engineering subset',
        'inputs':{n:{'path':str(paths[n]),'sha256':digest(paths[n])} for n in ('lock','step54','step56','step60','step64','step65')},
        'outputs_sha256':{q.name:digest(q) for q in sorted(files)}}
    atomic(out/'step66_integrity.json',tojson(integ))
    print('CREATED:',out)
    for q in sorted(out.iterdir()):print(' ',q.name)
    if err:print('WARNING:',err[0])
    print('Next: python step66_results_reporting.py --verify')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        raise SystemExit('STEP66 FAILED: '+str(exc))
