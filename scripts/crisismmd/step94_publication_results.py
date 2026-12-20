#!/usr/bin/env python3
"""Step 94: read-only manuscript-ready analysis of frozen Step93 results.

No model inference, tuning, label changes, or exclusions. Input: Step93 JSON.
Example (Windows): python step94_publication_results.py --analyze
"""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, math, os, sys
from pathlib import Path

LABELS = [
    'affected_individuals', 'infrastructure_and_utility_damage',
    'injured_or_dead_people', 'missing_or_found_people', 'not_humanitarian',
    'other_relevant_information', 'rescue_volunteering_or_donation_effort',
    'vehicle_damage'
]
LABEL_SHORT = ['Affected', 'Infrastructure', 'Injured/dead', 'Missing/found',
               'Not humanitarian', 'Other information', 'Rescue/donations', 'Vehicle damage']
MODELS = ['text', 'image', 'fusion']
OUTPUT_FILES = ['step94_model_comparison.csv', 'step94_per_class.csv',
                'step94_sensitivity.csv', 'step94_paired_correctness.csv',
                'step94_bootstrap_intervals.csv', 'step94_report.json',
                'STEP94_MANUSCRIPT_RESULTS.md']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, fieldnames, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def check_report(d):
    if d.get('stage') != 93 or d.get('status') != 'ONE_TIME_FROZEN_SRILANKA_TEST_EVALUATION_COMPLETE':
        raise ValueError('Expected completed Step93 one-time test report')
    if d.get('test_n') != 1022 or d.get('primary_model') != 'fusion':
        raise ValueError('Frozen test cohort or primary model mismatch')
    protocol = d.get('primary_protocol', '')
    if '0.75' not in protocol or '0.25' not in protocol or '1022' not in protocol:
        raise ValueError('Frozen primary protocol not confirmed')
    if d.get('test_tuning_performed') is not False or d.get('train_performed') is not False:
        raise ValueError('Unexpected tuning/training in source report')
    for name in MODELS:
        r = d['results'][name]
        mat = r['confusion_matrix']
        if len(mat) != 8 or any(len(row) != 8 for row in mat):
            raise ValueError(f'{name}: confusion matrix not 8x8')
        n = sum(sum(int(v) for v in row) for row in mat)
        if n != 1022 or r['n'] != n:
            raise ValueError(f'{name}: confusion matrix count mismatch')
        a = sum(mat[i][i] for i in range(8)) / n
        if abs(a - r['accuracy']) > 1e-10:
            raise ValueError(f'{name}: accuracy not consistent with confusion matrix')
        pc = r['per_class']
        if [x['label'] for x in pc] != LABELS:
            raise ValueError(f'{name}: class order mismatch')
        for i, x in enumerate(pc):
            if x['support'] != sum(mat[i]):
                raise ValueError(f'{name}: per-class support mismatch: {i}')
            tp = mat[i][i]; actual = sum(mat[i]); predicted = sum(row[i] for row in mat)
            p = tp / predicted if predicted else 0.0
            recall = tp / actual if actual else 0.0
            f1 = 2*p*recall/(p+recall) if p+recall else 0.0
            if max(abs(x['precision'] - p), abs(x['recall'] - recall), abs(x['f1'] - f1)) > 1e-9:
                raise ValueError(f'{name}: per-class metrics inconsistent: {i}')
        mf1 = sum(x['f1'] for x in pc)/8
        if abs(mf1-r['macro_f1']) > 1e-10:
            raise ValueError(f'{name}: macro-F1 mismatch')
    for model, cohorts in d['predeclared_candidate_sensitivities'].items():
        for k, subset in cohorts.items():
            if subset['n'] not in (1010, 1018):
                raise ValueError(f'{model} {k}: unexpected subset size')
            if sum(map(sum,subset['confusion_matrix'])) != subset['n']:
                raise ValueError(f'{model} {k}: invalid cohort matrix')
    for model, v in d['bootstrap'].items():
        lo, hi = v['macro_f1_95_interval']
        if not (0 <= lo <= d['results'][model]['macro_f1'] <= hi <= 1):
            raise ValueError(f'{model}: invalid bootstrap interval')
    paired = d['paired_correctness']
    for k in ('fusion_vs_text','fusion_vs_image'):
        a = int(paired[k]['fusion_correct_baseline_wrong'])
        b = int(paired[k]['fusion_wrong_baseline_correct'])
        base = k.split('_vs_')[1]
        observed = (d['results']['fusion']['accuracy']-d['results'][base]['accuracy'])*1022
        if abs(observed-(a-b))>1e-7:
            raise ValueError(f'{k}: paired discordances disagree with accuracy')


def mcnemar_exact(a: int, b: int):
    """Exact two-sided binomial McNemar p-value via log-sum-exp, no scipy needed."""
    n = a+b
    if n == 0: return 1.0
    k = min(a,b)
    logs = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*math.log(2) for i in range(k+1)]
    mx = max(logs)
    return min(1.0, 2*math.exp(mx)*sum(math.exp(v-mx) for v in logs))


def get_plotter():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'figure.dpi':120,'savefig.dpi':240})
    return plt


def figure_bar(d, output):
    plt=get_plotter(); fig,ax=plt.subplots(figsize=(8.2,4.7))
    xx=list(range(3)); wid=.36
    acc=[d['results'][m]['accuracy']*100 for m in MODELS]
    f1=[d['results'][m]['macro_f1']*100 for m in MODELS]
    a=ax.bar([x-wid/2 for x in xx],acc,width=wid,label='Accuracy')
    b=ax.bar([x+wid/2 for x in xx],f1,width=wid,label='Macro-F1')
    ax.set_xticks(xx,['XLM-R text','Swin-T image','Late fusion']);ax.set_ylabel('Score (%)')
    ax.set_ylim(0,91); ax.set_title('Sri Lanka: frozen-model performance (n=1,022)'); ax.legend(frameon=False)
    for bar in list(a)+list(b):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.8,f'{bar.get_height():.1f}',ha='center',fontsize=9)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(output);plt.close(fig)


def figure_matrix(d, model, output):
    plt=get_plotter(); import numpy as np
    m=np.asarray(d['results'][model]['confusion_matrix'],dtype=int)
    fig,ax=plt.subplots(figsize=(9,7.2));im=ax.imshow(m,cmap='Blues',aspect='auto')
    for i in range(8):
        for j in range(8):
            val=int(m[i,j]);ax.text(j,i,str(val),ha='center',va='center',fontsize=8,
                                       color='white' if val>m.max()*.55 else 'black')
    ax.set_xticks(range(8),LABEL_SHORT,rotation=45,ha='right')
    ax.set_yticks(range(8),LABEL_SHORT)
    ax.set_ylabel('True class');ax.set_xlabel('Predicted class')
    ax.set_title(f'Sri Lanka {model} — confusion matrix (n=1,022)')
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label='Number of records')
    fig.tight_layout();fig.savefig(output,bbox_inches='tight');plt.close(fig)


def figure_classes(d, output):
    plt=get_plotter(); import numpy as np
    fig,ax=plt.subplots(figsize=(10.7,6.4));y=np.arange(8);w=.25
    for j,model in enumerate(MODELS):
        v=[x['f1']*100 for x in d['results'][model]['per_class']]
        ax.barh(y+(j-1)*w,v,height=w,label=model.title())
    ax.set_yticks(y,LABEL_SHORT);ax.invert_yaxis();ax.set_xlim(0,100)
    ax.set_xlabel('F1 score (%)');ax.set_title('Per-class performance on Sri Lanka')
    ax.legend(frameon=False,ncol=3);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(output,bbox_inches='tight');plt.close(fig)


def figure_reliability(d, output):
    plt=get_plotter();fig,ax=plt.subplots(figsize=(6.8,6.6))
    ax.plot([0,1],[0,1],linestyle='--',color='gray',label='Ideal calibration')
    for model in MODELS:
        bins=[x for x in d['results'][model]['confidence_bins'] if x['n'] and x['confidence'] is not None]
        ax.plot([x['confidence'] for x in bins],[x['accuracy'] for x in bins],'-o',markersize=4,label=model.title())
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel('Mean confidence');ax.set_ylabel('Observed accuracy')
    ax.set_title('Reliability diagram (10 fixed confidence bins)')
    ax.legend(frameon=False,loc='upper left');fig.tight_layout();fig.savefig(output);plt.close(fig)


def figure_sensitivity(d, output):
    plt=get_plotter();fig,ax=plt.subplots(figsize=(8.4,4.6))
    cohorts=[('Full cohort',d['results']['fusion']),
             ('No literal flags',d['predeclared_candidate_sensitivities']['fusion']['unflagged_literal']),
             ('No candidate flags',d['predeclared_candidate_sensitivities']['fusion']['unflagged_any_candidate'])]
    yy=[v['macro_f1']*100 for _,v in cohorts]
    bars=ax.bar([c[0] for c in cohorts],yy)
    for bar,(_,v) in zip(bars,cohorts):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.4,f"{v['macro_f1']*100:.2f}%  (n={v['n']})",ha='center')
    ax.set_ylim(0,55);ax.set_ylabel('Macro-F1 (%)')
    ax.set_title('Predeclared contamination-flag sensitivity — fusion')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(output);plt.close(fig)


def figure_dev(d, dev, output):
    plt=get_plotter();fig,ax=plt.subplots(figsize=(8.5,4.6))
    labels=['Development OOF','Sri Lanka test'];xx=[0,1];wd=.23
    for ix, model in enumerate(MODELS):
        vals=[dev[model]['macro_f1']*100,d['results'][model]['macro_f1']*100]
        bars=ax.bar([x+(ix-1)*wd for x in xx],vals,width=wd,label=model.title())
        for b in bars:ax.text(b.get_x()+b.get_width()/2,b.get_height()+.7,f'{b.get_height():.1f}',ha='center',fontsize=8)
    ax.set_xticks(xx,labels);ax.set_ylim(0,57);ax.set_ylabel('Macro-F1 (%)')
    ax.set_title('Descriptive development versus target-event comparison')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(output);plt.close(fig)


def development_from_step83(path):
    if not path.exists():return None
    raw=json.loads(path.read_text(encoding='utf-8'))
    # Handle common nested Step83 report layouts without inventing fallback values.
    def find(obj, depth=0):
        if depth>6 or not isinstance(obj,dict):return None
        if all(k in obj and isinstance(obj[k],dict) and 'macro_f1' in obj[k] for k in MODELS):return obj
        for key,value in obj.items():
            found=find(value,depth+1)
            if found:return found
        return None
    return find(raw)


def run(report_path, output, step83, make_figures=True):
    d=json.loads(report_path.read_text(encoding='utf-8'))
    check_report(d)
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; pc=[]; sens=[]; pair=[]; boot=[]
    for model in MODELS:
        a=d['results'][model]
        rows.append({'model':model,'n':a['n'],'accuracy':a['accuracy'],
                     'macro_precision':a['macro_precision'],'macro_recall':a['macro_recall'],
                     'macro_f1':a['macro_f1'],'weighted_f1':a['weighted_f1'],
                     'ece_10_bins':a['ece_10_bins'],'nll':a['nll'],
                     'brier_multiclass':a['brier_multiclass'],'mean_confidence':a['mean_confidence']})
        for c in a['per_class']:
            pc.append({'model':model,**c})
        for key, sub in d['predeclared_candidate_sensitivities'][model].items():
            sens.append({'model':model,'cohort':key,'n':sub['n'],'accuracy':sub['accuracy'],
                         'macro_f1':sub['macro_f1'],'ece_10_bins':sub['ece_10_bins'],
                         'nll':sub['nll'],'brier_multiclass':sub['brier_multiclass']})
        lo,hi=d['bootstrap'][model]['macro_f1_95_interval']
        boot.append({'model':model,'macro_f1':a['macro_f1'],'lower_95':lo,'upper_95':hi,
                     'scope':'Within-Sri-Lanka event row bootstrap (descriptive)'})
    for baseline in ['text','image']:
        x=d['paired_correctness'][f'fusion_vs_{baseline}']
        a=x['fusion_correct_baseline_wrong'];b=x['fusion_wrong_baseline_correct']
        pair.append({'comparison':f'fusion_vs_{baseline}','fusion_correct_baseline_wrong':a,
                     'fusion_wrong_baseline_correct':b,'discordant_total':a+b,
                     'net_correct':a-b,'accuracy_difference_pp':100*(a-b)/1022,
                     'mcnemar_exact_p_two_sided':mcnemar_exact(a,b),
                     'caution':'Exploratory paired test within one nonblind target event; no across-event inference'})
    write_csv(output/'step94_model_comparison.csv', list(rows[0]),rows)
    write_csv(output/'step94_per_class.csv', list(pc[0]),pc)
    write_csv(output/'step94_sensitivity.csv',list(sens[0]),sens)
    write_csv(output/'step94_paired_correctness.csv',list(pair[0]),pair)
    write_csv(output/'step94_bootstrap_intervals.csv',list(boot[0]),boot)
    dev=development_from_step83(step83) if step83 else None
    plot_names=[]
    if make_figures:
        figures=[('Picture1.png',lambda path:figure_bar(d,path)),
                 ('Picture2.png',lambda path:figure_classes(d,path)),
                 ('Picture3.png',lambda path:figure_matrix(d,'fusion',path)),
                 ('Picture4.png',lambda path:figure_matrix(d,'text',path)),
                 ('Picture5.png',lambda path:figure_matrix(d,'image',path)),
                 ('Picture6.png',lambda path:figure_reliability(d,path)),
                 ('Picture7.png',lambda path:figure_sensitivity(d,path))]
        if dev: figures.append(('Picture8.png',lambda path:figure_dev(d,dev,path)))
        for name,gen in figures:
            gen(output/name);plot_names.append(name)
    diff = d['results']['fusion']['macro_f1']-d['results']['text']['macro_f1']
    notes = ['The Sri Lanka set is one disaster event; variation across disaster events is not quantified.',
             'Original publisher annotations were historically visible, so evaluation is not strictly blind.',
             'Twelve records were flagged as potential overlaps; four have literal-match flags; human adjudication unresolved.',
             'The full n=1,022 cohort is primary. Flagged-cohort analyses are descriptive, not replacements.',
             'Two classes have zero fusion F1 (missing/found people and vehicle damage).',
             'The not_humanitarian class dominates (722/1,022); overall accuracy can mask rare-class failure.',
             'Only uncalibrated fixed 75:25 probability fusion was tested; not trainable attention fusion, cross-lingual transfer, or humanitarian ranking.',
             'Paired McNemar tests are descriptive within one historically nonblind event; single-event significance is not across-event evidence.',
             'Within-event bootstrap confidence intervals do not estimate across-disaster uncertainty.']
    rep={'stage':94,'status':'PUBLICATION_RESULTS_READ_ONLY_COMPLETE',
         'generated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
         'step93_report_sha256':sha256(report_path),
         'step83_report_sha256':sha256(step83) if dev else None,
         'test_n':1022,'primary_model':'fusion',
         'primary_fusion_rule':'p = 0.75 * p_text + 0.25 * p_image',
         'model_comparison':rows,'paired_comparisons':pair,
         'development_comparison_available':bool(dev),
         'sensitivity':sens,'bootstrap':boot,'figures':plot_names,
         'fusion_macro_f1_minus_text':diff,
         'training_performed':False,'model_inference_performed':False,
         'new_test_tuning_performed':False,'limitations':notes}
    (output/'step94_report.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    fmt=lambda x:f'{x:.4f}'
    markdown=[
        '# Step 94 — Frozen Sri Lanka Test: manuscript-ready results',
        '', '## Study design and validity',
        'Frozen XLM-RoBERTa text and Swin-Tiny image encoders were evaluated on the complete 1,022-instance Sri Lanka flood event using uncalibrated probability-level fusion (0.75 text, 0.25 image). The full test set was retained; the analysis does not retrain or retune either model.',
        '', '## Overall results',
        '', '| Model | n | Accuracy | Macro-F1 | Weighted-F1 | ECE (10-bin) | NLL | Multiclass Brier |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for r in rows: markdown.append(f"| {r['model']} | {r['n']} | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} | {fmt(r['weighted_f1'])} | {fmt(r['ece_10_bins'])} | {fmt(r['nll'])} | {fmt(r['brier_multiclass'])} |")
    markdown += ['', f"Fusion achieved {d['results']['fusion']['accuracy']*100:.2f}% accuracy and {d['results']['fusion']['macro_f1']*100:.2f}% macro-F1. The fusion-to-text macro-F1 difference was {100*diff:.2f} percentage points. The confusion matrix yields {sum(d['results']['fusion']['confusion_matrix'][i][i] for i in range(8))} correct predictions among 1,022 examples.",
                 '', '## Fusion per-class results','', '| Class | Support | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|']
    for c in d['results']['fusion']['per_class']:
        markdown.append(f"| {c['label'].replace('_',' ')} | {c['support']} | {fmt(c['precision'])} | {fmt(c['recall'])} | {fmt(c['f1'])} |")
    markdown += ['', '## Paired prediction analysis', '', '| Comparison | Fusion corrected | Fusion harmed | Net corrected | Exact McNemar p |', '|---|---:|---:|---:|---:|']
    for r in pair: markdown.append(f"| {r['comparison']} | {r['fusion_correct_baseline_wrong']} | {r['fusion_wrong_baseline_correct']} | {r['net_correct']} | {r['mcnemar_exact_p_two_sided']:.6g} |")
    markdown += ['', 'These paired tests compare fixed predictions on the same records; they do not prove generalization across disaster events.',
                 '', '## Descriptive sensitivity to candidate duplicates', '',
                 '| Model | Subset | n | Accuracy | Macro-F1 |', '|---|---|---:|---:|---:|']
    for r in sens:markdown.append(f"| {r['model']} | {r['cohort']} | {r['n']} | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} |")
    markdown += ['', '## Within-event bootstrap intervals','', '| Model | Macro-F1 | Descriptive 95% CI |', '|---|---:|---:|']
    for b in boot:markdown.append(f"| {b['model']} | {fmt(b['macro_f1'])} | [{fmt(b['lower_95'])}, {fmt(b['upper_95'])}] |")
    if dev:
        markdown += ['', '## Descriptive development-to-target comparison','',
                     '| Model | Development OOF macro-F1 | Sri Lanka macro-F1 |', '|---|---:|---:|']
        for m in MODELS:
            markdown.append(f"| {m} | {fmt(dev[m]['macro_f1'])} | {fmt(d['results'][m]['macro_f1'])} |")
        markdown += ['', 'Development OOF and Sri Lanka have different event/class compositions; this is not a like-for-like measure of changes in generalization.']
    else:
        markdown += ['', '## Development comparison', 'Step83 report was not available; no development scores were guessed or inserted.']
    markdown += ['', '## Figure files','']
    for i,name in enumerate(plot_names):markdown.append(f'- {name}: {"Model accuracy and macro-F1" if i==0 else "Per-class F1" if i==1 else "Confusion matrix" if i in [2,3,4] else "Calibration reliability" if i==5 else "Sensitivity cohorts" if i==6 else "Development-to-test descriptive comparison"}')
    markdown += ['', '## Reporting limitations','']+[f'- {s}' for s in notes]
    (output/'STEP94_MANUSCRIPT_RESULTS.md').write_text('\n'.join(markdown)+'\n',encoding='utf-8')
    manifest={'stage':94,'source_step93_sha256':sha256(report_path),'files_sha256':{p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!='step94_integrity.json'}}
    (output/'step94_integrity.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Step94 complete:',output)
    print('Model accuracy / macro-F1:',[(x['model'],round(x['accuracy'],5),round(x['macro_f1'],5)) for x in rows])
    print('Paired McNemar exact p:',[(x['comparison'],x['mcnemar_exact_p_two_sided']) for x in pair])
    print('Figures generated:', len(plot_names))


def verify(output):
    p=output/'step94_integrity.json'
    manifest=json.loads(p.read_text(encoding='utf-8'))
    for name,expected in manifest['files_sha256'].items():
        f=output/name
        if not f.exists() or sha256(f)!=expected:
            raise RuntimeError(f'Integrity mismatch: {f}')
    print('PASS: Step94 results and figure hashes match integrity manifest')


def self_test():
    assert abs(mcnemar_exact(17,5)-0.01690053939819336)<1e-10
    assert mcnemar_exact(0,0)==1
    assert mcnemar_exact(1,1)==1
    assert abs(mcnemar_exact(2,0)-.5)<1e-12
    print('PASS: Exact McNemar tests and edge cases')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    for arg in ('--self-test','--preflight','--analyze','--verify'):mode.add_argument(arg,action='store_true')
    ap.add_argument('--root',type=Path,default=Path(os.environ.get('FLOOD_AI_ROOT',r'E:\Flood_AI' if os.name=='nt' else '.')))
    ap.add_argument('--report',type=Path,default=None,help='Override Step93 report path')
    ap.add_argument('--step83',type=Path,default=None,help='Optional development OOF Step83 report')
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--no-figures',action='store_true',help='CSV + markdown only')
    a=ap.parse_args()
    if a.self_test:return self_test()
    report=a.report or a.root/'results/step93_crisismmd_srilanka_one_time_evaluation/step93_report.json'
    step83=a.step83 or a.root/'results/step83_crisismmd_matched_oof/step83_report.json'
    out=a.out or a.root/'results/step94_crisismmd_publication_results'
    if a.verify:return verify(out)
    if not report.is_file():raise FileNotFoundError(f'Step93 report missing: {report}')
    d=json.loads(report.read_text(encoding='utf-8'));check_report(d)
    if a.preflight:
        print('PASS Step93 report, frozen protocol, 3 confusion matrices, all per-class metrics and paired counts')
        print('Step83 available:',step83.is_file())
        print('Matplotlib required for figures; --no-figures to skip.')
        return
    run(report,out,step83 if step83.is_file() else None,not a.no_figures)
    verify(out)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'STEP94 ERROR: {type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(1)
