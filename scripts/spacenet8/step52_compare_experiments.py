#!/usr/bin/env python3
"""Step 52: read-only comparison of FULL Step48 and FULL Step51 experiments.

Requires both completed reports. Never reads NPZ images, any German data,
model checkpoint tensors, or validation data. Metrics are provisional Louisiana
validation estimates, not independent held-out test results.

Usage:
 python step52_compare_experiments.py
 python step52_compare_experiments.py --root E:\\Flood_AI\\results
"""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
from datetime import datetime, timezone

CLASSES=['benchmark_nonflood_building','benchmark_flood_building',
         'benchmark_nonflood_road','benchmark_flood_road']
LABELS=['Nonflood building','Flood building','Nonflood road','Flood road']
ROOT=Path(r'E:\Flood_AI\results')

def readj(path):
    with path.open('r',encoding='utf-8') as f: return json.load(f)

def writej(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')

def fail(errors,msg):
    errors.append(msg)

def best_epoch(j,loss_key):
    return min(j['history'],key=lambda x:float(x[loss_key]))

def met(row,klass,k):
    return float(row['validation_class_metrics'][klass][k])

def safe_pct(x): return f'{100*x:.2f}%'

def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--baseline-report',type=Path,default=None)
    ap.add_argument('--improved-report',type=Path,default=None)
    ap.add_argument('--output-dir',type=Path,default=None)
    args=ap.parse_args(argv)
    baseline_path=args.baseline_report or args.root/'spacenet8_step48_full'/'step48_report.json'
    improved_path=args.improved_report or args.root/'spacenet8_step51_balanced_dice'/'step51_report.json'
    output=args.output_dir or args.root/'spacenet8_step52_comparison'
    output.mkdir(parents=True,exist_ok=True)
    result={'stage':52,'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'status':'BLOCKED','accessed_external_test':False,
            'mode':'READ_ONLY_REPORT_COMPARISON','errors':[], 'warnings':[
            'Louisiana validation is geographically blocked, but acquisition independence is unresolved.',
            'Benchmark nonflood labels are conventional, not independently verified negatives.',
            'All Step48/Step51 metrics are provisional validation metrics; no external-domain result.'],
            'input_paths':{'baseline':str(baseline_path),'improved':str(improved_path)}}
    errors=result['errors']
    if not baseline_path.is_file(): fail(errors,f'Missing baseline report: {baseline_path}')
    if not improved_path.is_file(): fail(errors,f'Missing full improved report: {improved_path}. First run full Step51 training.')
    if not errors:
        a,b=readj(baseline_path),readj(improved_path)
        result['input_sha256']={'baseline':sha_file(baseline_path),'improved':sha_file(improved_path)}
        if a.get('status')!='PASS_EXPLORATORY_ONLY': fail(errors,'Step48 baseline must have status PASS_EXPLORATORY_ONLY')
        if b.get('status')!='PASS_EXPLORATORY_ONLY': fail(errors,'Step51 must be completed with status PASS_EXPLORATORY_ONLY, not an in-progress/preflight/test report')
        if a.get('external_test_loaded') is not False or b.get('external_test_loaded') is not False:
            fail(errors,'External test access flag must explicitly be false for both experiments')
        if a.get('train_tiles_used')!=2676 or b.get('train_tiles_used')!=2676 or a.get('validation_tiles_used')!=1005 or b.get('validation_tiles_used')!=1005:
            fail(errors,'Both experiments must use ALL 2676 train and ALL 1005 validation tiles')
        if a.get('training_subset_limited') is not False or b.get('training_subset_limited') is not False or a.get('validation_subset_limited') is not False or b.get('validation_subset_limited') is not False:
            fail(errors,'Subset experiment cannot be compared as full experiment')
        if a.get('lock_hashes')!=b.get('lock_hashes'):
            fail(errors,'Step47 locked train/validation SHA-256 hashes differ')
        for name,j,key in [('Step48',a,'validation_bce'),('Step51',b,'validation_combined_loss')]:
            if not j.get('history'): fail(errors,f'{name} has no recorded epochs')
            else:
                for row in j['history']:
                    if key not in row or 'validation_class_metrics' not in row or any(k not in row['validation_class_metrics'] for k in CLASSES):
                        fail(errors,f'{name}: missing metric in epoch {row.get("epoch")}'); break
        if not errors:
            aa=best_epoch(a,'validation_bce')
            bb=best_epoch(b,'validation_combined_loss')
            # Different losses deliberately cannot be numerically compared.
            out_rows=[]
            for klass,label in zip(CLASSES,LABELS):
                row={'class':label,
                     'baseline_iou':met(aa,klass,'iou'),
                     'improved_iou':met(bb,klass,'iou'),
                     'delta_iou_pp':100*(met(bb,klass,'iou')-met(aa,klass,'iou')),
                     'baseline_dice':met(aa,klass,'dice'),
                     'improved_dice':met(bb,klass,'dice'),
                     'delta_dice_pp':100*(met(bb,klass,'dice')-met(aa,klass,'dice'))}
                for experiment,entry in [('baseline',aa),('improved',bb)]:
                    for v in ('tp','fp','fn'):
                        row[f'{experiment}_{v}']=int(entry['validation_class_metrics'][klass][v])
                    p=row[f'{experiment}_tp']; q=row[f'{experiment}_fp']; r=row[f'{experiment}_fn']
                    row[f'{experiment}_precision']=p/(p+q) if p+q else 0.
                    row[f'{experiment}_recall']=p/(p+r) if p+r else 0.
                out_rows.append(row)
            result.update(status='COMPLETE_EXPLORATORY_COMPARISON',
                baseline={'best_epoch_by_own_validation_loss':int(aa['epoch']),
                          'best_val_bce':float(aa['validation_bce']),
                          'macro_iou_at_fixed_0_5':float(aa['validation_macro_iou']),
                          'completed_epochs':len(a['history'])},
                improved={'best_epoch_by_own_validation_loss':int(bb['epoch']),
                          'best_val_combined_loss':float(bb['validation_combined_loss']),
                          'macro_iou_at_fixed_0_5':float(bb['validation_macro_iou']),
                          'completed_epochs':len(b['history'])},
                comparison={'fixed_probability_threshold':0.5,
                            'baseline_macro_iou':sum(r['baseline_iou'] for r in out_rows)/4,
                            'improved_macro_iou':sum(r['improved_iou'] for r in out_rows)/4,
                            'delta_macro_iou_percentage_points':sum(r['delta_iou_pp'] for r in out_rows)/4},
                per_class=out_rows,
                interpretation='Both checkpoints selected by their own Louisiana validation losses; comparison is exploratory and validation-selected. Loss magnitudes are not comparable because losses differ. No Germany access. Threshold calibration of improved model requires separate full-validation sweep.')
            with (output/'step52_class_comparison.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(out_rows[0]));writer.writeheader();writer.writerows(out_rows)
            md=['# Step 52 — Exploratory Siamese Swin-T loss comparison','',
               'Both checkpoints were selected using their respective Louisiana validation losses. **Not independent test performance.**','',
               '| Class | Baseline IoU | Weighted BCE + Dice IoU | Difference (pp) |',
               '|---|---:|---:|---:|']
            for r in out_rows:
                md.append(f"| {r['class']} | {safe_pct(r['baseline_iou'])} | {safe_pct(r['improved_iou'])} | {r['delta_iou_pp']:+.2f} |")
            md.extend(['',f"**Macro IoU at fixed 0.50:** {safe_pct(result['comparison']['baseline_macro_iou'])} vs {safe_pct(result['comparison']['improved_macro_iou'])}.",
                       '', '**Caveats:** geographic-block validation may share satellite acquisition; benchmark negatives are not independently verified; Germany untouched. Do not compare absolute BCE loss against combined loss.'])
            (output/'Step52_Comparison.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    writej(output/'step52_report.json',result)
    print('Status:',result['status'])
    if errors:
        for e in errors:print('ERROR:',e)
    else:
        print(f"Baseline macro IoU @0.5: {result['comparison']['baseline_macro_iou']:.6f}")
        print(f"Improved macro IoU @0.5: {result['comparison']['improved_macro_iou']:.6f}")
        print(f"Delta pp: {result['comparison']['delta_macro_iou_percentage_points']:+.3f}")
    print('Report:',output/'step52_report.json')
    return 2 if errors else 0

if __name__=='__main__':sys.exit(main())
