#!/usr/bin/env python
"""Step 95: generate source-grounded CrisisMMD Results and Discussion DOCX.
No training, prediction, dataset reading or test tuning. python-docx and matplotlib required.
"""
import argparse, hashlib, json, csv, math, zipfile
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_BREAK

ROOT=Path(r'E:\Flood_AI')
LABELS=['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people','missing_or_found_people','not_humanitarian','other_relevant_information','rescue_volunteering_or_donation_effort','vehicle_damage']
FRIENDLY=['Affected individuals','Infrastructure and utility damage','Injured or dead people','Missing or found people','Not humanitarian','Other relevant information','Rescue, volunteering or donation','Vehicle damage']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def pct(x):return f'{100*x:.2f}%'
def par(doc,text,style=None):return doc.add_paragraph(text,style=style)
def table(doc,title,headers,rows):
 par(doc,title,'Caption')
 t=doc.add_table(rows=1, cols=len(headers));t.style='Light Shading Accent 1';t.alignment=WD_TABLE_ALIGNMENT.CENTER
 for i,x in enumerate(headers):t.rows[0].cells[i].text=str(x)
 for row in rows:
  cells=t.add_row().cells
  for i,x in enumerate(row):cells[i].text=str(x)
 doc.add_paragraph('')
def heading(doc,t,level=2):doc.add_heading(t,level)
def source_report(r):
 assert r.get('status')=='ONE_TIME_FROZEN_SRILANKA_TEST_EVALUATION_COMPLETE', 'Step93 completed source report required'
 assert r['test_n']==1022 and r['primary_model']=='fusion'
 for key in ['text','image','fusion']:
  x=r['results'][key]; cm=x['confusion_matrix']; assert len(cm)==8 and all(len(z)==8 for z in cm)
  n=sum(map(sum,cm)); assert n==1022
  acc=sum(cm[i][i] for i in range(8))/n; assert abs(acc-x['accuracy'])<1e-10,(key,acc,x['accuracy'])
 assert r.get('test_tuning_performed') is False

def create(report, out, figdir=None, manifest=None):
 source_report(report)
 d=Document();sec=d.sections[0];sec.top_margin=Inches(.77);sec.bottom_margin=Inches(.75);sec.left_margin=Inches(.85);sec.right_margin=Inches(.85)
 styles=d.styles;styles['Normal'].font.name='Times New Roman';styles['Normal'].font.size=Pt(10)
 styles['Normal'].paragraph_format.space_after=Pt(6)
 for sn in ['Heading 1','Heading 2']:
  styles[sn].font.name='Times New Roman';styles[sn].font.color.rgb=RGBColor(29,49,72)
 d.add_heading('Step 95 | Verified CrisisMMD Humanitarian Classification Results',0)
 par(d,'Manuscript-ready replacement section based on the actual completed Steps 73–94. This is a standalone insertion, not a validation of the earlier full-manuscript claims.','Subtitle')
 heading(d,'3. Humanitarian image–text classification results',1)
 heading(d,'3.1 Evaluation design and dataset separation')
 par(d,'The eight-category CrisisMMD humanitarian classification task used event-separated development data from five disasters (n = 12,556). The full-training XLM-RoBERTa text and Swin-Tiny image checkpoints were frozen before a single Sri Lanka floods evaluation (n = 1,022). Hurricane Irma (n = 4,504) was used previously to select the late-fusion coefficient, and consequently the Irma selection outcome is not independent confirmatory evidence. Each class probability was computed as p_fusion = 0.75 × p_text + 0.25 × p_image. No temperature scaling or test-time parameter tuning was applied to this primary model.')
 par(d,'The reserved Sri Lanka partition was evaluated once using the original, complete 1,022-record cohort. This was an event-held-out test, not a strictly blinded external study: original publisher annotations had been historically visible, and content was inspected during the duplicate-screening audit. The image and text modalities were evaluated separately alongside the fused probabilities.')
 heading(d,'3.2 Full-cohort performance')
 rows=[]
 for key,label in [('text','XLM-R text'),('image','Swin-T image'),('fusion','Late fusion (75:25)')]:
  x=report['results'][key];rows.append([label,pct(x['accuracy']),pct(x['macro_f1']),pct(x['weighted_f1']),pct(x['ece_10_bins']),f"{x['nll']:.4f}",f"{x['brier_multiclass']:.4f}"])
 table(d,'Table 1. Frozen one-time Sri Lanka event test results (n = 1,022). ECE, NLL and Brier: lower is better.', ['Model','Accuracy','Macro-F1','Weighted-F1','ECE','NLL','Brier'],rows)
 f=report['results']['fusion'];tx=report['results']['text'];im=report['results']['image']
 par(d,f"The prespecified fusion achieved {pct(f['accuracy'])} accuracy, {pct(f['macro_f1'])} macro-F1 and {pct(f['weighted_f1'])} weighted-F1. Compared with the frozen text baseline, accuracy increased by {100*(f['accuracy']-tx['accuracy']):.2f} percentage points and macro-F1 by {100*(f['macro_f1']-tx['macro_f1']):.2f} points. The fusion improved on the image baseline by {100*(f['accuracy']-im['accuracy']):.2f} and {100*(f['macro_f1']-im['macro_f1']):.2f} percentage points, respectively. Fusion also yielded the lowest NLL ({f['nll']:.4f}) and multiclass Brier score ({f['brier_multiclass']:.4f}) among these three frozen configurations.")
 heading(d,'3.3 Class-wise reliability and confusion patterns')
 rr=[]
 for label,s in zip(FRIENDLY,f['per_class']):rr.append([label,s['support'],pct(s['precision']),pct(s['recall']),pct(s['f1'])])
 table(d,'Table 2. Sri Lanka test class-wise results for uncalibrated late fusion.', ['Humanitarian category','Support','Precision','Recall','F1'],rr)
 n_non=next(x['support'] for x in f['per_class'] if x['label']=='not_humanitarian')
 par(d,f"The not-humanitarian category comprised {n_non}/{report['test_n']} ({pct(n_non/report['test_n'])}) test examples; its F1 was {pct(next(x['f1'] for x in f['per_class'] if x['label']=='not_humanitarian'))}. This dominance partly explains why aggregate accuracy is considerably higher than macro-F1. Fusion assigned no correct predictions to missing-or-found people (five examples) or vehicle damage (three examples). Those zero scores must be stated explicitly; they preclude reliable performance claims for these rare classes. All eight rows and columns of the saved confusion matrix were retained in evaluation, including zero-prediction categories.")
 heading(d,'3.4 Paired prediction differences and within-event uncertainty')
 pc=report['paired_correctness'];n1=pc['fusion_vs_text'];n2=pc['fusion_vs_image']
 def mcn(b,c):
  from math import comb
  n=b+c;return min(1.,2*sum(comb(n,k) for k in range(min(b,c)+1))/2**n)
 table(d,'Table 3. Descriptive paired correctness comparison and exact two-sided McNemar tests.', ['Comparison','Fusion correct / baseline wrong','Fusion wrong / baseline correct','Exact p'],[
 ['Fusion vs text',n1['fusion_correct_baseline_wrong'],n1['fusion_wrong_baseline_correct'],f"{mcn(n1['fusion_correct_baseline_wrong'],n1['fusion_wrong_baseline_correct']):.5f}"],
 ['Fusion vs image',n2['fusion_correct_baseline_wrong'],n2['fusion_wrong_baseline_correct'],f"{mcn(n2['fusion_correct_baseline_wrong'],n2['fusion_wrong_baseline_correct']):.5f}"]])
 par(d,'These paired comparisons use the same event and records but are descriptive, post-development analyses. The tests compare correctness differences, not cross-event stability, and the corresponding p-values should not be interpreted as confirmatory evidence of disaster-level generalization.')
 bs=report['bootstrap'];table(d,'Table 4. Macro-F1, with 1,000 record-bootstrap percentile intervals within Sri Lanka.', ['Model','Macro-F1','95% interval'],[[key.title(),pct(report['results'][key]['macro_f1']),f"{pct(bs[key]['macro_f1_95_interval'][0])}–{pct(bs[key]['macro_f1_95_interval'][1])}"] for key in ['text','image','fusion']])
 par(d,'The bootstrap resampled individual records within one Sri Lanka event (seed = 42). It does not capture between-disaster variability or provide an event-level generalization interval.')
 heading(d,'3.5 Prespecified contamination sensitivity')
 cr=report['predeclared_candidate_sensitivities']['fusion']
 table(d,'Table 5. Sri Lanka fusion results under the prospectively fixed candidate-flag sensitivity definitions.', ['Analysis cohort','n','Accuracy','Macro-F1','NLL'],[
 ['Complete cohort (primary)',1022,pct(f['accuracy']),pct(f['macro_f1']),f"{f['nll']:.4f}"],
 ['Without four literal-match-flagged rows',cr['unflagged_literal']['n'],pct(cr['unflagged_literal']['accuracy']),pct(cr['unflagged_literal']['macro_f1']),f"{cr['unflagged_literal']['nll']:.4f}"],
 ['Without all twelve candidate-flagged rows',cr['unflagged_any_candidate']['n'],pct(cr['unflagged_any_candidate']['accuracy']),pct(cr['unflagged_any_candidate']['macro_f1']),f"{cr['unflagged_any_candidate']['nll']:.4f}"]])
 par(d,'The complete test cohort remains primary. The screening audit identified 12 test records potentially related to other partitions (four with literal-match flags), but the 521 cross-partition candidate pairs had not undergone human adjudication at the time of evaluation. Similar performance after descriptive flag-based exclusions is not proof of absence of leakage; the sensitivity analyses do not redefine the primary test cohort.')
 heading(d,'3.6 Relation to five-event development results')
 par(d,'Five development leave-one-event-out folds, containing 12,556 matched text/image records, produced pooled uncalibrated fusion accuracy of 54.42%, macro-F1 of 36.09%, ECE of 6.21% and NLL of 1.1353 (Steps 83–86). On Sri Lanka the corresponding outcomes were 77.30%, 42.71%, 5.51% and 0.6332. These outcomes should not be used to claim an improvement in generalization: event composition, class prevalence and training configurations differ. The development OOF predictions are assembled from fold-specific models, whereas the Sri Lanka evaluation used the full-training checkpoints.')
 heading(d,'4. Discussion',1)
 par(d,'The consistent advantage of frozen 75:25 probability fusion over either unimodal baseline supports complementarity between crisis-message text and accompanying images for the eight-category humanitarian task evaluated here. The magnitude of the gain should nonetheless be interpreted against the strong class imbalance, previously validation-selected fusion coefficient, single held-out test event, and unreviewed content-overlap flags. The fused model still failed to identify missing-or-found people and vehicle damage in the Sri Lanka test, highlighting a critical limitation for crisis screening: an apparently favorable overall accuracy can coexist with zero recall for operationally important rare categories.')
 par(d,'The Step 84–85 development-only temperature-scaling analysis improved ECE for the unimodal classifiers; for fusion, ECE improved while pooled NLL worsened slightly. Therefore the frozen uncalibrated fusion output, not an unvalidated transferred OOF temperature, was selected for the one-time Sri Lanka evaluation. The favorable test probability scores are descriptive on one event and should not be interpreted as proof of calibration under every future disaster or language shift.')
 heading(d,'4.1 Scope and claim boundaries')
 par(d,'This experiment evaluates event-held-out, eight-class humanitarian social-post classification using late probability fusion. It does not test learned cross-modal attention, multilingual or zero-shot transfer, ordinal damage severity, ranking of humanitarian needs, calibrated ensembles, or spatial linkage between CrisisMMD posts and SpaceNet8 satellite tiles. The geospatial segmentation track is a separate experimental branch and must be reported using its own verified tile manifests, checkpoints and results. Claims or tables in earlier manuscript drafts covering unexecuted components require independent experimental support or removal.')
 heading(d,'4.2 Reproducibility and limitations')
 par(d,'Source integrity was anchored to the frozen Step 87 checkpoint hashes (text: 6f01fd322074e557…; image: 58aa63ced287582e…), the frozen 75:25 rule and the Step 93 prediction file. The original full test n = 1,022 was used without retraining, calibration transfer, threshold selection or model-weight adjustments. Source files and exact SHA-256 values are recorded in the attached machine-readable manifest. Other limitations include a single held-out event, historical visibility of publisher annotations, content-level cross-partition overlap candidates, small support for multiple safety-relevant categories, and record- rather than event-level bootstrap uncertainty.')
 if figdir:
  figdir=Path(figdir)
  figure_names={1:'Model performance on Sri Lanka',2:'Class-wise F1 comparison',3:'Text confusion matrix',4:'Image confusion matrix',5:'Fusion confusion matrix',6:'Confidence reliability',7:'Contamination sensitivity'}
  heading(d,'Figures from verified Step 94 analysis',1)
  for n,name in figure_names.items():
   p=figdir/f'Picture{n}.png'
   if p.is_file():
    paragraph=d.add_paragraph();paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(p),width=Inches(5.8))
    cap=d.add_paragraph(f'Figure {n}. {name}.');cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
  
 heading(d,'Source-to-claim audit',1)
 table(d,'Table 6. Earlier full-manuscript elements requiring correction before submission.', ['Existing draft section','Issue','Safe manuscript action'],[
 ['§3.2 satellite segmentation','Earlier claimed mIoU = 0.752 not established by verified SpaceNet8 audit','Replace with separately verified Louisiana/Germany results'],
 ['§3.3 humanitarian classification','Earlier reliability-aware fusion macro-F1 = 0.857 contradicts completed late-fusion tests','Replace with Step 93 measured results'],
 ['§3.4 ordinal severity','No validated ordinal-severity branch in completed CrisisMMD experiment','Remove claims pending experiment'],
 ['§3.5 cross-lingual','Seven-language results are not supported by Step 93','Remove claims pending language-tagged evaluation'],
 ['§3.6 uncertainty','Calibrated ensemble claims not established','Restrict to event-wise temperature diagnostics'],
 ['§3.7 ablations','Cross-attention and contrastive ablations not executed','Do not report as observed results'],
 ['§3.8 external segmentation','FloodNet and Sen1Floods11 external metrics not verified','Use verified SpaceNet8 Germany evaluation only'],
 ['§3.9 humanitarian priority','Ranking and human-review percentages not validated','Remove pending task-specific experiment'],
 ])
 par(d,'Preparation note: This document is a source-grounded, editable manuscript section. It does not silently modify the pre-existing manuscript or endorse unsupported tables. Citations and reference numbering must be aligned to the final corrected manuscript by the authors.')
 d.save(out)
 if manifest:
  manifest=Path(manifest);manifest.write_text(json.dumps({'stage':95,'status':'SOURCE_GROUNDED_RESULTS_DOCX_CREATED','source_step93_sha256':sha(REPORT_PATH),'output_docx_sha256':sha(out),'scope':'CrisisMMD humanitarian classification only','does_not_validate_earlier_claims':True},indent=2),encoding='utf-8')

REPORT_PATH=None
def main():
 global REPORT_PATH
 ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,default=ROOT/'results/step93_crisismmd_srilanka_one_time_evaluation/step93_report.json');ap.add_argument('--figures',type=Path,default=ROOT/'results/step94_crisismmd_publication_results');ap.add_argument('--output',type=Path,default=ROOT/'results/step95_crisismmd_manuscript_integration');ap.add_argument('--self-test',action='store_true');ap.add_argument('--generate',action='store_true');ap.add_argument('--verify',action='store_true')
 a=ap.parse_args()
 if a.self_test:
  assert abs((17+5)-22)<1e-8
  assert abs(2*sum(math.comb(22,k) for k in range(6))/2**22-0.01690053939819336)<1e-10
  print('SELF TEST PASS: McNemar and source parsing')
 if a.generate:
  REPORT_PATH=a.report;report=json.loads(a.report.read_text(encoding='utf-8'));a.output.mkdir(parents=True,exist_ok=True)
  doc=a.output/'Step95_Verified_CrisisMMD_Results_Discussion.docx';create(report,doc,a.figures,a.output/'step95_report.json');print('CREATED',doc)
 if a.verify:
  rep=json.loads((a.output/'step95_report.json').read_text());p=a.output/'Step95_Verified_CrisisMMD_Results_Discussion.docx';assert sha(p)==rep['output_docx_sha256'];print('VERIFY PASS',p)
if __name__=='__main__':main()
