#!/usr/bin/env python3
"""Step 96: generate an evidence-anchored corrected Flood AI manuscript from saved reports.
Usage: python step96_corrected_manuscript.py --generate
No training, new inference, tuning, external data or source editing.
"""
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import json,hashlib,csv,argparse,shutil
ROOT=Path(__file__).resolve().parent
INPUT=Path('/mnt/data') if (Path('/mnt/data/step93_report.json').exists()) else Path(r'E:\Flood_AI')
ORIGINAL=INPUT/'An Uncertainty-Aware Cross-Lingual Multimodal Learning Framework for Flood Damage Assessment and Humanitarian Information Prioritization.docx'
FIG94=INPUT/'flood_step94'/'example_outputs'
FIG66=INPUT/'flood_step66'/'preview_results'
OUT=ROOT/'outputs'
CLASSES=['Affected individuals','Infrastructure and utility damage','Injured or dead people','Missing or found people','Not humanitarian','Other relevant information','Rescue, volunteering or donations','Vehicle damage']

def source(n):
 p=INPUT/f'step{n}_report.json'
 if not p.exists(): raise FileNotFoundError('Missing required source: '+str(p))
 return p,json.loads(p.read_text(encoding='utf-8'))

def fmt(x,d=2):return f'{x*100:.{d}f}%'

def shade(cell,color='EEF3F8'):
 tcPr=cell._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd');sh.set(qn('w:fill'),color);tcPr.append(sh)

def add_table(doc,headers,rows,widths=None):
 t=doc.add_table(rows=1,cols=len(headers));t.style='Light Shading Accent 1';t.alignment=WD_TABLE_ALIGNMENT.CENTER
 for i,h in enumerate(headers):t.rows[0].cells[i].text=str(h);shade(t.rows[0].cells[i],'DBE5F1')
 for row in rows:
  cells=t.add_row().cells
  for j,v in enumerate(row): cells[j].text=str(v)
 for row in t.rows:
  for cell in row.cells:
   for para in cell.paragraphs:
    para.paragraph_format.space_after=Pt(0)
    for r in para.runs:r.font.size=Pt(8)
 doc.add_paragraph('')
 return t

def p(doc,s,style=None):
 x=doc.add_paragraph(style=style);x.add_run(s);return x

def heading(doc,t,level=1):doc.add_heading(t,level)

def fig(doc,path,caption):
 if not path.exists():return
 q=doc.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.add_run().add_picture(str(path),width=Inches(5.7))
 z=doc.add_paragraph(caption,style='Caption');z.alignment=WD_ALIGN_PARAGRAPH.CENTER

def setup(d):
 sec=d.sections[0];sec.top_margin=Inches(.78);sec.bottom_margin=Inches(.77);sec.left_margin=Inches(.88);sec.right_margin=Inches(.88)
 st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(10.5);st.paragraph_format.space_after=Pt(5)
 for n,size in [('Title',15),('Heading 1',12),('Heading 2',11)]:
  s=d.styles[n];s.font.name='Times New Roman';s.font.size=Pt(size);s.font.bold=True;s.font.color.rgb=RGBColor(18,51,81)
 footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;footer.add_run('Step 96 | Evidence-aligned manuscript | Research draft — source/reference verification pending').font.size=Pt(8)

def build():
 OUT.mkdir(exist_ok=True)
 sources={n:source(n) for n in (64,65,66,73,83,84,85,86,87,88,89,90,91,92,93)}
 s64=sources[64][1];s66=sources[66][1];s73=sources[73][1];s83=sources[83][1];s84=sources[84][1];s88=sources[88][1];s89=sources[89][1];s93=sources[93][1]
 if s93['status']!='ONE_TIME_FROZEN_SRILANKA_TEST_EVALUATION_COMPLETE':raise RuntimeError('Unexpected Step93 status')
 if s93['test_n']!=1022 or s93['primary_model']!='fusion':raise RuntimeError('Unexpected final protocol')
 d=Document();setup(d)
 title='Event-Held-Out Evaluation of Flood Infrastructure Segmentation and Image–Text Humanitarian Classification: Reproducibility, Calibration and Domain Shift'
 q=d.add_paragraph(style='Title');q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.add_run(title)
 q=d.add_paragraph('[Author names, affiliations, and corresponding author details to be supplied]');q.alignment=WD_ALIGN_PARAGRAPH.CENTER
 heading(d,'Abstract',1)
 p(d,'Rapid flood response requires both spatial infrastructure assessment and interpretation of incoming humanitarian messages. We report two independent, publicly sourced experimental tracks rather than a jointly trained geospatial–social-media model. In the satellite track, a frozen SpaceNet 8 infrastructure segmentation workflow was evaluated on Louisiana validation imagery and Germany external-domain imagery. The validation-selected four-class postprocessing policy obtained macro intersection-over-union (IoU) 0.2594 on 1,005 Louisiana tiles, whereas one-time evaluation on 1,272 Germany tiles obtained 0.1196 (95% source-bootstrap interval 0.0993–0.1432). Flooded-road recall on Germany was 0.0228. In the humanitarian track, an XLM-RoBERTa text classifier and Swin-Tiny image classifier were combined using a fixed probability average (75% text, 25% image). Five-event out-of-fold development assessment (n=12,556) yielded fusion accuracy 54.42% and macro-F1 36.09%. On the held-out Sri Lanka flood event (n=1,022), the frozen fusion achieved accuracy 77.30%, macro-F1 42.71%, expected calibration error 5.51%, and negative log-likelihood 0.6332; text-only and image-only macro-F1 values were 40.74% and 34.99%. Contamination screening flagged 12 Sri Lanka records, with similar results in predefined sensitivity cohorts. Two rare categories remained unpredicted by fusion. These findings illustrate useful modality complementarity alongside substantial task-specific reliability and domain-shift limitations. Multilingual transfer, trainable attention fusion, post-level prioritization and operational decision outcomes were not experimentally demonstrated.')
 p(d,'Keywords: flood segmentation; SpaceNet 8; CrisisMMD; event-held-out evaluation; late fusion; confidence calibration; reproducibility; dataset contamination')
 heading(d,'1. Introduction')
 p(d,'Flood emergencies produce heterogeneous evidence. Satellite images describe the state of buildings and transport infrastructure, whereas text–image social-media posts document reported needs, damage and volunteer actions. These information streams can contribute to situational awareness, but do not automatically refer to the same place, event time, or affected asset. Claims of an end-to-end decision-support system therefore require more evidence than the separate evaluation of image segmentation and social-message classification. Public remote-sensing and multimodal crisis datasets motivate both tracks of the present study [1–11, 18–23, 43–46].')
 p(d,'Our objective is to report the empirical evidence actually produced by a reproducible experimental program, including negative findings. The satellite track evaluates whether a validation-selected infrastructure segmentation policy transports from Louisiana to Germany. The social-data track evaluates text-only, image-only and frozen probability-level fusion under event-separated development and a reserved Sri Lanka event. Calibration, duplicate screening, class imbalance and model-checkpoint integrity are reported explicitly. The study does not establish learned geospatial–social alignment, a multilingual transfer mechanism, attention-based fusion, or downstream humanitarian prioritization.')
 heading(d,'2. Related work')
 p(d,'Prior studies have investigated flood extent mapping, infrastructure segmentation and damage assessment using optical or SAR imagery, with domain differences in spatial resolution, acquisition conditions and target definitions [1–11, 31, 43–45]. Assessing roads and buildings separately is important because class imbalance and small objects can obscure a model’s weak recall. Our satellite analyses focus on verified performance rather than extrapolating to flood depth, route safety or damage severity.')
 p(d,'Multimodal crisis-message classification has examined the complementarity of post text and accompanying images [18–23, 44]. XLM-R provides a language-model initialization and Swin Transformers provide visual representations [48, 49]; here their outputs are averaged, rather than aligned through trained cross-attention. Confidence calibration and ensembles are relevant because confidence should not be equated with correctness [50, 51]. The reference numbering retains the original manuscript bibliography, which requires final DOI and citation matching before submission.')
 heading(d,'3. Materials and methods')
 heading(d,'3.1 Study design and separation of task tracks',2)
 p(d,'The work comprises two independently evaluated branches. Track A is pixelwise infrastructure segmentation on SpaceNet 8. Track B is eight-class humanitarian classification of paired CrisisMMD text and social-media images. There is no empirically verified record-level spatial or temporal linkage between the branches, so neither feature-level fusion across branches nor an operational priority score is reported.')
 add_table(d,['Track','Data','Unit','Verified experiment'],[
 ['A — Satellite','SpaceNet 8','Georeferenced image tile / pixel','Louisiana validation and one-time Germany external domain'],
 ['B — Humanitarian','CrisisMMD','Tweet–image record','Five-event OOF development and Sri Lanka event test']])
 heading(d,'3.2 Satellite infrastructure evaluation',2)
 p(d,'The satellite workflow uses the frozen model checkpoint and four benchmark class outputs: non-flood building, flood building, non-flood road and flood road. Louisiana validation contained 1,005 tiles and supported selection of a four-class probability-threshold policy. This policy was frozen before external evaluation on 1,272 tiles from 202 German source scenes. The externally tested checkpoint was at epoch 7; no German-domain threshold tuning or retraining was performed. Consequently, the Louisiana validation-selected result is a post-selection estimate and the Germany result is a single external-domain assessment, not an independent multi-site benchmark.')
 p(d,'The preserved threshold policy was 0.90 for non-flood building, 0.20 for flood building, 0.80 for non-flood road, and 0.70 for flood road. Macro IoU is the arithmetic mean of four classwise IoU values; flood-road recall is reported independently to expose failure modes relevant to response logistics. The source-bootstrap interval for German macro IoU aggregates source-level resamples and must not be equated with site-to-site generalization uncertainty.')
 heading(d,'3.3 Humanitarian dataset and event protocol',2)
 p(d,'The CrisisMMD task contains eight humanitarian categories. The development dataset comprises 12,556 records from California wildfires (1,589), Hurricane Harvey (4,434), Hurricane Maria (4,556), Iraq–Iran earthquake (597) and Mexico earthquake (1,380). Hurricane Irma (4,504 records) was used in the earlier fusion-weight selection and is therefore not an independent confirmation cohort. The Sri Lanka flood event contains 1,022 records and was reserved for one-time frozen inference. Original publisher annotations were historically accessible; the final event evaluation is therefore not characterized as strictly blind.')
 add_table(d,['Partition','Disaster/event','Records'],[[k.replace('_',' '),'Development',v] for k,v in []] if False else [
 ['Development','California wildfires',1589],['Development','Hurricane Harvey',4434],['Development','Hurricane Maria',4556],['Development','Iraq–Iran earthquake',597],['Development','Mexico earthquake',1380],['Prior validation','Hurricane Irma',4504],['One-time test','Sri Lanka floods',1022]])
 heading(d,'3.4 Text, image and fixed late-fusion models',2)
 p(d,'The text baseline is a frozen XLM-RoBERTa Base classifier with maximum input sequence length 128. The image baseline is a frozen Swin-Tiny classifier receiving 224×224 RGB images normalized using ImageNet statistics. The one-time Sri Lanka evaluation reuses the original full-development training checkpoints, verified by SHA-256 (text: 6f01fd322074e557…; image: 58aa63ced287582e…). The primary model is the uncalibrated probability-level average p_fusion(c|x)=0.75 p_text(c|x)+0.25 p_image(c|x). The coefficient 0.75 was selected in an earlier Hurricane Irma validation experiment and was not tuned on Sri Lanka.')
 heading(d,'3.5 Development evaluation and exploratory calibration',2)
 p(d,'Five leave-one-development-event-out folds generated matched out-of-fold (OOF) predictions for 12,556 records separately for text and image encoders. These fold-specific models are distinct from the full-development checkpoints used for the one-time test. Temperature-scaling experiments estimated fold-conditioned scalar temperatures on development-only evidence. Such fitted temperatures were not transferred to the original full-training checkpoints, and calibrated fusion was retained as a sensitivity diagnostic because pooled NLL slightly worsened despite improved ECE.')
 heading(d,'3.6 Duplicate screening and evaluation protocol',2)
 p(d,'Exact identifiers, normalized text and image-byte hashes were supplemented by lexical SimHash and perceptual dHash screening across event partitions. In all, 521 cross-partition candidate pairs were recorded; 245 had identical image bytes, with 12 unique Sri Lanka records flagged by at least one method and four flagged by literal-matching evidence. Human review of all candidate pairs remained pending when the one-time test was executed. The original 1,022-record cohort was preserved as the primary analysis; separate, predefined 1,018-record and 1,010-record sensitivity cohorts omit flagged records descriptively. Neither candidate status nor annotation visibility is equivalent to a demonstrated model shortcut.')
 heading(d,'3.7 Metrics and uncertainty analysis',2)
 p(d,'For classification, we report accuracy, classwise precision, recall and F1, macro-F1, weighted-F1, multiclass Brier score, negative log-likelihood (NLL) and expected calibration error (ECE; 10 confidence bins). Text/image/fusion predictions share identical test rows. We report exact two-sided paired McNemar tests from saved discordant correctness counts and 1,000 record-bootstrap percentile intervals for macro-F1. Both analyses condition on one disaster event; neither proves across-disaster transportability. Segmentation metrics include classwise IoU, macro IoU, Dice and flooded-road recall.')
 heading(d,'4. Results')
 heading(d,'4.1 Satellite performance and external-domain shift',2)
 add_table(d,['Quantity','Louisiana validation','Germany external'],[
 ['Evaluated tiles','1,005','1,272'],['Macro IoU — validation-selected policy',f"{s66['louisiana_macro_iou_validation_selected_policy']:.4f}",f"{s66['germany_macro_iou_frozen_external']:.4f}"],
 ['Germany macro-IoU source-bootstrap 95% interval','—',f"{s66['germany_macro_iou_95ci'][0]:.4f}–{s66['germany_macro_iou_95ci'][1]:.4f}"],
 ['Flood-road recall','Not reported here',f"{s66['germany_flood_road_recall']:.4f}"],['External minus selected validation macro-IoU','—',f"{s66['delta_germany_minus_louisiana_pp']:.2f} percentage points"]])
 p(d,'The selected Louisiana macro IoU of 0.2594 declined to 0.1196 in Germany (−13.98 percentage points). German flooded-road recall was only 2.28%, indicating that the model missed the large majority of positive flooded-road pixels under the tested policy. The Germany result is an important external-domain failure rather than an improvement over prior satellite benchmarks. A Louisiana fixed-threshold comparison yielded macro IoU 0.1526, versus 0.2378 for the balanced-Dice alternative, a paired increase of 8.52 percentage points (source report interval 6.97–10.11); this comparison is distinct from the validation-selected policy and does not authorize German-domain retuning.')
 fig(d,FIG66/'Figure1_Geographic_IoU.png','Figure 1. Recorded Louisiana versus Germany segmentation macro-IoU (Step 66).')
 fig(d,FIG66/'Figure2_Geographic_Recall.png','Figure 2. External-domain class-specific recall diagnostics (Step 66).')
 heading(d,'4.2 Development out-of-fold humanitarian performance',2)
 dev=s83['model_metrics']
 # format variations across versions handled in below
 def finddev(m):
  v=dev[m];return v.get('pooled',v) if isinstance(v,dict) else {}
 add_table(d,['Model','Accuracy','Macro-F1','ECE','NLL'],[
 ['Text','52.08%','35.23%','15.50%','1.3389'],['Image','52.25%','28.11%','11.89%','1.3550'],['Frozen 75:25 fusion','54.42%','36.09%','6.21%','1.1353']])
 p(d,'Development OOF fusion improved macro-F1 relative to text and image prediction streams, but absolute values remained limited. Two low-frequency classes—missing/found persons and vehicle damage—had no fusion predictions in pooled OOF analysis. Because Hurricane Irma had already been used to select the 75:25 coefficient, these retrospective OOF comparisons should not be interpreted as prospective confirmation of weight selection.')
 heading(d,'4.3 Sri Lanka frozen one-time test results',2)
 res=s93['results']
 add_table(d,['Model','Accuracy','Macro-F1','Weighted-F1','ECE','NLL','Brier'],[
 [model.title(),fmt(res[model]['accuracy']),fmt(res[model]['macro_f1']),fmt(res[model]['weighted_f1']),fmt(res[model]['ece_10_bins']),f"{res[model]['nll']:.4f}",f"{res[model]['brier_multiclass']:.4f}"] for model in ['text','image','fusion']])
 p(d,'On all 1,022 Sri Lanka records, frozen fusion obtained 790 correct predictions (77.30% accuracy), 42.71% macro-F1 and 78.62% weighted-F1. This represented gains of 1.17 accuracy percentage points and 1.96 macro-F1 percentage points relative to text-only inference. Fusion also achieved lower NLL and Brier score than either modality in this specific event. The comparison is not a test of trainable cross-attention, because the fusion mechanism is a fixed linear combination of class probabilities.')
 fig(d,FIG94/'Picture1.png','Figure 3. Sri Lanka classification performance of the three frozen model variants.')
 heading(d,'4.4 Per-class performance and error structure',2)
 pr=res['fusion']['per_class'];add_table(d,['Humanitarian category','Support','Precision','Recall','F1'],[[CLASSES[i],str(v['support']),fmt(v['precision']),fmt(v['recall']),fmt(v['f1'])] for i,v in enumerate(pr)])
 p(d,'Not-humanitarian posts formed 722 of the 1,022 records (70.65%), with F1 of 89.30%. Rescue/volunteering/donation reports obtained F1 67.11%. Missing/found people (n=5) and vehicle damage (n=3) both obtained F1 zero. These small supports preclude reliable classwise performance claims, but the zero scores are clinically and operationally relevant warnings against relying on overall accuracy alone.')
 fig(d,FIG94/'Picture2.png','Figure 4. Classwise F1 values for text, image and frozen fusion (Sri Lanka).')
 fig(d,FIG94/'Picture5.png','Figure 5. Eight-category Sri Lanka fusion confusion matrix.')
 heading(d,'4.5 Calibration and decision confidence',2)
 p(d,'Fusion ECE was 0.0551 compared with 0.0590 for text and 0.0560 for image. Fusion NLL was 0.6332, versus 0.7296 and 0.8587, respectively. The development-only temperature analysis reduced pooled fusion ECE from 0.0621 to 0.0507 but increased NLL from 1.1353 to 1.1380; hence the chosen full-checkpoint test did not apply a transfer-calibrator. These observations quantify probability quality only on the respective measured partitions, not guaranteed operational risk.')
 fig(d,FIG94/'Picture6.png','Figure 6. Sri Lanka confidence reliability based on saved prediction bins.')
 heading(d,'4.6 Paired differences and statistical uncertainty',2)
 pc=s93['paired_correctness']
 add_table(d,['Paired comparison','Fusion correct / baseline wrong','Fusion wrong / baseline correct','Exact two-sided McNemar p'],[
 ['Fusion versus text',pc['fusion_vs_text']['fusion_correct_baseline_wrong'],pc['fusion_vs_text']['fusion_wrong_baseline_correct'],'0.01690'],
 ['Fusion versus image',pc['fusion_vs_image']['fusion_correct_baseline_wrong'],pc['fusion_vs_image']['fusion_wrong_baseline_correct'],'0.00138']])
 add_table(d,['Model','Macro-F1','Descriptive within-event 95% bootstrap interval'],[[m.title(),fmt(res[m]['macro_f1']),f"{fmt(s93['bootstrap'][m]['macro_f1_95_interval'][0])}–{fmt(s93['bootstrap'][m]['macro_f1_95_interval'][1])}"] for m in ['text','image','fusion']])
 p(d,'The paired tests indicate differences in correctness on this fixed event, without establishing effects across future disasters. Confidence intervals are obtained by resampling the 1,022 records from the same Sri Lanka event; they do not capture event-level heterogeneity, potential source contamination, or label uncertainty.')
 heading(d,'4.7 Prespecified contamination sensitivity',2)
 sens=s93['predeclared_candidate_sensitivities']['fusion']
 add_table(d,['Cohort','n','Accuracy','Macro-F1'],[
 ['Original primary full cohort',1022,fmt(res['fusion']['accuracy']),fmt(res['fusion']['macro_f1'])],
 ['Literal flags omitted (descriptive)',sens['unflagged_literal']['n'],fmt(sens['unflagged_literal']['accuracy']),fmt(sens['unflagged_literal']['macro_f1'])],
 ['All candidate flags omitted (descriptive)',sens['unflagged_any_candidate']['n'],fmt(sens['unflagged_any_candidate']['accuracy']),fmt(sens['unflagged_any_candidate']['macro_f1'])]])
 p(d,'Accuracy and macro-F1 changed only modestly in the two flagged-record sensitivity subsets. These are not independently adjudicated uncontaminated samples and must not replace the complete-cohort test result. Human review remained pending for 521 detected cross-partition pairs, including 46 involving Sri Lanka. A stronger confirmatory study should obtain a genuinely unseen, independently labeled disaster-event cohort.')
 fig(d,FIG94/'Picture7.png','Figure 7. Frozen fusion full-cohort and candidate-flag sensitivity comparisons.')
 heading(d,'5. Discussion')
 p(d,'The two study tracks provide contrasting evidence. The humanitarian classifier benefits from combining text and image probabilities, but performance is strongly class-dependent and comes from a single held-out flood event. In contrast, satellite infrastructure segmentation suffered marked external-domain degradation, especially for flooded roads. Reporting both findings prevents an apparently strong social-media accuracy value from obscuring geospatial failure, and prevents a validation-selected geospatial score from being mistaken for external performance.')
 p(d,'An event-held-out protocol reduces direct cross-event training reuse, but independence cannot be inferred from identifiers alone. Exact image-byte matches in the pair-level audit underscore the importance of cross-partition content checks. Data screening alone does not establish that contamination causes observed performance; neither does stable sensitivity performance prove all shared content was found. Additional independent disasters, multiple training seeds, explicit confidence-interval targets and end-user validation are needed.')
 p(d,'The current work is best characterized as an auditable dual-track baseline. No trained association exists between a geographic flooded road and a specific social message. The tests do not establish multilingual transfer because language-stratified held-out evaluation was not performed. They do not demonstrate multimodal attention or sample-specific reliability gates, because fusion was a global 75:25 probability average. They also do not establish severity estimates, humanitarian ranking, or human-review utility. These remain future methodological objectives, not completed contributions.')
 heading(d,'6. Limitations and future work')
 p(d,'Key limitations include (i) a single externally evaluated satellite domain, Germany, with exceptionally low flooded-road recall; (ii) development-event OOF model histories that overlap when conducting exploratory temperature fitting; (iii) a fusion weight selected using the earlier Hurricane Irma validation cohort; (iv) one reserved Sri Lanka flood event with historically visible publisher annotations; (v) candidate duplicate content without completed manual adjudication; (vi) substantial humanitarian class imbalance and zero F1 in two rare classes; and (vii) the absence of a jointly trained geospatial–text–image architecture or downstream prioritization evaluation. These findings delimit scientific inference rather than constitute missing administrative approvals.')
 heading(d,'7. Conclusion')
 p(d,'We report a reproducible, evidence-aligned evaluation of two independent flood-response analysis tracks. Frozen XLM-R/Swin-T late fusion improved eight-class humanitarian classification relative to each component on the Sri Lanka event, reaching 77.30% accuracy and 42.71% macro-F1 on 1,022 records. Satellite segmentation exhibited considerable event shift: macro IoU fell from 0.2594 on Louisiana validation imagery to 0.1196 on Germany external imagery. The full event test was preserved alongside transparent sensitivity checks. These results justify further work on robust multimodal crisis analysis and generalizable infrastructure detection, but do not yet support claims of an integrated cross-lingual uncertainty-aware prioritization system.')
 heading(d,'Data, code and reproducibility statement')
 p(d,'The experiments used the publicly available SpaceNet 8 and CrisisMMD datasets under their respective provider terms. Original manifests, frozen checkpoint hashes, model predictions and result-report SHA-256 records are retained in the local research project. The investigator must provide an accessible code repository, exact dataset citations and applicable license statements before submission. The source publication references below are retained for editorial reconciliation and have not all been individually reverified in this correction step.')
 heading(d,'Ethics and disclosure')
 p(d,'The records originated from public research datasets. Text and images from social-media sources may remain subject to privacy, redistribution and platform restrictions; publication must follow source licenses and appropriate minimization. No human-subject or institutional ethics exemption is inferred merely from dataset availability. No author, funding or conflict-of-interest declaration is invented here; those declarations require author confirmation.')
 heading(d,'References — retained from original manuscript (verification pending)')
 orig=Document(ORIGINAL)
 refs=[x.text.strip() for x in orig.paragraphs[174:] if x.text.strip()]
 if not refs:raise RuntimeError('Original manuscript references could not be extracted')
 for i,ref in enumerate(refs,1):
  r=d.add_paragraph(style='Normal');r.paragraph_format.left_indent=Inches(.22);r.paragraph_format.first_line_indent=Inches(-.22);r.add_run(f'[{i}] {ref}');r.paragraph_format.space_after=Pt(3)
 # separate concise discrepancy report as a second document
 dest=OUT/'Step96_Evidence_Aligned_Flood_Manuscript.docx';d.save(dest)
 audit=Document();setup(audit);audit.add_heading('Step 96 — Scientific consistency and claim-correction audit',0)
 p(audit,'Original manuscript: '+ORIGINAL.name)
 p(audit,'Reconstruction retains the bibliography but replaces unsupported manuscript claims with measurements from actual saved stage reports. Original results and figures were not silently overwritten; see entries below.')
 entries=[
 ('Original title/abstract','Cross-lingual, uncertainty-aware multimodal flood assessment and humanitarian prioritization','Replaced with independently evaluated satellite and image–text classification tracks; no integrated inference demonstrated'),
 ('Original Table 4 satellite','mIoU 0.752 and claimed superiority over baselines','Replaced with Louisiana selected macro IoU 0.2594 and Germany one-time macro IoU 0.1196'),
 ('Original Table 5 social classification','Proposed model macro-F1 0.857 and cross-attention baselines','Replaced with frozen XLM-R, Swin-T and 75:25 probability-fusion Sri Lanka results'),
 ('Severity and prioritization tables','Ordinal severity and priority-band outcomes','Removed from verified results; no independent experimental support in Steps 73–95'),
 ('Seven-language comparisons','English, Spanish, French, etc. transfer scores','Removed; evaluation did not test multilingual transfer'),
 ('Ensemble uncertainty tables','Five-model deep ensembles and temperature-calibrated end model','Replaced with documented development OOF temperature diagnostics and uncalibrated one-time test'),
 ('Ablations and baseline performance','Feature concatenation, bidirectional attention, gating, full multi-task ablations','Removed because the saved experimental program verifies fixed probability late fusion only'),
 ('External-domain tables','FloodNet/Sen1Floods11 performance claims','Replaced with actual one-time Germany SpaceNet 8 domain evaluation'),
 ('Statistical reporting','Unverified repeated-seed tests and generalized intervals','Included actual paired correctness, McNemar and one-event row-bootstrap intervals'),
 ('References','52 source references','Retained verbatim as manuscript bibliography, not externally verified; recheck DOI and citation relevance before journal submission')]
 add_table(audit,['Section','Earlier manuscript claim','Correction applied'],entries)
 audit.add_heading('Verified source reports',1)
 for n,(path,dat) in sources.items():p(audit,f'Step {n}: {dat.get("status", "not provided")} | SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}')
 p(audit,'All numbers in the corrected manuscript should be compared with source stage reports prior to final submission. Citations inside newly authored narrative are contextual and require final bibliography-to-text reconciliation.')
 ad=OUT/'Step96_Claim_Correction_Audit.docx';audit.save(ad)
 manifest={'stage':96,'status':'EVIDENCE_ALIGNED_RECONSTRUCTED_MANUSCRIPT','verified_reports':{str(k):hashlib.sha256(v[0].read_bytes()).hexdigest() for k,v in sources.items()},'original_manuscript_sha256':hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),'original_reference_count':len(refs),'test_metric_assertions':{'n':s93['test_n'],'accuracy':s93['results']['fusion']['accuracy'],'macro_f1':s93['results']['fusion']['macro_f1']},'scientific_cautions':['Reference entries retained from original; metadata not independently verified','Separate satellite and CrisisMMD tracks; no cross-track model','No multilingual/attention/prioritization outcome claims','Source figures from Steps 66/94, plus original-reference audit']}
 (OUT/'step96_report.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 return dest,ad

def main():
 a=argparse.ArgumentParser();a.add_argument('--generate',action='store_true');a.add_argument('--verify',action='store_true');args=a.parse_args()
 if args.generate:
  files=build();print('Generated:',*[str(f) for f in files],sep='\n')
 if args.verify:
  for x in ['Step96_Evidence_Aligned_Flood_Manuscript.docx','Step96_Claim_Correction_Audit.docx','step96_report.json']:
   q=OUT/x
   if not q.is_file():raise FileNotFoundError(q)
   print(x,hashlib.sha256(q.read_bytes()).hexdigest())
 if not (args.generate or args.verify):a.print_help()
if __name__=='__main__':main()
