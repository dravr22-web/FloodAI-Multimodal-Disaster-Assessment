from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import copy, json, re, subprocess, os, math, csv, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
BASE=Path('/mnt/data')
ROOT=BASE/'flood_step97_enhanced'; FIG=ROOT/'figures'; OUT=ROOT/'output'; FIG.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
original=Document(BASE/'flood_step96/outputs/Step96_Evidence_Aligned_Flood_Manuscript.docx')
oldrefs=[p.text.strip() for p in original.paragraphs if re.match(r'^\[\d+\] ',p.text.strip())]
assert len(oldrefs)==52, len(oldrefs)
newrefs=[
'[53] Shetty, N. P., Bijalwan, Y., Chaudhari, P., Shetty, J., & Muniyal, B. (2025). Disaster assessment from social media using multimodal deep learning. Multimedia Tools and Applications, 84, 18829–18854. https://doi.org/10.1007/s11042-024-19818-0',
'[54] Khattar, A., & Quadri, S. M. K. (2022). CAMM: Cross-Attention Multimodal Classification of Disaster-Related Tweets. IEEE Access, 10, 92889–92902. https://doi.org/10.1109/ACCESS.2022.3202976',
'[55] Yu, C., Hu, B., & Wang, Z. (2025). Open-world disaster information identification from multimodal social media. Complex & Intelligent Systems, 11, Article 7. https://doi.org/10.1007/s40747-024-01635-5',
'[56] Zhang, M., Huang, Q., & Liu, H. (2022). A Multimodal Data Analysis Approach to Social Media during Natural Disasters. Sustainability, 14(9), 5536. https://doi.org/10.3390/su14095536',
'[57] Saleh, T., Weng, X., Holail, S., Hao, C., & Xia, G.-S. (2024). DAM-Net: Flood detection from SAR imagery using differential attention metric-based vision transformers. ISPRS Journal of Photogrammetry and Remote Sensing, 212, 440–453. https://doi.org/10.1016/j.isprsjprs.2024.05.018',
'[58] Ponukumati, P., & Regonda, S. K. (2025). Development of a flood impact assessment framework integrating crowdsourced data and geospatial information for data sparse urban regions. International Journal of Disaster Risk Reduction. https://doi.org/10.1016/j.ijdrr.2024.105048',
'[59] Destefanis, T., Guliyeva, S., Boccardo, P., & Fissore, V. (2025). Advancing Flood Detection and Mapping: A Review of Earth Observation Services, 3D Data Integration, and AI-Based Techniques. Remote Sensing, 17(17), 2943. https://doi.org/10.3390/rs17172943',
'[60] Wang, J., Yang, S., Zhao, H., et al. (2025). A crisis event classification method based on a multimodal multilayer graph model. Neurocomputing. https://doi.org/10.1016/j.neucom.2024.129271'
]
refs=oldrefs+newrefs
# Data read directly from source report, never invented.
R93=json.loads((BASE/'step93_report.json').read_text())
R83=json.loads((BASE/'step83_report.json').read_text())
R84=json.loads((BASE/'step84_report.json').read_text())
R88=json.loads((BASE/'step88_report.json').read_text())
R89=json.loads((BASE/'step89_report.json').read_text())
R66=json.loads((BASE/'step66_report.json').read_text())
labels=[r['label'] for r in R93['results']['fusion']['per_class']]
labelshort=['Affected individuals','Infrastructure/utility','Injured/dead','Missing/found','Not humanitarian','Other relevant','Rescue/donation','Vehicle damage']
results=R93['results']; cm=np.array(results['fusion']['confusion_matrix']); assert cm.shape==(8,8) and cm.sum()==1022
assert int(np.trace(cm))==790
# ---- Generate data grounded figures ----
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'figure.dpi':170,'savefig.dpi':210})
BLUE='#214a70';ORANGE='#d17c28';TEAL='#198c84';GREY='#666666'
def save(name): plt.tight_layout();plt.savefig(FIG/name,bbox_inches='tight',facecolor='white');plt.close()

def flowfig():
 from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
 fig,ax=plt.subplots(figsize=(12,5.9));ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off')
 def box(x,y,w,h,t,face):
  patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.11,rounding_size=0.17',linewidth=1.25,edgecolor='#34566d',facecolor=face);ax.add_patch(patch);ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9.5,fontweight='medium',wrap=True)
 def arrow(x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=13,lw=1.7,color='#465b6a'))
 ax.text(0.25,5.68,'Track A — Satellite infrastructure segmentation (SpaceNet8)',fontweight='bold',fontsize=11,color=BLUE)
 for x,t in [(0.3,'Pre-/post-event\nLouisiana images'),(2.9,'Frozen segmentation\ncheckpoint'),(5.5,'Louisiana validation\npolicy selection'),(8.1,'One-time Germany\nexternal evaluation')]:box(x,4.35,2.28,0.92,t,'#dcecf5')
 for x in [2.58,5.18,7.78]:arrow(x,4.81,x+.32,4.81)
 ax.text(0.25,3.72,'Track B — Humanitarian image–text classification (CrisisMMD)',fontweight='bold',fontsize=11,color=TEAL)
 for x,t in [(0.3,'Five training events\n12,556 samples'),(2.9,'XLM-R text +\nSwin-T image'),(5.5,'Frozen 0.75 / 0.25\nprobability fusion'),(8.1,'Sri Lanka test\n1,022 samples')]:box(x,2.43,2.28,0.95,t,'#e4f4ed')
 for x in [2.58,5.18,7.78]:arrow(x,2.9,x+.32,2.9)
 box(2.9,0.70,5.75,0.81,'Event-held-out OOF, exploratory calibration, duplicate audit, per-class statistics','#fff1dc')
 arrow(6.64,2.43,6.64,1.52)
 ax.text(0.3,0.17,'The tracks are evaluated separately; no jointly trained geospatial–social fusion is claimed.',fontsize=10,style='italic')
 save('Picture8_Methodology.png')
flowfig()
# event sample distributions
sizes=[1589,4434,4556,597,1380,4504,1022];events=['California\nwildfires','Hurricane\nHarvey','Hurricane\nMaria','Iraq–Iran\nearthquake','Mexico\nearthquake','Hurricane\nIrma (val)','Sri Lanka\n(test)']
fig,ax=plt.subplots(figsize=(10.5,4.4));bars=ax.bar(range(len(events)),sizes,color=[BLUE]*5+[ORANGE,TEAL]);ax.set_xticks(range(len(events)),events);ax.set_ylabel('Humanitarian image–text records');ax.set_title('Event-partition sizes and role');ax.spines[['top','right']].set_visible(False)
for b,n in zip(bars,sizes):ax.text(b.get_x()+b.get_width()/2,b.get_height()+90,str(n),ha='center',fontsize=9)
save('Picture9_Event_Distribution.png')
# class support and f1
classsup=np.array([x['support'] for x in results['fusion']['per_class']]);classf1=np.array([x['f1'] for x in results['fusion']['per_class']]);
fig,ax=plt.subplots(figsize=(10.4,4.7));y=np.arange(8);ax.barh(y,classsup,color=[TEAL if i not in (3,7) else ORANGE for i in range(8)]);ax.set_yticks(y,labelshort);ax.invert_yaxis();ax.set_xlabel('Support (number of Sri Lanka records)');ax.set_title('Eight-class test support: strong class imbalance');
for i,n in enumerate(classsup):ax.text(n+7,i,str(n),va='center');ax.set_xlim(0,810)
ax.spines[['top','right']].set_visible(False);save('Picture10_Class_Support.png')
fig,ax=plt.subplots(figsize=(10.4,4.8));ax.barh(y,classf1*100,color=[TEAL if v>0 else ORANGE for v in classf1]);ax.set_yticks(y,labelshort);ax.invert_yaxis();ax.set_xlabel('Fusion F1 (%)');ax.set_xlim(0,104);ax.set_title('Per-class test F1 of the frozen fusion model')
for i,n in enumerate(classf1):ax.text(n*100+1,i,f'{n*100:.1f}%',va='center');ax.spines[['top','right']].set_visible(False)
save('Picture11_Per_Class_F1.png')
# domain shift
fig,ax=plt.subplots(figsize=(8,4.4));bs=ax.bar(['Louisiana\nvalidation','Germany\nexternal'],[R66['louisiana_macro_iou_validation_selected_policy']*100,R66['germany_macro_iou_frozen_external']*100],color=[TEAL,ORANGE],width=.5)
ax.set_ylim(0,33);ax.set_ylabel('Macro Intersection-over-Union (%)');ax.set_title('SpaceNet8 satellite: out-of-domain performance shift');
for b in bs:ax.text(b.get_x()+b.get_width()/2,b.get_height()+.8,f'{b.get_height():.2f}%',ha='center');ax.spines[['top','right']].set_visible(False)
save('Picture12_Satellite_Shift.png')
# OOF versus target test: not directly like-for-like
fig,ax=plt.subplots(figsize=(8.5,4.4));m=['Text','Image','Fusion'];oof=[R83['model_metrics']['ALL'][t]['macro_f1']*100 for t in ('text','image','fusion')];test=[results[t]['macro_f1']*100 for t in ('text','image','fusion')];x=np.arange(3);ax.bar(x-.17,oof,.34,label='5-event OOF',color=BLUE);ax.bar(x+.17,test,.34,label='Sri Lanka',color=TEAL);ax.set_xticks(x,m);ax.set_ylabel('Macro-F1 (%)');ax.set_ylim(0,55);ax.legend(frameon=False);ax.set_title('Descriptive development OOF and Sri Lanka event comparison');ax.spines[['top','right']].set_visible(False);save('Picture13_Development_External.png')
# duplicate specificity
fig,ax=plt.subplots(figsize=(8,4.3));k=['Train–validation','Train–test','Validation–test'];z=[475,25,21];bars=ax.bar(k,z,color=[BLUE,ORANGE,TEAL]);ax.set_ylabel('Candidate cross-partition pairs');ax.set_title('Step 89 contamination-screening candidates');
for b in bars:ax.text(b.get_x()+b.get_width()/2,b.get_height()+6,str(int(b.get_height())),ha='center');ax.spines[['top','right']].set_visible(False)
save('Picture14_Duplicate_Relations.png')
# fig 1..7 actual from Step94
for i in range(1,8):
 src=BASE/f'flood_step94/example_outputs/Picture{i}.png';assert src.exists(),src
 (FIG/f'Picture{i}.png').write_bytes(src.read_bytes())
# ---- Native Word equation OMML via Pandoc ----
equations=[
 r'\mathcal{D}_{\mathrm{human}}=\{(t_i,v_i,y_i,e_i,g_i)\}_{i=1}^{N}',
 r'\mathcal{E}_{\mathrm{dev}}\cap\mathcal{E}_{\mathrm{val}}=\varnothing,\quad \mathcal{E}_{\mathrm{test}}\cap(\mathcal{E}_{\mathrm{dev}}\cup\mathcal{E}_{\mathrm{val}})=\varnothing',
 r'p_{t,c}(i)=\operatorname{softmax}(f_{\theta_t}(t_i))_c',
 r'p_{v,c}(i)=\operatorname{softmax}(g_{\theta_v}(v_i))_c',
 r'p_{f,c}(i)=\alpha p_{t,c}(i)+(1-\alpha)p_{v,c}(i),\quad \alpha=0.75',
 r'\hat y_i=\underset{c\in\{1,\ldots,8\}}{\operatorname{argmax}}\;p_{f,c}(i)',
 r'\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_{y_i}(i)',
 r'\mathrm{IoU}_{c}=\frac{\mathrm{TP}_{c}}{\mathrm{TP}_{c}+\mathrm{FP}_{c}+\mathrm{FN}_{c}}',
 r'\mathrm{mIoU}=\frac{1}{C}\sum_{c=1}^{C}\mathrm{IoU}_{c}',
 r'\mathrm{Precision}_{c}=\frac{\mathrm{TP}_{c}}{\mathrm{TP}_{c}+\mathrm{FP}_{c}},\quad \mathrm{Recall}_{c}=\frac{\mathrm{TP}_{c}}{\mathrm{TP}_{c}+\mathrm{FN}_{c}}',
 r'F_{1,c}=\frac{2\mathrm{Precision}_{c}\mathrm{Recall}_{c}}{\mathrm{Precision}_{c}+\mathrm{Recall}_{c}}',
 r'F_{1,\mathrm{macro}}=\frac{1}{C}\sum_{c=1}^{C}F_{1,c}',
 r'\mathrm{ECE}=\sum_{b=1}^{B}\frac{|I_b|}{N}\left|\operatorname{acc}(I_b)-\operatorname{conf}(I_b)\right|',
 r'\mathrm{Brier}=\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C}(p_{i,c}-\mathbf{1}[y_i=c])^2',
 r'\mathrm{NLL}=-\frac{1}{N}\sum_{i=1}^{N}\log\left(\max(p_{i,y_i},\varepsilon)\right)',
 r'p_c^{(T)}=\frac{p_c^{1/T}}{\sum_{j=1}^{C}p_j^{1/T}}',
 r'\Delta F_1=F_{1,\mathrm{fusion}}-F_{1,\mathrm{text}}',
 r'p_{\mathrm{McN}}=\min\!\left(1,2\sum_{k=0}^{\min(b,c)}{\binom{b+c}{k}}2^{-(b+c)}\right)',
 r'\widehat{\mathrm{Acc}}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\hat y_i=y_i]',
 r'\widehat\theta_{\mathrm{boot}}^{(r)}=\theta\!\left(\mathcal{D}^{*(r)}\right),\quad r=1,\ldots,1000',
 r'\mathrm{Coverage}(\tau)=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\max_c p_{i,c}\ge\tau]',
 r'\mathrm{Risk}(\tau)=1-\frac{\sum_i\mathbf{1}[\hat y_i=y_i]\mathbf{1}[s_i\ge\tau]}{\sum_i\mathbf{1}[s_i\ge\tau]}',
 r'\Delta_{\mathrm{shift}}=\mathrm{mIoU}_{\mathrm{Germany}}-\mathrm{mIoU}_{\mathrm{Louisiana}}',
 r'\mathrm{FlagRate}(S)=\frac{|\{i\in S:\mathrm{flag}(i)=1\}|}{|S|}'
]
md=ROOT/'math_source.md';md.write_text('\n\n'.join('$$'+q+'$$' for q in equations),encoding='utf-8')
mathdoc=ROOT/'math_tmp.docx';subprocess.run(['pandoc',str(md),'-o',str(mathdoc)],check=True)
from docx.oxml.ns import qn
maths=[]
for p in Document(mathdoc).paragraphs:
 for child in p._p:
  if child.tag in [qn('m:oMathPara'),qn('m:oMath')]:maths.append(copy.deepcopy(child))
assert len(maths)==len(equations),(len(maths),len(equations))
# Document setup
D=Document();sec=D.sections[0];sec.top_margin=Inches(.75);sec.bottom_margin=Inches(.73);sec.left_margin=Inches(.83);sec.right_margin=Inches(.83)
styles=D.styles;normal=styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10.5);normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.13
for st,size in [('Title',17),('Heading 1',13.5),('Heading 2',11.5),('Heading 3',10.5)]:styles[st].font.name='Times New Roman';styles[st].font.size=Pt(size);styles[st].font.color.rgb=RGBColor(24,52,78);styles[st].font.bold=True
styles.add_style('CaptionCustom',WD_STYLE_TYPE.PARAGRAPH);styles['CaptionCustom'].font.name='Times New Roman';styles['CaptionCustom'].font.size=Pt(9);styles['CaptionCustom'].font.italic=True;styles['CaptionCustom'].paragraph_format.space_after=Pt(8)
# page number header/footer
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER;foot.add_run('Evidence-aligned flood AI manuscript  •  ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
head=sec.header.paragraphs[0];head.alignment=WD_ALIGN_PARAGRAPH.RIGHT;head.add_run('Flood infrastructure and humanitarian information | Research manuscript')
head.runs[0].font.size=Pt(8)
figure_count=0;table_count=0;eq_count=0;figure_captions=[];table_captions=[];eq_refs=[]
def P(txt='',boldlead=None):
 p=D.add_paragraph();
 if boldlead and txt.startswith(boldlead):p.add_run(boldlead).bold=True;p.add_run(txt[len(boldlead):]);
 else:p.add_run(txt)
 return p

def H(text,lv=1):D.add_heading(text,level=lv)
def table(caption,heads,rows,widths=None):
 global table_count
 table_count+=1;cap=f'Table {table_count}. {caption}';table_captions.append(cap)
 D.add_paragraph(cap,'CaptionCustom')
 t=D.add_table(rows=1,cols=len(heads));t.style='Table Grid';t.alignment=WD_TABLE_ALIGNMENT.CENTER
 for j,v in enumerate(heads):t.rows[0].cells[j].text=str(v)
 for row in rows:
  cells=t.add_row().cells
  for j,v in enumerate(row):cells[j].text=str(v)
 for i,row in enumerate(t.rows):
  for c in row.cells:
   c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for p in c.paragraphs:
    p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2)
    for run in p.runs:run.font.size=Pt(8.7);run.font.name='Times New Roman';run.bold=i==0
 return table_count

def figure(name,caption,w=6.65):
 global figure_count
 figure_count+=1;fpath=FIG/name;assert fpath.exists()
 p=D.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(fpath),width=Inches(w));p.paragraph_format.space_after=Pt(1)
 txt=f'Fig. {figure_count}. {caption}';figure_captions.append(txt)
 q=D.add_paragraph(txt,'CaptionCustom');q.alignment=WD_ALIGN_PARAGRAPH.CENTER
 return figure_count

def eq(i=None):
 global eq_count
 if i is None:i=eq_count+1
 assert i==eq_count+1
 eq_count+=1; t=D.add_table(rows=1,cols=2);t.autofit=False;t.columns[0].width=Inches(5.85);t.columns[1].width=Inches(.75)
 c0=t.cell(0,0);c1=t.cell(0,1);c0.text='';c1.text=f'({i})';c1.paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.RIGHT
 for node in [copy.deepcopy(maths[i-1])]:c0.paragraphs[0]._p.append(node)
 c0.paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.CENTER
 for c in (c0,c1):
  for p in c.paragraphs:p.paragraph_format.space_after=Pt(7)
 eq_refs.append(i)
 return i

def algorithm(name,steps):
 p=D.add_paragraph();p.add_run(name).bold=True
 t=D.add_table(rows=0,cols=2);t.style='Table Grid'
 for n,s in enumerate(steps,1):
  r=t.add_row();r.cells[0].text=str(n);r.cells[1].text=s
 for row in t.rows:
  for c in row.cells:
   for p in c.paragraphs:p.paragraph_format.space_after=Pt(2);
 return len(steps)
# ---- manuscript content ----
D.add_heading('Event-Held-Out Assessment of Flood Infrastructure Segmentation and Image–Text Humanitarian Classification: Calibration, Domain Shift, and Reproducibility',0)
p=D.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('Original project title: An Uncertainty-Aware Cross-Lingual Multimodal Learning Framework for Flood Damage Assessment and Humanitarian Information Prioritization').italic=True
p=D.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('[Author names and affiliations to be inserted]').italic=True
p=D.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('Research manuscript | Evidence-aligned extended version | 22 November 2026').italic=True
H('Abstract')
P('Rapid flood response relies on heterogeneous evidence, including satellite imagery for physical infrastructure condition and social media images and text for humanitarian situation awareness. Yet, benchmark improvements can conceal failure under event or geographic shift, and numerical claims can be difficult to trace to frozen model artifacts. We report two independent, reproducible experimental tracks rather than a jointly trained multimodal geospatial–social system. First, SpaceNet8 infrastructure segmentation was evaluated under a fixed Louisiana-selected postprocessing policy and then applied once to Germany. The Louisiana validation macro Intersection-over-Union (mIoU) was 0.2594 on 1,005 tiles, whereas Germany external mIoU was 0.1196 on 1,272 tiles; flooded-road recall in Germany was 0.0228. Second, CrisisMMD eight-class image–text classification used five development events (12,556 records), Hurricane Irma for initial fusion-weight selection, and a one-time Sri Lanka flood event evaluation (1,022 records). Frozen XLM-RoBERTa and Swin-Tiny outputs were combined as 0.75 text plus 0.25 image. Fusion achieved 0.7730 accuracy, 0.4271 macro-F1, 0.0551 expected calibration error (ECE), and 0.6332 negative log-likelihood on Sri Lanka, exceeding text-only macro-F1 (0.4074) and image-only macro-F1 (0.3499). However, missing/found people and vehicle damage retained zero F1 and the test event was class-imbalanced. A predeclared sensitivity analysis after excluding flagged potential cross-event overlaps produced similar descriptive fusion macro-F1 values (0.4282 and 0.4298). The work exposes both observable benefits of late fusion and limits of claims about domain generalization, rare classes, and calibration. It does not demonstrate cross-lingual transfer, trainable cross-attention, or automated humanitarian priority ranking.')
P('Keywords: Flood disaster; SpaceNet8; CrisisMMD; satellite segmentation; image–text late fusion; event-held-out evaluation; calibration; dataset contamination; reproducibility.')
H('1. Introduction')
P('Flood emergencies demand prompt evidence about inundated infrastructure, accessibility, affected populations, and rescue needs. Remote sensing can provide structured geographic maps; social media can provide contemporary eyewitness content. The two evidence sources differ in spatial coverage, temporal sampling, annotation granularity, operational reliability, and potential misuse. A research design that treats them as interchangeable risks obscuring what was actually learned and tested [1–4, 12–17, 21, 58, 59].')
P('High apparent accuracy can be misleading in imbalanced crisis classification, while spatial segmentation may fail after relocation to different terrain, imaging conditions, or event types. Independent-event partitioning, immutable decisions, calibration checks, and transparent sensitivity analysis therefore matter as much as architecture choice [16–20, 31, 43, 44, 53–55].')
P('The original project concept targeted uncertainty-aware cross-lingual multimodal flood damage assessment and humanitarian prioritization. The experiments available for this version substantiate narrower outputs: segmentation and late-fused humanitarian category classification. We deliberately retain the original broader title only as project provenance and use an evidence-aligned research-paper title to avoid claiming components for which no executable evaluation exists.')
P('Contributions are (i) a transparent two-track study separating geospatial infrastructure segmentation from image–text humanitarian categorization; (ii) fixed event-held-out and one-time external assessments with checkpoint/source provenance; (iii) calibration and paired-error comparisons; and (iv) explicit contamination-flag sensitivity analysis and rare-class error reporting. We do not claim a new segmentation network, a newly trained attention-fusion architecture, or state-of-the-art superiority over non-identical literature benchmarks.')
H('2. Related work and critical literature synthesis')
H('2.1. Flood mapping, change detection, and remote sensing',2)
P('Earth-observation-based flood analysis spans multisensor precipitation products, postdisaster optical segmentation, transfer learning for infrastructure damage, and disaster-specific radar analysis. RETRACE develops precipitation-inundation mapping [1]; multiscale context-aware aerial segmentation is studied in [2], whereas satellite transfer for building damage is examined in [3]. Multi-source emergency assessment [4] and optical multisensor damage characterization [5] demonstrate the need to document sensor selection and task boundaries. SAR-specific detection and segmentation are explored in [6, 7], while reviews and machine-learning case studies characterize urban limitations and temporal generalization [8–11]. These works are relevant motivation, not directly comparable benchmarks: sensor type, hazard geography, annotation ontology, and evaluation protocol differ.')
P('Newer transformer-based radar change detection [57] and reviews of EO, 3D datasets, and operational AI [59] reinforce the point that strong in-distribution segmentation is not sufficient evidence for operational transfer. SpaceNet8 provides a directly relevant infrastructure benchmark but does not by itself produce flood depth, road passability, or humanitarian impact ranking [43].')
H('2.2. Flood exposure, infrastructure effects, and downstream impacts',2)
P('The consequence of inundation extends beyond pixel recognition. Exposure maps and social vulnerability intersect in flood impact estimates [12, 13], and microscale building-loss methodologies require distinct damage variables [14]. Resilience-informed flood risk management [15] and road-access disruption studies [16] show why road-network continuity is meaningful, whereas global flood exposure estimates [17] demonstrate scale effects. A satellite segmentation model can provide one input to these downstream tasks, but none of these studies establishes that its output is itself an economic damage estimate or verified road-service interruption. The present analysis reports road and building semantic mask quality only.')
H('2.3. Crisis social media and multimodal humanitarian classification',2)
P('Flood social-media content is used for event categorization, recovery assessment, multimedia benchmark research, and geographic situational awareness [18–23]. CrisisMMD established a reusable image–tweet benchmark with task-specific annotations [44]. More recent disaster studies evaluate middle fusion and cross-attention [53, 54], open-world category generalization [55], joint topical social-media analysis [56], and multimodal graph classification [60]. These papers motivate comparison with unimodal encoders but do not validate claims for the present frozen probability averaging. Unlike cross-attention or graph-based methods, this study does not train a module that jointly models tokens and image patches.')
P('Comparisons of headline F1 values across papers are particularly fragile where some authors use informativeness, severity, disaster type, or restricted humanitarian categories, or use different records and train/test splits. Accordingly, we report same-record, same-protocol text versus image versus fusion comparisons; we do not import published percentages as if they came from the Step 93 test.')
H('2.4. Cross-lingual representation and multimodal alignment',2)
P('Cross-lingual semantic transfer, transformer-based transfer learning, and generic multimodal representation approaches provide conceptual ingredients for flood response across language boundaries [24–30, 47, 48]. However, a multilingual pretrained language model is not evidence of cross-lingual evaluation when all reported tasks omit language-disjoint test partitions. This study employs XLM-RoBERTa as a text encoder but neither estimates language-specific performance nor transfers from a source language to a held-out target language. Likewise, the available fusion combines class-probability vectors and should not be described as attention-based feature alignment [54].')
H('2.5. Uncertainty, calibration, and explainability',2)
P('Flood-specific ensemble uncertainty [31], hazard interpretation [32], evidence reasoning [33], uncertainty-aware segmentation [34], and human explanation strategies [35] illustrate complementary forms of model reliability. Classical deep-ensemble methods and temperature calibration [50, 51] motivate evaluation beyond top-1 accuracy. In the present study, scalar temperature scaling is applied retrospectively to matched development OOF probabilities, but no transferable calibrator is deployed on the final full-training checkpoints. We report ECE, Brier score and NLL as descriptive predictive-quality metrics; they are not estimates of real-world decision cost.')
H('2.6. Humanitarian prioritization and operational decision support',2)
P('Decision support in floods spans multi-objective relief optimization [36], severity indices [37], algorithmic aid delivery [38], climate-informed relief logistics [39], humanitarian measurement [40], uncertainty-sensitive supply management [41], and inundation-aware route planning [42]. Crowd-sourced and geospatial integration [58] likewise offers direction for future evidence aggregation. These downstream methods rely on resources, geolocations, timelines, exposure or severity indicators that are not available as validated outputs from the present eight-class humanitarian classifier. Our results concern categorization only, not a learned prioritization score or proven response effectiveness.')
H('2.7. Benchmark foundations and positioning of this study',2)
P('SpaceNet8 [43] and CrisisMMD [44] form the directly evaluated datasets. FloodNet [45] and Sen1Floods11 [46] are contextual benchmarks not used as additional experimental test sets. The cross-lingual crisis repository [47] is likewise not evaluated. XLM-R [48], Swin [49], deep ensembles [50], and post-hoc calibration [51] are technical foundations; more recent zero-shot crisis classification [52] is a contextual alternative, not a tested comparator. The resulting contribution is a rigorous evaluation report rather than an unsubstantiated new-model performance claim.')
table('Literature categories, source coverage and relationship to the present experiments',['Category','Reference IDs','Evaluated here?'],[
['Remote-sensing flood mapping','[1–11], [43], [57], [59]','SpaceNet8 only'],['Exposure, vulnerability and impact','[12–17], [58]','No downstream impact targets'],['Social media disaster classification','[18–23], [44], [53–56], [60]','CrisisMMD humanitarian classes'],['Cross-lingual and multimodal foundations','[24–30], [47–49]','No cross-lingual partition'],['Uncertainty, explanation and calibration','[31–35], [50–52]','ECE/NLL/Brier; development-only T'],['Humanitarian decisions and logistics','[36–42]','Not evaluated'],['Other dataset benchmarks','[45–46]','Contextual only']])
H('3. Materials, study design and methods')
H('3.1. Two independent tracks and information boundaries',2)
P('Figure 1 summarizes the two experimental paths. Track A measures segmentation quality for infrastructure-related satellite classes. Track B predicts one humanitarian label from a paired tweet and image. No shared latent space, sample alignment, joint loss, or cross-track output fusion was trained; a geospatial tile and a tweet are not assumed to describe the same place or event.')
figure('Picture8_Methodology.png','Methodological overview with separate SpaceNet8 satellite segmentation and CrisisMMD image–text classification paths; only the social-media track employs the frozen 75:25 probability late fusion.',w=6.8)
P('Each CrisisMMD record is represented as a tweet, an associated image, a category label, an event ID and a connected-identity grouping variable:')
eq(1)
P('Event roles are mutually disjoint by named disaster event, not necessarily by every possible shared textual or image content fingerprint:')
eq(2)
H('3.2. Datasets and event partitioning',2)
P('SpaceNet8 used 1,005 Louisiana validation tiles during threshold/policy selection and 1,272 Germany tiles for the one-time frozen external comparison. The model was not tuned using Germany outcomes. The CrisisMMD humanitarian track uses 12,556 development records from five named events, Hurricane Irma (4,504 records) as an earlier validation event used to select fusion alpha, and Sri Lanka floods (1,022 records) as the one-time event-level test. Although source annotations existed and test metadata were later inspected for duplicate screening, frozen inference was not tuned on test scores.')
table('CrisisMMD humanitarian event partitions',['Event','Partition','Records'],[(e,p,n) for e,p,n in zip(['California wildfires','Hurricane Harvey','Hurricane Maria','Iraq–Iran earthquake','Mexico earthquake','Hurricane Irma','Sri Lanka floods'],['Development']*5+['Selection validation','One-time test'],sizes)])
figure('Picture9_Event_Distribution.png','CrisisMMD event counts and separation into five development events, Hurricane Irma selection validation, and Sri Lanka one-time test.',w=6.5)
P('Each of eight category labels is retained regardless of frequency, and macro scores average over all eight labels. Rare-class counts are reported because common non-humanitarian examples dominate accuracy.')
table('Humanitarian categories and full Sri Lanka test support',['Class ID','Class','Test support'],[(i+1,labelshort[i],int(classsup[i])) for i in range(8)])
figure('Picture10_Class_Support.png','Label-support imbalance in the Sri Lanka test partition (test-label-derived descriptive figure).',w=6.6)
H('3.3. Frozen encoders and inference',2)
P('The text pathway uses the full-trained XLM-RoBERTa Base checkpoint with sequence truncation/padding to 128 tokens [48]. The image pathway uses a full-trained Swin-Tiny checkpoint with 224×224 RGB input and ImageNet normalization [49]. The original source manifests and model artifact SHA-256 values were preserved before final inference. No new experiment is claimed by this architecture description. The text and image predictive vectors are defined by:')
eq(3);eq(4)
P('Their class-probability vectors are combined using the fixed coefficient that had previously been selected on Hurricane Irma. For class c and sample i:')
eq(5);eq(6)
P('A softmax-output cross-entropy objective summarizes the underlying supervised classification task, but Step 93 does not retrain checkpoints:')
eq(7)
algorithm('Algorithm 1. Frozen image–text humanitarian inference (implemented protocol)',[
'Load source-verified text and image checkpoints; fix label order, tokenization and image preprocessing.',
'Iterate through all 1,022 Sri Lanka image–text rows in manifest order; create independent text and image softmax probabilities.',
'Compute the fixed probability average p_f = 0.75 p_t + 0.25 p_v and argmax predictions; never adjust alpha or logits with test labels.',
'Write all frozen predictions and a SHA-256 hash before scoring.',
'Score the full cohort first; report any fixed candidate-flag subsets only as secondary sensitivity analyses.'
])
H('3.4. SpaceNet8 segmentation and frozen external comparison',2)
P('The satellite branch applies the frozen segmentation checkpoint and the Louisiana-selected postprocessing policy to Germany. Performance is computed per class and averaged without substituting social-media classification statistics for segmentation overlap. The class intersection-over-union and macro IoU are:')
eq(8);eq(9)
P('The image-domain comparison is descriptive; Louisiana and Germany differ in geography and scene context, so a lower external score need not be attributed to one specific cause without controlled error studies.')
H('3.5. Multi-class classification metrics',2)
P('For each category, precision, recall and F1 are derived from the same fixed confusion matrix. Undefined precision for unpredicted classes is set to zero for transparent macro averaging. We calculate:')
eq(10);eq(11);eq(12)
P('ECE is computed with ten equal-width confidence bins; probability scores are evaluated using the multiclass Brier score and negative log likelihood:')
eq(13);eq(14);eq(15)
H('3.6. Temperature-scaling diagnostic and transfer caveat',2)
P('The development-only event-aware temperature analysis rescales softmax probabilities by a positive scalar fitted on the other available development events and evaluated on a held-out development event. It does not reassign predicted labels. The transform is:')
eq(16)
P('Because the base models used in the OOF calibration study have overlapping training histories, this calibration analysis is exploratory rather than a fully nested independent test. The original all-training text and image checkpoints were not refitted with these fold-specific temperatures; uncalibrated fusion remains primary.')
H('3.7. Paired comparisons, confidence intervals and selective confidence',2)
P('All principal classifiers are evaluated on the same Sri Lanka records, so disagreement counts are paired. The difference in macro F1 is descriptive:')
eq(17)
P('We present the exact two-sided McNemar binomial tail using b = fusion correct/text incorrect and c = the reverse; the formula is:')
eq(18)
P('We also report accuracy and descriptive 1,000-resample row-bootstrap macro-F1 intervals. They condition on the one Sri Lanka event, do not quantify across-event sampling uncertainty, and must not be interpreted as geographically independent confidence intervals:')
eq(19);eq(20)
P('Confidence coverage and selective-risk definitions are provided for interpretability; we do not claim that a transferable abstention threshold was optimized or validated:')
eq(21);eq(22)
H('3.8. Duplicate-screening and predefined sensitivity analysis',2)
P('Exact identities and cryptographic image hashes, normalized exact text, image dHash and text SimHash produced 521 cross-partition candidates in Step 88/89. These are screening findings, not proof of exploitable leakage. The test-associated candidate flags cover 12 of the 1,022 records, including four literal-match flags. Human decisions remain pending. Primary inference uses all records; secondary fixed cohorts exclude four literal-flag records (n=1,018) or twelve any-candidate-flag records (n=1,010), while reporting the full cohort without exclusions.')
algorithm('Algorithm 2. Event-aware development evaluation and calibration diagnostics',[
'Partition the five development disasters into leave-one-event-out folds; keep original event IDs and record-group mappings immutable.',
'Train separate text and image baseline checkpoints for each fold on the other four development events with fixed pre-established schedules.',
'Join 12,556 out-of-fold predictions by exact record identity; reject mismatches and duplicated keys.',
'Evaluate unchanged 75:25 probability fusion and the individual modality outputs on identical OOF rows.',
'Fit and score temperature scaling as an exploratory held-out-event analysis; report ECE, Brier and NLL changes and limits of model-history overlap.'
])
algorithm('Algorithm 3. Predeclared contamination sensitivity (descriptive)',[
'Preserve the Step 93 frozen prediction file, source hashes and all 1,022 original labels.',
'Load fixed literal-match and any-candidate record flags defined before test scoring.',
'Calculate full-cohort metrics and per-class confusion matrix as primary outputs.',
'Recalculate metrics on the 1,018 and 1,010 unflagged subsets as secondary descriptive checks only.',
'Report unresolved candidate status; do not relabel the reduced subsets as independent clean test sets or tune the model after evaluation.'
])
H('4. Results')
H('4.1. SpaceNet8: within-region and external-domain performance',2)
P('The satellite validation-selected policy yielded a Louisiana mIoU of 0.2594 on 1,005 validation tiles. Frozen application to Germany yielded 0.1196 on 1,272 external tiles, a difference of −13.98 percentage points. Flooded-road recall was 0.0228, a particularly serious limitation for any claim about reliable flood road mapping.')
eq(23)
table('SpaceNet8 validation and external results from frozen experiment reports',['Measure','Louisiana validation','Germany external'],[
['Tiles','1,005','1,272'],['Macro IoU',f"{R66['louisiana_macro_iou_validation_selected_policy']:.4f}",f"{R66['germany_macro_iou_frozen_external']:.4f}"],['Macro IoU (%)','25.94','11.96'],['Flooded-road recall','Not same source-verified metric','0.0228'],['Policy selection','Louisiana-only','Frozen; no Germany tuning']])
figure('Picture12_Satellite_Shift.png','Selected Louisiana validation policy versus one-time Germany external macro IoU; the external-domain decrement is an observed association, not a causal attribution.',w=6.1)
P('The fixed 0.50 threshold models reported separately in the satellite development analysis (mIoU 0.1526 and 0.2378) should not be conflated with the postprocessing-selected Louisiana mIoU of 0.2594. Their training and selection contexts differ; all three figures are retained only with protocol qualifiers.')
table('Satellite development alternatives versus selected external policy',['Satellite comparison','mIoU','Evidence role'],[
['Louisiana baseline, fixed 0.5',f"{R66['louisiana_macro_iou_fixed050_baseline']:.4f}",'Development comparator'],['Louisiana balanced-Dice, fixed 0.5',f"{R66['louisiana_macro_iou_fixed050_balanced_dice']:.4f}",'Development comparator'],['Louisiana validation-selected policy',f"{R66['louisiana_macro_iou_validation_selected_policy']:.4f}",'Selection-dependent validation'],['Germany frozen external',f"{R66['germany_macro_iou_frozen_external']:.4f}",'External event performance']])
H('4.2. Five-event humanitarian development OOF performance',2)
rows=[]
for m in ['text','image','fusion']:
 z=R83['model_metrics']['ALL'][m];rows.append([m.title(),f"{z['accuracy']*100:.2f}",f"{z['macro_f1']*100:.2f}",f"{z['ece_10_bins']*100:.2f}",f"{z['nll']:.4f}",f"{z['brier_multiclass']:.4f}"])
table('Pooled five-event development out-of-fold performance, N=12,556',['Model','Accuracy %','Macro F1 %','ECE %','NLL','Brier'],rows)
P('Across the 12,556 event-held-out development predictions, fixed fusion improves pooled macro-F1 over text by approximately 0.86 percentage points and over image by approximately 7.98 points. Note that the fusion coefficient had been selected earlier on a different event, Hurricane Irma; OOF reporting is retrospective and not an independently randomized hyperparameter study.')
H('4.3. Frozen full-cohort Sri Lanka test performance',2)
rows=[]
for m in ['text','image','fusion']:
 z=results[m];rows.append([m.title(),f"{z['accuracy']*100:.2f}",f"{z['macro_f1']*100:.2f}",f"{z['weighted_f1']*100:.2f}",f"{z['ece_10_bins']*100:.2f}",f"{z['nll']:.4f}",f"{z['brier_multiclass']:.4f}"])
table('Frozen Sri Lanka full-cohort evaluation, N=1,022',['Model','Accuracy %','Macro F1 %','Weighted F1 %','ECE %','NLL','Brier'],rows)
figure('Picture1.png','Same-cohort Sri Lanka test classification comparison among XLM-R text, Swin-T image and frozen 75:25 fusion (actual Step 94 output).',w=6.2)
P('The frozen fusion achieved 790 correct predictions out of 1,022 (77.30% accuracy), macro-F1 42.71%, weighted-F1 78.62%, ECE 5.51%, NLL 0.6332 and Brier 0.3088. The text model obtained 76.13% accuracy and 40.74% macro-F1; the image model obtained 72.02% accuracy and 34.99% macro-F1. Improvements are within one test event and should not be generalized to all future floods.')
H('4.4. Class-level performance and error patterns',2)
rows=[]
for a,b in zip(labelshort,results['fusion']['per_class']):rows.append([a,b['support'],f"{b['precision']:.3f}",f"{b['recall']:.3f}",f"{b['f1']:.3f}"])
table('Frozen fusion per-class Sri Lanka precision, recall and F1',['Humanitarian category','Support','Precision','Recall','F1'],rows)
figure('Picture2.png','Per-class F1 results across the three frozen classifiers, generated from original test confusion matrices.',w=6.5)
figure('Picture11_Per_Class_F1.png','Frozen fusion per-class test F1; missing/found and vehicle damage have zero F1 despite nonzero reference support.',w=6.5)
P('The test dataset contains 722 not-humanitarian examples (70.65%), making headline accuracy sensitive to this dominant class. Two nonzero-support categories—missing/found people (n=5) and vehicle damage (n=3)—receive zero fusion F1, which means deployment for rare but potentially urgent needs is not justified on current evidence. Low support is one reason confidence in those estimates is limited, but it does not erase the observed failures.')
H('4.5. Confusion matrices and dominant mistakes',2)
figure('Picture3.png','Text-only Sri Lanka confusion matrix (rows: reference labels; columns: predicted labels).',w=6.3)
figure('Picture4.png','Image-only Sri Lanka confusion matrix (rows: reference labels; columns: predicted labels).',w=6.3)
figure('Picture5.png','Frozen probability-fusion Sri Lanka confusion matrix (rows: reference labels; columns: predicted labels).',w=6.3)
P('The fusion confusion matrix includes 601 correctly predicted not-humanitarian records, 100 correctly predicted rescue/donation records, 37 correctly predicted other-relevant records and 31 correctly predicted infrastructure/utility damage records. Several class-confusion directions are concentrated among infrastructure, other-relevant and rescue categories. Because rare-class columns lack correct predictions, macro-F1 is far below overall accuracy.')
H('4.6. Calibration and confidence reliability',2)
table('Test-set probability-quality comparison',['Model','ECE % (10 bins)','NLL','Brier','Mean top confidence'],[[m.title(),f"{results[m]['ece_10_bins']*100:.2f}",f"{results[m]['nll']:.4f}",f"{results[m]['brier_multiclass']:.4f}",f"{results[m]['mean_confidence']:.4f}"] for m in ('text','image','fusion')])
figure('Picture6.png','Frozen-model reliability plot for Sri Lanka confidence bins from Step 93 full-cohort test probabilities.',w=6.5)
P('The fusion ECE of 0.0551 is numerically lower than text (0.0590) and image (0.0560), and both NLL and Brier also favor fusion. These are aggregate probability metrics; they do not guarantee good conditional calibration for minority categories or different disaster domains.')
rows=[]
for m in ('text','image','fusion'):
 b=R84['pooled_metrics'][m]['uncalibrated'];a=R84['pooled_metrics'][m]['event_held_out_temperature'];rows.append([m.title(),f"{b['ece_10_bins']*100:.2f}",f"{a['ece_10_bins']*100:.2f}",f"{b['nll']:.4f}",f"{a['nll']:.4f}"])
table('Exploratory development event-aware temperature scaling, pooled OOF',['Model','Before ECE %','After ECE %','Before NLL','After NLL'],rows)
P('The fusion OOF temperature analysis reduces pooled ECE from 6.21% to 5.07%, but worsens NLL from 1.1353 to 1.1380. For this reason no OOF-fitted scalar temperature was transferred to the original full-training checkpoints. The final test probabilities remain uncalibrated.')
H('4.7. Paired comparison and within-event bootstrap intervals',2)
from scipy.stats import binomtest
pairs=[]
for base in ('text','image'):
 q=R93['paired_correctness']['fusion_vs_'+base];b=q['fusion_correct_baseline_wrong'];c=q['fusion_wrong_baseline_correct'];pval=binomtest(min(b,c),n=b+c,p=.5).pvalue
 pairs.append([f'Fusion vs {base}',b,c,b-c,f'{pval:.5f}'])
table('Same-record paired correctness, exact two-sided McNemar tests',['Comparison','Corrected','Harmed','Net correct','Exact p'],pairs)
table('One-event row-bootstrap macro-F1 intervals (1,000 resamples)',['Model','Macro-F1','95% lower','95% upper'],[[m.title(),f"{results[m]['macro_f1']:.4f}",f"{R93['bootstrap'][m]['macro_f1_95_interval'][0]:.4f}",f"{R93['bootstrap'][m]['macro_f1_95_interval'][1]:.4f}"] for m in ('text','image','fusion')])
P('Fusion corrects 17 text errors while harming five correct text predictions (exact paired p≈0.0169); against image it corrects 165 while harming 111 (exact paired p≈0.0014). These tests concern paired correctness on a single historically annotation-exposed event and are descriptive, not a multi-disaster hypothesis test.')
H('4.8. Predefined duplicate contamination sensitivity',2)
full=results['fusion'];liter=R93['predeclared_candidate_sensitivities']['fusion']['unflagged_literal'];anyf=R93['predeclared_candidate_sensitivities']['fusion']['unflagged_any_candidate']
table('Primary and predefined candidate-flag sensitivity results',['Cohort','n','Accuracy %','Macro F1 %','ECE %'],[
['Original full test',1022,f"{full['accuracy']*100:.2f}",f"{full['macro_f1']*100:.2f}",f"{full['ece_10_bins']*100:.2f}"],
['Literal-match unflagged',1018,f"{liter['accuracy']*100:.2f}",f"{liter['macro_f1']*100:.2f}",f"{liter['ece_10_bins']*100:.2f}"],
['All-candidate unflagged',1010,f"{anyf['accuracy']*100:.2f}",f"{anyf['macro_f1']*100:.2f}",f"{anyf['ece_10_bins']*100:.2f}"]])
eq(24)
figure('Picture7.png','Prespecified Sri Lanka contamination-flag sensitivity analyses; primary evaluation remains all 1,022 records.',w=6.3)
figure('Picture14_Duplicate_Relations.png','Cross-partition exact and heuristic duplicate-candidate relationship counts; candidates remain unadjudicated.',w=6.15)
P('Step 88–90 screens identified 521 cross-partition candidate pairs, with 25 train–test and 21 validation–test pairs. Candidate flags affect 12 unique test records; four are literal matches. No human decisions were completed and no automatic exclusions were approved for the primary dataset. Stable secondary scores after excluding predefined flagged records reduce, but cannot eliminate, concern about all forms of contamination.')
H('4.9. Development and external-event differences',2)
figure('Picture13_Development_External.png','Pooled five-development-event OOF macro-F1 versus one-time Sri Lanka macro-F1, a descriptive comparison across differently distributed events.',w=6.3)
table('Descriptive development OOF to Sri Lanka event comparison',['Metric','Development OOF','Sri Lanka'],[
['Accuracy %',f"{R83['model_metrics']['ALL']['fusion']['accuracy']*100:.2f}",f"{full['accuracy']*100:.2f}"],
['Macro-F1 %',f"{R83['model_metrics']['ALL']['fusion']['macro_f1']*100:.2f}",f"{full['macro_f1']*100:.2f}"],
['ECE %',f"{R83['model_metrics']['ALL']['fusion']['ece_10_bins']*100:.2f}",f"{full['ece_10_bins']*100:.2f}"],
['NLL',f"{R83['model_metrics']['ALL']['fusion']['nll']:.4f}",f"{full['nll']:.4f}"]])
P('Macro-F1 rises from 0.3609 pooled development OOF to 0.4271 on Sri Lanka while accuracy rises from 0.5442 to 0.7730. The large shift in label prevalence, especially the not-humanitarian class, prevents attribution of these differences to better transfer. These are non-exchangeable evaluation populations and the Sri Lanka event contributes only one externally held-out event.')
H('5. Discussion')
H('5.1. What the frozen experiments establish',2)
P('The primary positive finding is that a simple, fully specified fusion of existing text and image classifiers improves same-cohort Sri Lanka accuracy, macro-F1, NLL and Brier over either component. This result is useful because it contrasts against model complexity claims: no trainable cross-attention or multimodal representation alignment is required to obtain a modest gain under this evaluation. The source-provenance chain also makes it possible to reproduce which model, fusion coefficient and dataset partition produced the numbers.')
P('The second substantive finding is a negative one: the SpaceNet8 segmenter performs considerably worse under frozen Germany transfer and has poor flooded-road recall. This constrains downstream flood-road and infrastructure decision-support claims, even though the Louisiana validation-selected policy has substantially higher local performance. The two findings belong to separate tasks and cannot be multiplied into a single humanitarian priority score.')
H('5.2. Why the result is not a full implementation of the original title',2)
P('Uncertainty-aware classification is represented here by post-hoc probability-quality diagnostics, not an integrated uncertainty-gated attention model. Cross-lingual pretraining is present in XLM-R, but no cross-lingual adaptation or low-resource language transfer is tested. Infrastructure segmentation is performed but not converted into a calibrated damage severity estimator. Finally, humanitarian category prediction is not equivalent to time-sensitive ranking, resource allocation, route scheduling or operational prioritization. These are explicit limits rather than omissions to conceal.')
H('5.3. Limits of statistical inference and calibration',2)
P('Single-event row bootstrap intervals can look narrow while real between-disaster uncertainty is large. Rare humanitarian subclasses have small support and often no positive fused predictions. Equal-width ECE may also conceal per-class miscalibration and be sensitive to binning and class imbalance. The existing OOF temperature fits overlap in model-training histories; despite improvements for unimodal ECE and NLL, they should not be treated as fully nested estimates or applied to frozen deployment checkpoints without separate evaluation.')
H('5.4. Data contamination and transparency',2)
P('Repeated image files exist across nominally event-separated partitions, and potential near-duplicates include pairs touching the Sri Lanka set. The full-cohort primary evaluation is therefore clearly identified as historically annotation-exposed and not strictly blind. The 1,018- and 1,010-record comparisons are prespecified descriptive sensitivities rather than a new official cleaned benchmark; unflagged status does not establish that all semantic duplications have been eliminated.')
H('5.5. Implications for subsequent research',2)
P('Priorities for genuine methodological expansion include verified multilingual labels and language-disjoint evaluation; event/geography-aware near-duplicate decontamination established before training; systematic rare-class diagnostics; evaluated uncertainty-guided escalation; independent pretrained vision-language fusion baselines under matched splits; and physically plausible integration of geospatial outputs with explicit geocoded humanitarian claims. These experiments are proposed future work only and do not appear in the present result tables.')
H('6. Limitations')
P('The analysis uses a single Sri Lanka event for the final humanitarian test, five development events, and one Germany external satellite region; performance across unseen geographies cannot be estimated from this sample of events. The fused model retains zero macro-F1 contributions from two rare classes, and the primary test is imbalanced. Baselines are single-run checkpoints rather than a seed-distribution estimate. Model replay discrepancies observed in the earlier provenance audit remain causally unresolved. The CrisisMMD reserved test is not strictly blind and there are outstanding duplicate flags. The project-level original title describes capabilities not implemented in the reported experiments. No end-to-end latency, field impact, uncertainty-gated triage, cross-language transfer or humanitarian ranking effectiveness was measured.')
H('7. Conclusion')
P('Two independently evaluated flood-response AI tracks reveal both promise and failure modes. Frozen late fusion of XLM-R and Swin-T achieves 77.30% accuracy, 42.71% macro-F1, and improved probabilistic scores on the 1,022-record Sri Lanka event, but fails to identify several rare humanitarian categories. A SpaceNet8 satellite model selected on Louisiana yields substantially lower macro IoU on one-time Germany evaluation, with especially weak flooded-road recall. Prespecified contamination sensitivity and reproducibility records support transparent interpretation without establishing strict external blindness or operational readiness. Future work should validate transfer, rare-class performance, multilingual scenarios, and authentic downstream response outcomes before broadening claims toward full uncertainty-aware cross-lingual humanitarian prioritization.')
H('Data availability and reproducibility')
P('The study uses SpaceNet8 and CrisisMMD source materials under provider-specific access and use conditions. Experiment-level manifests, frozen checkpoint SHA-256 anchors, per-record prediction hashes, exact event partitions, validation-policy records, and reported result JSON files are described in Steps 64–66 and 73–95. Code and weights are maintained in the local research project directory; no public repository link is claimed or invented. Reproducibility requires original provider data, preprocessing implementation, checkpoint weights and manifest hashes; some earlier replay discrepancies remain unresolved.')
H('Ethics, competing interests, funding, author contributions')
P('Ethics and consent requirements for third-party social media and overhead imagery should be determined from the respective source licences, research-institution policy and applicable data-use rules before submission. The authors must supply verified funding, competing interests and contributions statements; no declaration is inferred from the experiment reports.')
H('References')
P('The first 52 records below are retained verbatim from the Step 96 manuscript bibliography and require final bibliographic/DOI verification. Eight additional topic-relevant publications [53–60] were checked against public publisher/record pages; this is not claimed to be an exact recovery of a previously approved, inaccessible 60-item list. Earlier foundational citations are intentionally retained despite falling outside a five-year recency filter.')
for ref in refs:
 p=D.add_paragraph(ref);p.style='Normal';p.paragraph_format.left_indent=Inches(.24);p.paragraph_format.first_line_indent=Inches(-.24);p.paragraph_format.space_after=Pt(4)
# Appendix audit not part of references
H('Supplementary audit: manuscript cross-reference and numerical integrity')
P('All tables, figures and equations are consecutively numbered in this document. The following audit identifies their count, ordered captions and source provenance. It is intended for internal technical verification and may be moved to supplementary material prior to submission.')
P('Data-supported outcomes come exclusively from provided experiment JSON files: Step 66 satellite; Step 83 OOF; Step 84 calibration; Steps 88–89 duplicate screening; Step 93 test evaluation; and Step 94 publication figure outputs. Figures 1–4, 7, 13 and 14 are new schematic/descriptive plots built from those source summaries, not independently trained models.')
P('Figure inventory: '+'; '.join(f'{i+1}: {x[0:95]}' for i,x in enumerate(figure_captions)))
P('Table inventory: '+'; '.join(f'{i+1}: {x[0:70]}' for i,x in enumerate(table_captions)))
P('Equation inventory: '+', '.join(f'({i})' for i in eq_refs))
P(f'Inventory totals — {table_count} tables, {figure_count} figures, {eq_count} native Word mathematical equations, {len(refs)} bibliographic entries.')
# save
out=OUT/'Expanded_Flood_Research_Manuscript_60_References.docx';D.save(out)
# Count source citation presence [N] or ranges [x–y] expansions
bodytext='\n'.join(p.text for p in D.paragraphs if p.text!='References')
missing=[]
for i in range(1,61):
 # scan only text before reference section and exclude appendix
 parts=bodytext.split('References\n')[0]
 found=bool(re.search(r'\['+str(i)+r'\]',parts))
 if not found:
  for a,b in re.findall(r'\[(\d+)[–-](\d+)\]',parts):
   if int(a)<=i<=int(b):found=True;break
 if not found:missing.append(i)
manifest={'title':D.paragraphs[0].text,'original_project_title':'An Uncertainty-Aware Cross-Lingual Multimodal Learning Framework for Flood Damage Assessment and Humanitarian Information Prioritization','reference_count':len(refs),'retained_prior_references':52,'new_references':8,'figure_count':figure_count,'table_count':table_count,'equation_count':eq_count,'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'step93_report.json',BASE/'step83_report.json',BASE/'step84_report.json',BASE/'step88_report.json',BASE/'step89_report.json',BASE/'step66_report.json']},'missing_explicit_intext_citations':missing,'author_fields_incomplete':True,'reference_final_verification_pending':True,'docx_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
(OUT/'MANUSCRIPT_AUDIT.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2));print('DOCX',out)
