#!/usr/bin/env python3
"""Step93: One-time frozen Sri Lanka evaluation for CrisisMMD humanitarian 8-class model.

Run modes: --self-test | --preflight | --infer | --score | --verify

- --infer validates locked SHA-256, reads test identity/text/image_path ONLY (not label),
  computes frozen Step74/75 probabilities on all original 1022 examples, saves immutable predictions.
- --score ONLY AFTER inference, loads ground truth, creates fixed metrics + figures and
  predefined contamination-flag descriptive sensitivity summaries. Never tunes the model.
- --verify hashes all outputs. Never overwrites a successful evaluation.

No administrative approvals are introduced. Scientific caveats are recorded, not hidden.
"""
import argparse,csv,hashlib,json,os,random,sys,math,traceback
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone

LABELS=['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
'missing_or_found_people','not_humanitarian','other_relevant_information',
'rescue_volunteering_or_donation_effort','vehicle_damage']
TEST_N=1022
DIR='step93_crisismmd_srilanka_one_time_evaluation'
SRC={
 'test_manifest':'results/step73_crisismmd_event_lock/humanitarian_test.csv',
 'step87_report':'results/step87_crisismmd_one_time_protocol_lock/step87_report.json',
 'step87_integrity':'results/step87_crisismmd_one_time_protocol_lock/step87_integrity.json',
 'step91_report':'results/step91_crisismmd_contamination_protocol_lock/step91_report.json',
 'step91_flags':'results/step91_crisismmd_contamination_protocol_lock/step91_record_flags.csv',
 'step92_report':'results/step92_crisismmd_review_readiness/step92_report.json',
 'step74_report':'results/step74_crisismmd_text_baseline/step74_report.json',
 'step75_report':'results/step75_crisismmd_image_baseline/step75_report.json',
 'text_weights':'results/step74_crisismmd_text_baseline/best_checkpoint/model.safetensors',
 'text_config':'results/step74_crisismmd_text_baseline/best_checkpoint/config.json',
 'tokenizer_config':'results/step74_crisismmd_text_baseline/tokenizer/tokenizer_config.json',
 'image_weights':'results/step75_crisismmd_image_baseline/best_checkpoint.pt',
}
TEST_MANIFEST_SHA='3140869d3e0bae207e81c25b55115f0a9695e96157f110a84c5918470a532c54'
TEXT_WEIGHTS_SHA='6f01fd322074e557b4e30d513dac1de79eb40cab9fa5a8f195afd14eac74ca6d'
IMAGE_WEIGHTS_SHA='58aa63ced287582e8ce49fc7fa831eaec14f1108955770c9bc18335a23ea8da4'

def need(v,msg):
 if not v:raise RuntimeError(msg)
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def loadj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def savej(p,obj):
 Path(p).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def loadcsv(p):
 with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savecsv(p,cols,rows):
 with Path(p).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='raise');w.writeheader();w.writerows(rows)
def paths(root):return {k:root/v for k,v in SRC.items()}
def checked_sources(root,read_test=False):
 p=paths(root)
 for k,x in p.items():need(x.is_file(),f'Missing required Step93 input {k}: {x}')
 dig={k:sha(x) for k,x in p.items()}
 for key,ref in [('test_manifest',TEST_MANIFEST_SHA),('text_weights',TEXT_WEIGHTS_SHA),('image_weights',IMAGE_WEIGHTS_SHA)]:
  need(dig[key]==ref,f'FROZEN SHA-256 MISMATCH for {key}. Do not change checkpoint/data.')
 r87=loadj(p['step87_report']);r91=loadj(p['step91_report']);r92=loadj(p['step92_report']);r74=loadj(p['step74_report']);r75=loadj(p['step75_report'])
 need(r87.get('status')=='FINAL_EVALUATION_PROTOCOL_LOCKED_TEST_NOT_RUN','Step87 protocol status mismatch')
 need(r87.get('frozen_text_checkpoint_sha256')==TEXT_WEIGHTS_SHA and r87.get('frozen_image_checkpoint_sha256')==IMAGE_WEIGHTS_SHA,'Step87 model provenance mismatch')
 need(r87.get('text_weight')==.75 and r87.get('image_weight')==.25 and r87.get('primary_probabilities')=='uncalibrated','Frozen fusion rule mismatch')
 need(r74.get('labels')==r75.get('labels')==LABELS,'Label order mismatch')
 need(r74.get('max_length')==128 and r75.get('image_size')==224,'Preprocessing mismatch')
 need(r75.get('architecture')=='swin_tiny_patch4_window7_224.ms_in1k','Image architecture mismatch')
 need(r91.get('status')=='CONTAMINATION_HANDLING_PLAN_FROZEN_REVIEW_PENDING','Step91 missing')
 need(r91.get('original_test_size')==TEST_N and r91.get('test_records_excluded')==0,'Step91 frozen population changed')
 need(r92.get('status')=='REVIEW_DECISIONS_VALIDATED_TEST_HELD','Step92 status mismatch')
 need(r87.get('reserved_event')=='srilanka_floods','Unexpected target event')
 # Verify Step87 integrity record without importing the obsolete administrative execution hold.
 i87=loadj(p['step87_integrity'])
 for name,d in i87.get('files_sha256',{}).items():
  target=p['step87_report'].parent/name
  need(target.is_file() and sha(target)==d,'Step87 integrity mismatch: '+name)
 # Access to test manifest contents is strictly deferred until requested; preflight only hashes.
 return p,dig

def read_manifest(p,include_labels=False):
 # Note: CSV source physically holds label column. --infer explicitly discards it.
 records=[]; seen=set()
 with Path(p).open('r',encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f)
  must={'split','task','event','tweet_id','image_id','group_id','image_path','tweet_text','label'}
  need(must.issubset(set(reader.fieldnames or [])),'Step73 test manifest schema differs')
  for row in reader:
   need(row['split']=='test' and row['task']=='humanitarian' and row['event']=='srilanka_floods','Unexpected test split/event')
   ident=(row['tweet_id'],row['image_id']);need(all(ident) and ident not in seen,'Duplicate or blank test identity')
   seen.add(ident)
   raw=row['image_path'].replace('\\','/');pp=PurePosixPath(raw)
   need(raw.startswith('data_image/') and not pp.is_absolute() and '..' not in pp.parts,'Unsafe test image path')
   rec={k:row[k] for k in ('split','event','tweet_id','image_id','group_id','image_path','tweet_text')}
   if include_labels:
    need(row['label'] in LABELS,'Unknown test ground-truth label')
    rec['label']=row['label']
   records.append(rec)
 need(len(records)==TEST_N,f'Expected {TEST_N} test rows, got {len(records)}')
 return records

def softmax_matrix(logits):
 import numpy as np
 arr=np.asarray(logits,dtype=np.float64);need(arr.ndim==2 and arr.shape[1]==8,'Unexpected logits shape')
 exp=np.exp(arr-arr.max(axis=1,keepdims=True));return exp/exp.sum(axis=1,keepdims=True)

def load_image_model(path,device):
 import timm,torch
 # Pretrained=False: never download a different backbone, load exact best checkpoint.
 net=timm.create_model('swin_tiny_patch4_window7_224.ms_in1k',pretrained=False,num_classes=8)
 try:ckpt=torch.load(path,map_location='cpu',weights_only=True)
 except TypeError:raise RuntimeError('Upgrade to a PyTorch release supporting torch.load(weights_only=True)')
 need(isinstance(ckpt,dict) and 'model_state_dict' in ckpt,'Invalid Step75 checkpoint format')
 need(ckpt.get('model_name')=='swin_tiny_patch4_window7_224.ms_in1k','Step75 checkpoint model name differs')
 need(ckpt.get('image_size')==224,'Step75 image size mismatch')
 if 'labels' in ckpt:need(ckpt['labels']==LABELS,'Step75 class order mismatch')
 net.load_state_dict(ckpt['model_state_dict'],strict=True)
 return net.to(device).eval()

def preflight(root):
 p,d=checked_sources(root)
 print('PRE-FLIGHT PASS: original model/checkpoint hash, frozen fusion and 1022-manifest SHA verified.')
 for k in ('test_manifest','text_weights','image_weights'):print(k,d[k])
 try:
  import torch,timm,transformers,numpy,PIL,sklearn
  print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')
  print('PyTorch',torch.__version__,'timm',timm.__version__,'Transformers',transformers.__version__)
 except ImportError as e:raise RuntimeError(f'Missing dependency in flood_ai: {e}') from e
 print('Test manifest DATA, including labels, not opened by preflight. Execution requires --infer.')

def infer(root,batch_size,allow_cpu):
 import torch,numpy as np,timm
 from PIL import Image,ImageFile
 from torchvision import transforms as T
 from torchvision.transforms import InterpolationMode
 from transformers import AutoTokenizer,AutoModelForSequenceClassification
 from torch.utils.data import Dataset,DataLoader
 need(batch_size>0 and batch_size<=32,'Choose batch size from 1 to 32')
 need(torch.cuda.is_available() or allow_cpu,'CUDA unavailable; explicit --allow-cpu required')
 torch.manual_seed(42);np.random.seed(42);random.seed(42)
 try:torch.backends.cudnn.benchmark=False
 except Exception:pass
 p,d=checked_sources(root)
 out=root/'results'/DIR
 need(not out.exists() or not any(out.iterdir()),'One-time inference output already exists. Refusing to overwrite or re-run. --verify instead.')
 # --infer intentionally does not materialize the label field.
 rows=read_manifest(p['test_manifest'],include_labels=False)
 imgroot=root/'datasets'/'CrisisMMD_v2'/'hf_snapshot'
 need(imgroot.is_dir(),'Missing CrisisMMD images: '+str(imgroot))
 for row in rows:need((imgroot/row['image_path']).is_file(),'Missing test image: '+row['image_path'])
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
 ImageFile.LOAD_TRUNCATED_IMAGES=False
 tokenizer=AutoTokenizer.from_pretrained(str(p['tokenizer_config'].parent),local_files_only=True,use_fast=True)
 text_net=AutoModelForSequenceClassification.from_pretrained(str(p['text_config'].parent),local_files_only=True).to(device).eval()
 need(text_net.config.num_labels==8,'Text checkpoint num_labels is not eight')
 if hasattr(text_net.config,'id2label'):
  labels=[text_net.config.id2label.get(i,text_net.config.id2label.get(str(i))) for i in range(8)]
  need(labels==LABELS,'Text checkpoint class-order mismatch')
 image_net=load_image_model(p['image_weights'],device)
 tf=T.Compose([T.Resize(256,interpolation=InterpolationMode.BICUBIC),T.CenterCrop(224),
     T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
 class ImgDS(Dataset):
  def __len__(self):return len(rows)
  def __getitem__(self,i):
   with Image.open(imgroot/rows[i]['image_path']) as im:t=tf(im.convert('RGB'))
   return t
 loader=DataLoader(ImgDS(),batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=(device.type=='cuda'))
 # Output directory is only created once all inputs and model loads have succeeded.
 out.mkdir(parents=True,exist_ok=False)
 (out/'inference_started.json').write_text(json.dumps({'stage':93,'created_utc':utc(),
   'status':'INFERENCE_STARTED','test_labels_used':False,'data_hash':d['test_manifest']},indent=2)+'\n',encoding='utf-8')
 try:
  pred=[];offset=0
  with torch.inference_mode():
   for i,images in enumerate(loader):
    batchrows=rows[offset:offset+len(images)];offset+=len(images)
    inputs=tokenizer([r['tweet_text'] for r in batchrows],return_tensors='pt',padding=True,truncation=True,max_length=128)
    inputs={k:v.to(device) for k,v in inputs.items()}
    text_prob=torch.softmax(text_net(**inputs).logits.float(),dim=-1).cpu().numpy()
    img_prob=torch.softmax(image_net(images.to(device)).float(),dim=-1).cpu().numpy()
    fusion=.75*text_prob+.25*img_prob
    for r,pt,pi,pf in zip(batchrows,text_prob,img_prob,fusion):
     record={k:r[k] for k in ('event','tweet_id','image_id')}
     for name,prob in [('text',pt),('image',pi),('fusion',pf)]:
      for j,x in enumerate(prob):record[f'{name}_p{j}']=format(float(x),'.12g')
     pred.append(record)
    print(f'Inference {offset}/{TEST_N}',flush=True)
  need(len(pred)==TEST_N,'Incomplete inference')
  cols=['event','tweet_id','image_id']+[f'{m}_p{i}' for m in ('text','image','fusion') for i in range(8)]
  outfile=out/'step93_frozen_predictions.csv';savecsv(outfile,cols,pred)
  prov={'stage':93,'status':'FROZEN_TEST_PREDICTIONS_LOCKED','created_utc':utc(),
   'dataset':'CrisisMMD humanitarian Sri Lanka flood event','records':TEST_N,
   'model':'Step74 XLM-R + Step75 Swin-T','fusion_text_weight':.75,'fusion_image_weight':.25,
   'no_temperature_scaling':True,'labels_read_by_inference':False,'training_performed':False,
   'source_sha256':d,'predictions_sha256':sha(outfile),
   'limitations':['Original publisher annotations historically visible','Potential shared-content candidates in Step88/89 remain unresolved',
   'One target disaster event only; not cross-lingual evaluation or attention-based fusion']}
  savej(out/'step93_prediction_lock.json',prov)
  print('PREDICTIONS FROZEN:',outfile,'SHA-256:',prov['predictions_sha256'])
  print('NEXT: python step93_frozen_srilanka_evaluation.py --score')
 except Exception as e:
  savej(out/'step93_inference_error.json',{'error':repr(e),'traceback':traceback.format_exc(),'created_utc':utc()})
  raise

def metric(gold,prob):
 import numpy as np
 from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,accuracy_score
 n=len(gold);need(n>0,'Empty metric subset')
 y=np.asarray(gold,dtype=np.int64);p=np.asarray(prob,dtype=np.float64)
 need(p.shape==(n,8) and np.all(np.isfinite(p)),'Invalid probability shape/nonfinite')
 need(np.max(np.abs(p.sum(axis=1)-1))<1e-5,'Probabilities do not sum to one')
 pred=p.argmax(axis=1);pr,re,f1,support=precision_recall_fscore_support(y,pred,labels=list(range(8)),zero_division=0)
 conf=p.max(axis=1);correct=(pred==y).astype(float)
 ece=0.;bins=[]
 for i in range(10):
  low=i/10;high=(i+1)/10
  mask=(conf>=low)&(conf<high if i<9 else conf<=high)
  count=int(mask.sum());acc=float(correct[mask].mean()) if count else None;mean=float(conf[mask].mean()) if count else None
  if count:ece+=count/n*abs(acc-mean)
  bins.append({'low':low,'high':high,'n':count,'accuracy':acc,'confidence':mean})
 truep=np.maximum(p[np.arange(n),y],1e-12)
 brier=float(np.mean(np.sum((p-np.eye(8)[y])**2,axis=1)))
 return {'n':n,'accuracy':float(accuracy_score(y,pred)),
  'macro_f1':float(f1.mean()),'weighted_f1':float(np.average(f1,weights=support)),
  'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),
  'nll':float(-np.log(truep).mean()),'brier_multiclass':brier,'ece_10_bins':float(ece),
  'mean_confidence':float(conf.mean()),'confusion_matrix':confusion_matrix(y,pred,labels=list(range(8))).tolist(),
  'per_class':[{'label':LABELS[i],'support':int(support[i]),'precision':float(pr[i]),
    'recall':float(re[i]),'f1':float(f1[i])} for i in range(8)],'confidence_bins':bins}

def read_flags(file):
 # The flags from Step91 were defined before test inference; only declared flags used.
 flags={}
 for r in loadcsv(file):
  if r['split']!='test':continue
  key=(r['tweet_id'],r['image_id']);need(key not in flags,'Duplicate Step91 test flag identity')
  flags[key]={'any_candidate':str(r.get('all','0'))=='1','literal':str(r.get('literal','0'))=='1'}
 need(len(flags)==12,'Expected precisely 12 flagged Step91 test records')
 need(sum(x['literal'] for x in flags.values())==4,'Expected four literal flagged Step91 test records')
 return flags

def plotfig(out,model,cm,bins):
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(9,7));obj=ax.imshow(np.asarray(cm),cmap='Blues')
 ax.set_xticks(range(8),[str(i) for i in range(8)]);ax.set_yticks(range(8),[str(i) for i in range(8)])
 ax.set_xlabel('Predicted class ID');ax.set_ylabel('True class ID')
 ax.set_title(f'{model.title()} — Sri Lanka test confusion matrix')
 for i in range(8):
  for j in range(8):ax.text(j,i,cm[i][j],ha='center',va='center',fontsize=8)
 fig.colorbar(obj,ax=ax,label='Count');fig.tight_layout();fig.savefig(out/f'step93_{model}_confusion_matrix.png',dpi=190);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,6));x=[b['confidence'] for b in bins if b['n']];y=[b['accuracy'] for b in bins if b['n']]
 ax.scatter(x,y);ax.plot([0,1],[0,1],linestyle='--',color='gray');ax.set_xlim(0,1);ax.set_ylim(0,1)
 ax.set_xlabel('Mean confidence');ax.set_ylabel('Observed accuracy');ax.set_title(f'{model.title()} reliability (10 bins)')
 fig.tight_layout();fig.savefig(out/f'step93_{model}_reliability.png',dpi=190);plt.close(fig)

def score(root,bootstrap):
 import numpy as np
 p,d=checked_sources(root)
 out=root/'results'/DIR
 lockfile=out/'step93_prediction_lock.json';predfile=out/'step93_frozen_predictions.csv'
 need(lockfile.is_file() and predfile.is_file(),'Run --infer first, and do not alter its predictions')
 need(not (out/'step93_report.json').exists(),'One-time scores already exist; refusing to overwrite')
 lock=loadj(lockfile)
 need(lock['status']=='FROZEN_TEST_PREDICTIONS_LOCKED','Inference was not completed')
 need(sha(predfile)==lock['predictions_sha256'],'Prediction file changed since frozen inference')
 need(lock.get('source_sha256')==d,'Frozen inputs changed after inference')
 raw=read_manifest(p['test_manifest'],include_labels=True)
 rows=loadcsv(predfile);need(len(rows)==len(raw)==TEST_N,'Prediction/manifest count mismatch')
 labels=[]
 for r,original in zip(rows,raw):
  need((r['tweet_id'],r['image_id'],r['event'])==(original['tweet_id'],original['image_id'],original['event']),
   'FATAL prediction/label row alignment mismatch')
  labels.append(LABELS.index(original['label']))
 flags=read_flags(p['step91_flags'])
 n=len(rows)
 metrics={};sensitivity={};predcols=[];all_probs={}
 for name in ('text','image','fusion'):
  prob=np.asarray([[float(r[f'{name}_p{i}']) for i in range(8)] for r in rows],dtype=np.float64)
  all_probs[name]=prob
  m=metric(labels,prob);metrics[name]={k:v for k,v in m.items() if k!='confidence_bins'}
  metrics[name]['confidence_bins']=m['confidence_bins']
  plotfig(out,name,m['confusion_matrix'],m['confidence_bins'])
  for pc in m['per_class']:predcols.append({'model':name,**pc})
  sensitivity[name]={}
  for tag,keep in [('unflagged_literal',lambda r:not flags.get((r['tweet_id'],r['image_id']),{}).get('literal',False)),
                   ('unflagged_any_candidate',lambda r:not flags.get((r['tweet_id'],r['image_id']),{}).get('any_candidate',False))]:
   idx=[i for i,r in enumerate(rows) if keep(r)]
   subset=metric([labels[i] for i in idx],prob[idx])
   sensitivity[name][tag]={k:v for k,v in subset.items() if k not in ('confidence_bins',)}
  print(name,'accuracy',round(m['accuracy'],5),'macro_F1',round(m['macro_f1'],5),flush=True)
 # paired correctness counts; label outcomes reported descriptive only, no post-test retuning
 fusion_pred=all_probs['fusion'].argmax(axis=1)
 paired={}
 for name in ('text','image'):
  base=all_probs[name].argmax(axis=1);truth=np.asarray(labels)
  paired[f'fusion_vs_{name}']={'fusion_correct_baseline_wrong':int(((fusion_pred==truth)&(base!=truth)).sum()),
   'fusion_wrong_baseline_correct':int(((fusion_pred!=truth)&(base==truth)).sum())}
 rng=np.random.default_rng(42)
 # CIs are record-level within-event descriptive only; no across-event independent inference.
 boots={}
 if bootstrap:
  for name,pb in all_probs.items():
   arr=[]
   for _ in range(1000):
    idx=rng.integers(0,n,size=n)
    arr.append(metric(np.asarray(labels)[idx],pb[idx])['macro_f1'])
   boots[name]={'method':'1000 identity-row bootstrap replicates within single target event; descriptive only',
       'seed':42,'macro_f1_95_interval':[float(np.quantile(arr,.025)),float(np.quantile(arr,.975))]}
 report={'stage':93,'status':'ONE_TIME_FROZEN_SRILANKA_TEST_EVALUATION_COMPLETE','created_utc':utc(),
  'event':'srilanka_floods','test_n':TEST_N,'primary_model':'fusion',
  'primary_protocol':'full-cohort 1022 records, no exclusions, 0.75 text + 0.25 image, no temperature scaling',
  'results':metrics,'predeclared_candidate_sensitivities':sensitivity,'paired_correctness':paired,
  'bootstrap':boots,'dataset_manifest_sha256':d['test_manifest'],'predictions_sha256':sha(predfile),
  'source_sha256':d,'train_performed':False,'fusion_weights_changed':False,'test_tuning_performed':False,
  'limitations':['Sri Lanka is one event and original publisher labels were historically exposed; cannot claim strict blindness.',
   'Step88 flagged 12 potentially overlapping test records, including four literal matches; human review remains unresolved.',
   'Subset metrics are descriptive sensitivity checks, NOT a substitute for the all-record primary result.',
   'Not a test of multilingual transfer, end-to-end attention fusion or humanitarian ranking.',
   'Bootstrap resamples records within one disaster event and cannot quantify across-disaster variability.']}
 savecsv(out/'step93_per_class_metrics.csv',['model','label','support','precision','recall','f1'],predcols)
 flat=[]
 for name,m in metrics.items():
  for key in ('accuracy','macro_f1','weighted_f1','macro_precision','macro_recall','ece_10_bins','nll','brier_multiclass'):
   flat.append({'model':name,'cohort':'full_1022','metric':key,'value':m[key]})
  for cohort,entry in sensitivity[name].items():
   for key in ('accuracy','macro_f1','weighted_f1','ece_10_bins','nll','brier_multiclass'):
    flat.append({'model':name,'cohort':cohort,'metric':key,'value':entry[key]})
 savecsv(out/'step93_all_metrics.csv',['model','cohort','metric','value'],flat)
 savej(out/'step93_report.json',report)
 generated=['step93_report.json','step93_all_metrics.csv','step93_per_class_metrics.csv']
 generated += [f'step93_{name}_{suffix}.png' for name in ('text','image','fusion') for suffix in ('confusion_matrix','reliability')]
 savej(out/'step93_integrity.json',{'stage':93,'source_sha256':d,
  'prediction_lock_sha256':sha(lockfile),'predictions_sha256':sha(predfile),
  'files_sha256':{name:sha(out/name) for name in generated}})
 print('COMPLETE. Report:',out/'step93_report.json','Primary macro-F1:',metrics['fusion']['macro_f1'])

def verify(root):
 p,d=checked_sources(root);out=root/'results'/DIR
 lock=loadj(out/'step93_prediction_lock.json');need(sha(out/'step93_frozen_predictions.csv')==lock['predictions_sha256'],'Frozen predictions modified')
 need(lock['source_sha256']==d,'Inference source changed')
 integrity=out/'step93_integrity.json';need(integrity.is_file(),'Scoring not completed; --score first')
 x=loadj(integrity)
 need(x['source_sha256']==d,'Source SHA drift')
 need(x['prediction_lock_sha256']==sha(out/'step93_prediction_lock.json'),'Prediction lock changed')
 for name,digest in x['files_sha256'].items():need(sha(out/name)==digest,'Output changed: '+name)
 rep=loadj(out/'step93_report.json')
 need(rep['status']=='ONE_TIME_FROZEN_SRILANKA_TEST_EVALUATION_COMPLETE' and rep['test_n']==1022,'Incomplete final result')
 print('STEP93 VERIFIED: final test results, checkpoint/source provenance and predictions SHA-256 match.')

def selftest():
 import numpy as np
 p=softmax_matrix(np.array([[0]*8,[1]+[0]*7],dtype=float));need(p.shape==(2,8) and np.allclose(p.sum(axis=1),1),'Softmax test')
 y=[0,1,2,3,4,5,6,7];probs=np.eye(8)*.9+.1/8
 m=metric(y,probs)
 need(abs(m['accuracy']-1)<1e-12 and m['macro_f1']==1 and m['n']==8,'8-class metric test')
 need(m['brier_multiclass']>=0 and 0<=m['ece_10_bins']<=1,'Calibration test')
 print('STEP93 SELF-TEST PASS: probability and 8-class metric calculations.')

def main():
 ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 actions=ap.add_mutually_exclusive_group(required=True)
 for opt in ('self-test','preflight','infer','score','verify'):actions.add_argument('--'+opt,action='store_true')
 ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
 ap.add_argument('--batch-size',type=int,default=4)
 ap.add_argument('--allow-cpu',action='store_true')
 ap.add_argument('--no-bootstrap',action='store_true',help='Disable optional descriptive 1000-draw bootstrap')
 args=ap.parse_args()
 if args.self_test:selftest()
 elif args.preflight:preflight(args.root)
 elif args.infer:infer(args.root,args.batch_size,args.allow_cpu)
 elif args.score:score(args.root,bootstrap=not args.no_bootstrap)
 elif args.verify:verify(args.root)
if __name__=='__main__':main()
