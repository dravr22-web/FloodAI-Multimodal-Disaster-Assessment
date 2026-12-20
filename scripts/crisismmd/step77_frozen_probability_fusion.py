#!/usr/bin/env python3
"""Step 77: frozen Step74/75 validation probabilities and transparent late fusion.

NEVER opens a Step73 test manifest; NEVER trains or updates model weights.
Commands: --preflight, --extract, --fuse, --verify, --self-test.
Run --extract then --fuse then --verify. Python 3.11, torch 2.3, transformers 4.42,
timm 1.0.7, huggingface_hub 0.36 supported.
"""
import argparse, csv, hashlib, json, math, os, random, sys, time
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

LABELS=['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
'missing_or_found_people','not_humanitarian','other_relevant_information',
'rescue_volunteering_or_donation_effort','vehicle_damage']
N=4504
VAL_EVENT='hurricane_irma'
TEST_EVENT='srilanka_floods'
TRAIN_EVENTS={'california_wildfires','hurricane_harvey','hurricane_maria','iraq_iran_earthquake','mexico_earthquake'}
PROB_COLS=['p'+str(i) for i in range(8)]

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def jread(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def jsave(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.partial');t.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8');t.replace(p)
def csvread(p):
 with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvsave(p,rows,keys):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.partial')
 with t.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 t.replace(p)
def identity(x):return (x['event'],str(x['tweet_id']),str(x['image_id']))
def inputs(root):
 lock=root/'results'/'step73_crisismmd_event_lock'
 text=root/'results'/'step74_crisismmd_text_baseline'
 image=root/'results'/'step75_crisismmd_image_baseline'
 manifest=lock/'humanitarian_validation.csv'
 lreport=lock/'step73_report.json'; li=lock/'step73_integrity.json'
 tr=text/'step74_report.json';ir=image/'step75_report.json'
 tp=text/'best_validation_predictions.csv';ip=image/'best_validation_predictions.csv'
 files=[manifest,lreport,li,tr,ir,tp,ip,text/'best_checkpoint'/'config.json',text/'tokenizer'/'tokenizer_config.json',image/'best_checkpoint.pt']
 for f in files:
  if not f.is_file():raise RuntimeError('Missing required locked source: '+str(f))
 lr=jread(lreport);it=jread(li); t=jread(tr);im=jread(ir)
 if lr.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED' or lr.get('validation_event')!=VAL_EVENT or lr.get('test_event')!=TEST_EVENT or set(lr.get('train_events',[]))!=TRAIN_EVENTS:
  raise RuntimeError('Step73 event partition has changed')
 for fn,p in [('step73_report.json',lreport),('humanitarian_validation.csv',manifest)]:
  if it.get('locked_files_sha256',{}).get(fn)!=sha(p):raise RuntimeError('Step73 SHA mismatch: '+fn)
 if t.get('status')!='TRAINING_COMPLETE' or im.get('status')!='TRAINING_COMPLETE':raise RuntimeError('Baselines not complete')
 for r in (t,im):
  if r.get('reserved_test_accessed') is not False:raise RuntimeError('Baseline has accessed reserved test')
  prov=r.get('provenance',{})
  if prov.get('validation_csv_sha256')!=sha(manifest) or prov.get('step73_report_sha256')!=sha(lreport):raise RuntimeError('Baseline/manifest mismatch')
  if prov.get('validation_event')!=VAL_EVENT:raise RuntimeError('Baseline wrong validation event')
  if r.get('labels')!=LABELS:raise RuntimeError('Baseline label mapping differs')
 rows=csvread(manifest)
 if len(rows)!=N or any(r.get('event')!=VAL_EVENT or r.get('task')!='humanitarian' or r.get('split')!='validation' or r.get('label') not in LABELS for r in rows):raise RuntimeError('Manifest record/label/event discrepancy')
 if len(set(map(identity,rows)))!=N:raise RuntimeError('Duplicate manifest identity')
 for f in (tp,ip):
  preds=csvread(f)
  if len(preds)!=N or len(set(map(identity,preds)))!=N:raise RuntimeError('Saved baseline prediction count/identity discrepancy: '+str(f))
  match={identity(x):x for x in preds}
  for row in rows:
   k=identity(row)
   if k not in match or match[k]['true_label']!=row['label']:raise RuntimeError('Prediction alignment/ground truth mismatch: '+str(f))
 # Check checkpoint hashes if recorded (avoid loading untrusted checkpoints until checked).
 for folder,names in ((text,['step74_integrity.json']),(image,['step75_integrity.json'])):
  meta=folder/names[0]
  if meta.exists():
   d=jread(meta).get('files_sha256',{})
   for name in ('step74_report.json','step75_report.json','best_checkpoint.pt'):
    if name in d and (folder/name).is_file() and sha(folder/name)!=d[name]:raise RuntimeError('Checkpoint provenance mismatch: '+name)
 return {'rows':rows,'lock':lock,'text':text,'image':image,
  'base':root/'datasets'/'CrisisMMD_v2'/'hf_snapshot',
  'source_hashes':{str(f.relative_to(root)):sha(f) for f in [manifest,lreport,li,tr,ir,tp,ip,image/'best_checkpoint.pt']},
  'text_report':t,'image_report':im,'text_pred':tp,'image_pred':ip}

def prepare(root):
 import torch
 import numpy as np
 torch.manual_seed(42);random.seed(42);np.random.seed(42)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
 print('torch:',torch.__version__,'CUDA:',torch.cuda.is_available())
 if torch.cuda.is_available():print('GPU:',torch.cuda.get_device_name(0))

def metrics(y,p):
 from sklearn.metrics import precision_recall_fscore_support,confusion_matrix,accuracy_score,log_loss
 import numpy as np
 y=np.asarray(y,dtype=np.int64);p=np.asarray(p,dtype=np.float64)
 if p.shape!=(len(y),8) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-4):raise RuntimeError('Invalid eight-class probabilities')
 pred=p.argmax(1)
 precision,recall,f1,sup=precision_recall_fscore_support(y,pred,labels=list(range(8)),zero_division=0)
 return {'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
  'macro_f1':float(f1.mean()),'weighted_f1':float((f1*sup).sum()/len(y)),
  'nll':float(log_loss(y,p,labels=list(range(8)))),
  'brier_multiclass':float(np.mean(np.sum((p-np.eye(8)[y])**2,axis=1))),
  'per_class':{label:{'support':int(sup[i]),'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i])} for i,label in enumerate(LABELS)},
  'confusion_matrix':confusion_matrix(y,pred,labels=list(range(8))).tolist(),'confusion_matrix_labels':LABELS}

def probrow(row,prob):
 return {'event':row['event'],'tweet_id':row['tweet_id'],'image_id':row['image_id'],
  'group_id':row['group_id'],'true_label':row['label'],
  'predicted_label':LABELS[int(prob.argmax())],**{c:format(float(prob[i]),'.10g') for i,c in enumerate(PROB_COLS)}}

def extract_text(d,args,out):
 import numpy as np,torch
 from torch.utils.data import Dataset,DataLoader
 from transformers import AutoTokenizer,AutoModelForSequenceClassification
 class TextDataset(Dataset):
  def __len__(self):return len(d['rows'])
  def __getitem__(self,i):return d['rows'][i]['tweet_text']
 tokenizer=AutoTokenizer.from_pretrained(str(d['text']/'tokenizer'),local_files_only=True)
 model=AutoModelForSequenceClassification.from_pretrained(str(d['text']/'best_checkpoint'),local_files_only=True)
 if model.config.num_labels!=8 or model.config.id2label!={i:lab for i,lab in enumerate(LABELS)}:raise RuntimeError('Text checkpoint label mapping mismatch')
 def collate(x):return tokenizer(x,padding=True,truncation=True,max_length=d['text_report']['max_length'],return_tensors='pt')
 loader=DataLoader(TextDataset(),batch_size=args.text_batch,shuffle=False,num_workers=0,collate_fn=collate)
 device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device).eval();vals=[]
 with torch.inference_mode():
  for ix,batch in enumerate(loader):
   batch={k:v.to(device) for k,v in batch.items()}
   logits=model(**batch).logits.float();vals.append(torch.softmax(logits,dim=-1).cpu().numpy())
   if (ix+1)%50==0:print('Text batches',ix+1,'/',len(loader),flush=True)
 prob=np.concatenate(vals,axis=0)
 csvsave(out/'text_validation_probabilities.csv',[probrow(r,p) for r,p in zip(d['rows'],prob)],['event','tweet_id','image_id','group_id','true_label','predicted_label']+PROB_COLS)
 del model
 if torch.cuda.is_available():torch.cuda.empty_cache()
 return prob

def extract_image(d,args,out):
 import torch,numpy as np,timm
 from torch.utils.data import Dataset,DataLoader
 from PIL import Image
 from torchvision import transforms as T
 from torchvision.transforms import InterpolationMode
 # torch >=2.3: weights_only=True supported; checkpoint contains tensors and plain metadata
 ckpt=torch.load(d['image']/'best_checkpoint.pt',map_location='cpu',weights_only=True)
 if ckpt.get('labels')!=LABELS or ckpt.get('num_classes')!=8 or ckpt.get('image_size')!=d['image_report']['image_size'] or ckpt.get('model_name')!=d['image_report']['architecture']:
  raise RuntimeError('Swin-T checkpoint architecture or labels do not match Step75 report')
 size=int(ckpt['image_size']);tf=T.Compose([T.Resize(round(size*256/224),interpolation=InterpolationMode.BICUBIC),T.CenterCrop(size),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
 class Img(Dataset):
  def __len__(self):return len(d['rows'])
  def __getitem__(self,i):
   row=d['rows'][i]; p=d['base']/row['image_path']
   if not p.is_file():raise RuntimeError('Missing val image: '+str(p))
   with Image.open(p) as im:return tf(im.convert('RGB'))
 loader=DataLoader(Img(),batch_size=args.image_batch,shuffle=False,num_workers=args.workers,pin_memory=torch.cuda.is_available())
 model=timm.create_model(ckpt['model_name'],pretrained=False,num_classes=8)
 model.load_state_dict(ckpt['model_state_dict'],strict=True)
 device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device).eval();vals=[]
 with torch.inference_mode():
  for ix,x in enumerate(loader):
   logits=model(x.to(device)).float();vals.append(torch.softmax(logits,dim=-1).cpu().numpy())
   if (ix+1)%50==0:print('Image batches',ix+1,'/',len(loader),flush=True)
 prob=np.concatenate(vals,axis=0)
 csvsave(out/'image_validation_probabilities.csv',[probrow(r,p) for r,p in zip(d['rows'],prob)],['event','tweet_id','image_id','group_id','true_label','predicted_label']+PROB_COLS)
 del model
 if torch.cuda.is_available():torch.cuda.empty_cache()
 return prob

def load_probs(file,rows):
 import numpy as np
 data=csvread(file)
 if len(data)!=len(rows):raise RuntimeError('Probability records count mismatch: '+str(file))
 index={}
 for r in data:
  k=identity(r)
  if k in index:raise RuntimeError('Duplicate probability identity '+str(k))
  index[k]=r
 ret=[]
 for r in rows:
  x=index.get(identity(r))
  if not x or x['true_label']!=r['label'] or x['group_id']!=r['group_id']:raise RuntimeError('Probability alignment failed')
  ret.append([float(x[c]) for c in PROB_COLS])
 probs=np.array(ret,dtype=np.float64)
 if probs.shape!=(len(rows),8) or not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(1),1,atol=2e-5):raise RuntimeError('Invalid saved probabilities')
 return probs

def compare_baseline_inference(d,out):
 import numpy as np
 y=np.array([LABELS.index(r['label']) for r in d['rows']])
 result={}
 for task,path in (('text',d['text_pred']),('image',d['image_pred'])):
  orig={identity(x):x for x in csvread(path)}
  a=load_probs(out/f'{task}_validation_probabilities.csv',d['rows']).argmax(1)
  b=np.array([LABELS.index(orig[identity(r)]['predicted_label']) for r in d['rows']])
  diff=int((a!=b).sum());result[task]={'argmax_disagreements_with_step'+('74' if task=='text' else '75'):diff,'rate':diff/len(y)}
  if diff>max(25,int(.01*len(y))):raise RuntimeError(f'{task} frozen checkpoint differs too much from saved baseline argmax: {diff} records; check preprocessing/checkpoint')
 return result

def extract(d,args,out):
 if (out/'step77_report.json').exists():raise RuntimeError('Step77 final report already exists, refusing overwrite')
 out.mkdir(parents=True,exist_ok=True)
 prepare(args.root)
 steps=[]
 for name,fn in [('text',extract_text),('image',extract_image)]:
  p=out/f'{name}_validation_probabilities.csv'
  if p.is_file():
   load_probs(p,d['rows']);print('Already complete, verified:',p)
  else:
   print('Extracting',name,'on validation ONLY...',flush=True);fn(d,args,out)
  steps.append(name)
 verify_replay=compare_baseline_inference(d,out)
 jsave(out/'step77_extraction_status.json',{'status':'VALIDATION_PROBABILITIES_EXTRACTED','timestamp_utc':datetime.now(timezone.utc).isoformat(),
   'n':N,'model_training_performed':False,'test_accessed':False,'checkpoint_replay':verify_replay,
   'source_sha256':d['source_hashes'],'text_prob_sha256':sha(out/'text_validation_probabilities.csv'),
   'image_prob_sha256':sha(out/'image_validation_probabilities.csv')})
 print('Extraction complete. Run --fuse next. Replay differences:',verify_replay)

def fuse(d,args,out):
 import numpy as np
 tpath=out/'text_validation_probabilities.csv';ipath=out/'image_validation_probabilities.csv'
 if not tpath.exists() or not ipath.exists():raise RuntimeError('Run --extract first')
 if (out/'step77_report.json').exists():raise RuntimeError('Step77 already finalized; refusing to retune/overwrite')
 status=jread(out/'step77_extraction_status.json')
 if status.get('source_sha256')!=d['source_hashes'] or status.get('text_prob_sha256')!=sha(tpath) or status.get('image_prob_sha256')!=sha(ipath):raise RuntimeError('Probability/source integrity mismatch')
 text=load_probs(tpath,d['rows']);img=load_probs(ipath,d['rows']);y=np.array([LABELS.index(r['label']) for r in d['rows']])
 # Predeclared coarse grid. Selection on this same validation event => selection-optimistic,
 # NOT a fair independent performance estimate. No test evaluation here.
 alpha_values=[0.,.25,.5,.75,1.]
 rows=[];best=(-1.,float('-inf'));chosen=None
 for a in alpha_values:
  blend=a*text+(1.-a)*img
  m=metrics(y,blend)
  # Tie: prefer 0.5 (simpler balanced combination) then text if tied.
  row={'text_weight':a,'image_weight':1.-a,'accuracy':m['accuracy'],
       'macro_f1':m['macro_f1'],'weighted_f1':m['weighted_f1'],
       'nll_uncalibrated':m['nll'],'brier_uncalibrated':m['brier_multiclass']}
  rows.append(row)
  criterion=(m['macro_f1'],-abs(a-.5))
  if criterion>best:best=criterion;chosen=a
 csvsave(out/'step77_fusion_grid.csv',rows,list(rows[0]))
 win=chosen*text+(1.-chosen)*img
 wm=metrics(y,win)
 csvsave(out/'step77_selected_fusion_validation_predictions.csv',
  [probrow(r,p) for r,p in zip(d['rows'],win)],
  ['event','tweet_id','image_id','group_id','true_label','predicted_label']+PROB_COLS)
 jsave(out/'step77_report.json',{'stage':77,'status':'VALIDATION_LATE_FUSION_COMPLETE','timestamp_utc':datetime.now(timezone.utc).isoformat(),
  'n_validation':N,'validation_event':VAL_EVENT,'test_event_reserved':TEST_EVENT,'test_accessed':False,
  'no_training':True,'frozen_text_model':True,'frozen_image_model':True,
  'fusion_rule':'p = alpha * p_text + (1-alpha) * p_image',
  'predeclared_alpha_grid':alpha_values,'selected_text_weight':chosen,
  'selection_metric':'validation_macro_f1','selected_validation_metrics':wm,
  'text_validation_metrics_from_frozen_logits':metrics(y,text),
  'image_validation_metrics_from_frozen_logits':metrics(y,img),
  'checkpoint_replay':status['checkpoint_replay'],
  'source_sha256':d['source_hashes'],'probability_files_sha256':{'text':sha(tpath),'image':sha(ipath)},
  'important_limits':['The SAME Hurricane Irma validation set selected the alpha and supplied its reported score. The fusion metric is selection-optimistic, not independent evidence of improvement.',
   'No Sri Lanka evaluation occurred. The test cohort is prospectively locked but annotations previously visible.',
   'All probability metrics are from uncalibrated softmax outputs. No calibrated confidence or uncertainty claim.',
   'Single-seed frozen baselines; one validation event; rare-class instability; no cross-lingual evaluation.',
   'These results are probability-level late fusion, not attention-based or end-to-end multimodal fusion.']})
 tracked=['step77_report.json','step77_extraction_status.json','text_validation_probabilities.csv','image_validation_probabilities.csv',
 'step77_fusion_grid.csv','step77_selected_fusion_validation_predictions.csv']
 jsave(out/'step77_integrity.json',{'stage':77,'files_sha256':{n:sha(out/n) for n in tracked}})
 print('Fusion complete. Selected alpha:',chosen,'validation macro F1:',wm['macro_f1'])
 print('This is VALIDATION-SELECTED, not an unbiased performance claim. Test unaccessed.')
 print('Report:',out/'step77_report.json')

def verify(d,out):
 r=jread(out/'step77_report.json');it=jread(out/'step77_integrity.json')
 if r.get('status')!='VALIDATION_LATE_FUSION_COMPLETE' or r.get('test_accessed') is not False or r.get('source_sha256')!=d['source_hashes']:raise RuntimeError('Step77 status/provenance invalid')
 for n,s in it.get('files_sha256',{}).items():
  if sha(out/n)!=s:raise RuntimeError('Step77 hash mismatch: '+n)
 if len(it.get('files_sha256',{}))!=6:raise RuntimeError('Incomplete integrity manifest')
 for n in ('text_validation_probabilities.csv','image_validation_probabilities.csv','step77_selected_fusion_validation_predictions.csv'):
  load_probs(out/n,d['rows'])
 print('PASS: Step77 files, sources, validation identity, probabilities, reserved-test status')

def selftest():
 import numpy as np
 y=np.array([0,1,0,1]);a=np.array([[.9,.1]+[0]*6,[.1,.9]+[0]*6,[.9,.1]+[0]*6,[.9,.1]+[0]*6]);b=np.array([[.1,.9]+[0]*6,[.9,.1]+[0]*6,[.1,.9]+[0]*6,[.1,.9]+[0]*6]);m=metrics(y,.5*a+.5*b)
 assert m['n']==4 and 'macro_f1' in m and 0<=m['macro_f1']<=1
 print('PASS: probability, metric and fusion numerical self-test')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 a=p.add_mutually_exclusive_group(required=True)
 for x in ('preflight','extract','fuse','verify','self-test'):a.add_argument('--'+x,action='store_true')
 p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
 p.add_argument('--text-batch',type=int,default=16)
 p.add_argument('--image-batch',type=int,default=8)
 p.add_argument('--workers',type=int,default=0,help='0 recommended on Windows')
 args=p.parse_args()
 try:
  if args.self_test:selftest();return
  d=inputs(args.root)
  out=args.root/'results'/'step77_crisismmd_frozen_fusion'
  if args.preflight:
   prepare(args.root);print('PASS: locked manifests, model provenance, validation records',len(d['rows']));return
  if args.extract:extract(d,args,out)
  elif args.fuse:fuse(d,args,out)
  elif args.verify:verify(d,out)
 except Exception as exc:
  print('STEP77 FAILED:',repr(exc),file=sys.stderr)
  sys.exit(1)
if __name__=='__main__':main()
