#!/usr/bin/env python3
"""Step 74: CrisisMMD event-separated TEXT-ONLY humanitarian baseline.

Train/validation only. No access to humanitarian_test.csv, test images, or
any SpaceNet8/Germany data. Requires the immutable Step 73 event lock.

Examples:
 python step74_text_baseline.py --preflight
 python step74_text_baseline.py --train --epochs 4 --batch-size 8 --accum 2
 python step74_text_baseline.py --verify
 python step74_text_baseline.py --self-test
"""
import argparse, csv, hashlib, json, math, os, random, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

LABELS = [
    'affected_individuals', 'infrastructure_and_utility_damage',
    'injured_or_dead_people', 'missing_or_found_people',
    'not_humanitarian', 'other_relevant_information',
    'rescue_volunteering_or_donation_effort', 'vehicle_damage',
]
EXPECTED_TRAIN_EVENTS = {'california_wildfires', 'hurricane_harvey',
                         'hurricane_maria', 'iraq_iran_earthquake',
                         'mexico_earthquake'}
EXPECTED_VALID_EVENT = 'hurricane_irma'
EXPECTED_TEST_EVENT = 'srilanka_floods'

def utc(): return datetime.now(timezone.utc).isoformat()
def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
    temp.replace(path)
def csv_write(path,rows,cols):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)
def read_manifest(p,split):
    with p.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    needed={'split','task','event','tweet_id','image_id','group_id','label','tweet_text'}
    if not rows or not needed.issubset(rows[0]):raise RuntimeError('Invalid/empty Step73 manifest: '+str(p))
    seen=set()
    for n,r in enumerate(rows):
        if r['split']!=split or r['task']!='humanitarian':raise RuntimeError('Wrong split/task in '+str(p))
        if r['label'] not in LABELS:raise RuntimeError('Unexpected humanitarian label: '+r['label'])
        if not r['tweet_text'].strip():raise RuntimeError('Blank text at row '+str(n))
        k=(r['tweet_id'],r['image_id'])
        if k in seen:raise RuntimeError('Duplicate pair within '+split+': '+str(k))
        seen.add(k)
    return rows

def locked_inputs(root):
    lock=root/'results'/'step73_crisismmd_event_lock'
    integrity=lock/'step73_integrity.json'; report=lock/'step73_report.json'
    if not integrity.is_file() or not report.is_file():raise RuntimeError('Step73 lock missing. Run Step73 --verify first.')
    manifest=json.loads(integrity.read_text(encoding='utf-8'))
    original=json.loads(report.read_text(encoding='utf-8'))
    if original.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED':raise RuntimeError('Step73 split is not locked')
    if original.get('validation_event')!=EXPECTED_VALID_EVENT or original.get('test_event')!=EXPECTED_TEST_EVENT:
        raise RuntimeError('Unexpected Step73 event assignments; DO NOT quietly change study protocol')
    if set(original.get('train_events',[]))!=EXPECTED_TRAIN_EVENTS:raise RuntimeError('Unexpected Step73 training events')
    paths={}
    for split in ('train','validation'):
        name=f'humanitarian_{split}.csv'; p=lock/name
        if not p.exists():raise RuntimeError('Missing '+str(p))
        expected=manifest.get('locked_files_sha256',{}).get(name)
        if not expected or sha256(p)!=expected:raise RuntimeError('Step73 hash mismatch for '+name)
        paths[split]=p
    if sha256(report)!=manifest.get('locked_files_sha256',{}).get('step73_report.json'):
        raise RuntimeError('Step73 report hash mismatch')
    a=read_manifest(paths['train'],'train'); b=read_manifest(paths['validation'],'validation')
    if {x['event'] for x in a}!=EXPECTED_TRAIN_EVENTS:raise RuntimeError('Unexpected training events in CSV')
    if {x['event'] for x in b}!={EXPECTED_VALID_EVENT}:raise RuntimeError('Unexpected validation events in CSV')
    if {x['group_id'] for x in a}&{x['group_id'] for x in b}:raise RuntimeError('Train/validation identity leakage')
    if {x['tweet_id'] for x in a}&{x['tweet_id'] for x in b}:raise RuntimeError('Train/validation tweet leakage')
    return {'lock_dir':str(lock),'train_csv_sha256':sha256(paths['train']),
            'validation_csv_sha256':sha256(paths['validation']),
            'step73_report_sha256':sha256(report),
            'train_count':len(a),'validation_count':len(b),
            'train_label_counts':dict(Counter(x['label'] for x in a)),
            'validation_label_counts':dict(Counter(x['label'] for x in b)),
            'training_events':sorted(EXPECTED_TRAIN_EVENTS),'validation_event':EXPECTED_VALID_EVENT,
            'reserved_test_event':EXPECTED_TEST_EVENT}, a,b

def prereq():
    import importlib.metadata as md
    for pkg in ('torch','transformers','huggingface-hub','tokenizers','scikit-learn','numpy'):
        try: print(f'{pkg}: {md.version(pkg)}')
        except md.PackageNotFoundError: print(f'{pkg}: NOT INSTALLED')
    try:
        import torch
        print('CUDA available:',torch.cuda.is_available(),
              'GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')
    except Exception as exc:print('Torch import failed:',exc)

def seed_everything(seed):
    random.seed(seed)
    import numpy as np,torch
    np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    try:torch.use_deterministic_algorithms(True,warn_only=True)
    except Exception:pass

def metrics(gold,pred):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    import numpy as np
    ids=list(range(len(LABELS)))
    p,r,f,s=precision_recall_fscore_support(gold,pred,labels=ids,zero_division=0)
    macro=float(np.mean(f))
    w=float(np.average(f,weights=s)) if int(s.sum()) else 0.
    c=confusion_matrix(gold,pred,labels=ids)
    return {'accuracy':float(accuracy_score(gold,pred)),'macro_f1':macro,'weighted_f1':w,
            'per_class':{LABELS[i]:{'support':int(s[i]),'precision':float(p[i]),'recall':float(r[i]),
                                      'f1':float(f[i])} for i in ids},
            'confusion_matrix_labels':LABELS,'confusion_matrix':c.tolist()}

def train(root,args):
    import numpy as np,torch
    from torch.utils.data import DataLoader,Dataset
    from transformers import (AutoTokenizer,AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)
    from sklearn.metrics import classification_report
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('CUDA GPU not found; use --allow-cpu only if CPU training is intentional')
    provenance,tr,va=locked_inputs(root)
    if args.epochs<1 or args.batch_size<1 or args.accum<1 or args.max_length<16:
        raise ValueError('Invalid hyperparameters')
    out=root/'results'/'step74_crisismmd_text_baseline'
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Nonempty Step74 output directory exists; refusing to overwrite: '+str(out))
    seed_everything(args.seed)
    out.mkdir(parents=True,exist_ok=True)
    config={'stage':74,'status':'TRAINING_STARTED','created_utc':utc(),
            'model_name':args.model,'seed':args.seed,'epochs_requested':args.epochs,
            'batch_size':args.batch_size,'accumulation_steps':args.accum,
            'max_length':args.max_length,'learning_rate':args.lr,'weight_decay':args.weight_decay,
            'patience':args.patience,'labels':LABELS,'provenance':provenance,
            'training_performed':False,'reserved_test_accessed':False,
            'note':'Text-only, English-dominant; no cross-lingual claim. Validation-selected checkpoint.'}
    dump(out/'step74_progress.json',config)
    t0=time.time()
    try:
        tokenizer=AutoTokenizer.from_pretrained(args.model,use_fast=True)
        model=AutoModelForSequenceClassification.from_pretrained(
            args.model,num_labels=len(LABELS),id2label={i:k for i,k in enumerate(LABELS)},
            label2id={k:i for i,k in enumerate(LABELS)})
        tokenizer.save_pretrained(out/'tokenizer')
        class TextDataset(Dataset):
            def __init__(self,rows): self.rows=rows
            def __len__(self):return len(self.rows)
            def __getitem__(self,i):
                row=self.rows[i]
                return {'text':row['tweet_text'],'label':LABELS.index(row['label']),
                        'tweet_id':row['tweet_id'],'image_id':row['image_id']}
        def collate(batch):
            encoded=tokenizer([x['text'] for x in batch],truncation=True,
                              max_length=args.max_length,padding=True,return_tensors='pt')
            encoded['labels']=torch.tensor([x['label'] for x in batch],dtype=torch.long)
            return encoded
        # Text only: image paths are never opened and the reserved test CSV is never read.
        g=torch.Generator().manual_seed(args.seed)
        train_loader=DataLoader(TextDataset(tr),batch_size=args.batch_size,shuffle=True,
                                collate_fn=collate,generator=g,num_workers=0,
                                pin_memory=torch.cuda.is_available())
        val_loader=DataLoader(TextDataset(va),batch_size=args.batch_size*2,shuffle=False,
                              collate_fn=collate,num_workers=0,pin_memory=torch.cuda.is_available())
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        total_steps=math.ceil(len(train_loader)/args.accum)*args.epochs
        sched=get_linear_schedule_with_warmup(optimizer,
                    num_warmup_steps=max(1,int(total_steps*0.10)),num_training_steps=total_steps)
        amp=device.type=='cuda'; scaler=torch.cuda.amp.GradScaler(enabled=amp)
        history=[];best=-1.;best_epoch=0;bad=0
        for ep in range(1,args.epochs+1):
            model.train(); optimizer.zero_grad(set_to_none=True);loss_sum=0.;seen=0
            for ix,batch in enumerate(train_loader):
                batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
                with torch.cuda.amp.autocast(enabled=amp):
                    output=model(**batch)
                    loss=output.loss
                loss_sum+=float(loss.detach().cpu())*batch['labels'].shape[0];seen+=batch['labels'].shape[0]
                scaler.scale(loss/args.accum).backward()
                if (ix+1)%args.accum==0 or (ix+1)==len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);sched.step()
            model.eval();gt=[];pred=[];validation_loss=0.;total=0
            with torch.inference_mode():
                for batch in val_loader:
                    batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
                    with torch.cuda.amp.autocast(enabled=amp):
                        output=model(**batch)
                    bs=len(batch['labels']);validation_loss+=float(output.loss.detach().cpu())*bs;total+=bs
                    gt.extend(batch['labels'].cpu().tolist())
                    pred.extend(output.logits.argmax(dim=-1).cpu().tolist())
            scores=metrics(gt,pred)
            record={'epoch':ep,'train_loss':loss_sum/max(seen,1),
                    'validation_loss':validation_loss/max(total,1),
                    'validation_macro_f1':scores['macro_f1'],
                    'validation_weighted_f1':scores['weighted_f1'],
                    'validation_accuracy':scores['accuracy']}
            history.append(record)
            csv_write(out/'step74_history.csv',history,list(record))
            print(f"Epoch {ep}: train loss={record['train_loss']:.4f} val loss={record['validation_loss']:.4f} val macro-F1={scores['macro_f1']:.4f}",flush=True)
            if scores['macro_f1']>best+1.e-8:
                best=scores['macro_f1'];best_epoch=ep;bad=0
                model.save_pretrained(out/'best_checkpoint',safe_serialization=True)
                dump(out/'best_validation_metrics.json',scores)
                rows=[{'event':r['event'],'tweet_id':r['tweet_id'],'image_id':r['image_id'],
                       'true_label':LABELS[y],'predicted_label':LABELS[z]} for r,y,z in zip(va,gt,pred)]
                csv_write(out/'best_validation_predictions.csv',rows,list(rows[0]))
            else:bad+=1
            dump(out/'step74_progress.json',{**config,'status':'TRAINING_IN_PROGRESS',
                  'training_performed':True,'epochs_completed':ep,'best_epoch':best_epoch,
                  'best_validation_macro_f1':best,'history':history})
            if bad>=args.patience:
                print('Early stopping: validation macro-F1 did not improve');break
        report={**config,'status':'TRAINING_COMPLETE','training_performed':True,
                'epochs_completed':len(history),'best_epoch':best_epoch,
                'best_validation_metrics':json.loads((out/'best_validation_metrics.json').read_text(encoding='utf-8')),
                'train_label_counts':provenance['train_label_counts'],
                'validation_label_counts':provenance['validation_label_counts'],
                'seconds_elapsed':round(time.time()-t0,2),
                'environment':{'python':sys.version.split()[0],'torch':torch.__version__,
                               'transformers':__import__('transformers').__version__,
                               'device':str(device),'gpu':torch.cuda.get_device_name(0) if amp else None},
                'cautions':['Only prospective event split: test event is not truly blind.',
                            'Not cross-lingual evidence; training data is predominantly English.',
                            'No image encoder, fusion or uncertainty calibration implemented.',
                            'Near-duplicate semantic leakage is not conclusively excluded.',
                            'Sri Lanka test partition was not loaded or scored.']}
        dump(out/'step74_report.json',report)
        hashed={}
        for fn in ('step74_report.json','step74_history.csv','best_validation_metrics.json','best_validation_predictions.csv'):
            hashed[fn]=sha256(out/fn)
        for sub in ('best_checkpoint','tokenizer'):
            for p in sorted((out/sub).rglob('*')):
                if p.is_file():hashed[p.relative_to(out).as_posix()]=sha256(p)
        dump(out/'step74_integrity.json',{'files_sha256':hashed,'created_utc':utc()})
        print('Training complete:',out/'step74_report.json')
    except Exception as exc:
        dump(out/'step74_error.json',{'stage':74,'status':'FAILED','error':repr(exc),
                                     'training_may_be_partial':True,'created_utc':utc()})
        raise

def verify(root):
    out=root/'results'/'step74_crisismmd_text_baseline'
    report=out/'step74_report.json';integ=out/'step74_integrity.json'
    if not report.exists() or not integ.exists():raise RuntimeError('Missing completed training report/integrity file')
    obj=json.loads(report.read_text(encoding='utf-8'))
    if obj.get('status')!='TRAINING_COMPLETE' or obj.get('reserved_test_accessed') is not False:
        raise RuntimeError('Training report missing completed/no-test status')
    paths=json.loads(integ.read_text(encoding='utf-8'))['files_sha256']
    for rel,digest in paths.items():
        p=out/rel
        if not p.is_file() or sha256(p)!=digest:raise RuntimeError('Output hash mismatch: '+rel)
    inputs,_,_=locked_inputs(root)
    for key in ('train_csv_sha256','validation_csv_sha256','step73_report_sha256'):
        if inputs[key]!=obj['provenance'][key]:raise RuntimeError('Upstream lock altered: '+key)
    print('Step74 verification passed. Test CSV was not accessed. Best validation macro-F1:',
          obj['best_validation_metrics']['macro_f1'])

def selftest():
    example=[0,1,1,2,0,2,1]; prediction=[0,1,2,2,0,2,1]
    m=metrics(example,prediction)
    assert len(m['confusion_matrix'])==len(LABELS)
    assert abs(m['accuracy']-6/7)<1e-9
    print('PASS: metric function and output schema; no dataset/model used')

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    actions=p.add_mutually_exclusive_group(required=True)
    for name in ('preflight','train','verify','self-test'):actions.add_argument('--'+name,action='store_true')
    p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    p.add_argument('--model',default='xlm-roberta-base')
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--max-length',type=int,default=128)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--weight-decay',type=float,default=0.01)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--allow-cpu',action='store_true')
    args=p.parse_args()
    if args.preflight:
        prereq()
        src,tr,va=locked_inputs(args.root)
        print('Step73 inputs VERIFIED; train rows:',len(tr),'validation rows:',len(va))
        print('Reserved test event:',src['reserved_test_event'],'(TEST CSV NOT READ)')
        print('Train labels:',src['train_label_counts']);print('Validation labels:',src['validation_label_counts'])
    elif args.train:train(args.root,args)
    elif args.verify:verify(args.root)
    elif args.self_test:selftest()
if __name__=='__main__':main()
