#!/usr/bin/env python3
"""Step 75: image-only CrisisMMD humanitarian benchmark (train+validation only).

Commands:
  python step75_image_baseline.py --preflight
  python step75_image_baseline.py --self-test
  python step75_image_baseline.py --train --epochs 5 --batch-size 4 --accum 4
  python step75_image_baseline.py --verify

Requires the immutable Step 73 event split. Never opens the reserved test CSV or
Sri Lanka imagery. The pretrained ImageNet model is not trained on CrisisMMD.
"""
import argparse, csv, hashlib, json, math, os, random, sys, time, traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

LABELS = ['affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
          'missing_or_found_people','not_humanitarian','other_relevant_information',
          'rescue_volunteering_or_donation_effort','vehicle_damage']
TRAIN_EVENTS = {'california_wildfires','hurricane_harvey','hurricane_maria',
                'iraq_iran_earthquake','mexico_earthquake'}
VAL_EVENT='hurricane_irma'
TEST_EVENT='srilanka_floods'
DEFAULT_MODEL='swin_tiny_patch4_window7_224.ms_in1k'

def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8');q.replace(p)
def save_csv(p,rows,columns):
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def load_csv(p,split):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    required={'split','task','event','tweet_id','image_id','group_id','image_path','label'}
    if not rows or not required.issubset(rows[0]):raise RuntimeError('Invalid Step73 manifest: '+str(p))
    ids=set()
    for row in rows:
        if row['split']!=split or row['task']!='humanitarian':raise RuntimeError('Unexpected manifest task/split')
        if row['label'] not in LABELS:raise RuntimeError('Unknown label: '+row['label'])
        if not row['tweet_id'] or not row['image_id'] or not row['group_id']:raise RuntimeError('Blank identity')
        pair=(row['tweet_id'],row['image_id'])
        if pair in ids:raise RuntimeError('Duplicate tweet/image pair in '+split)
        ids.add(pair)
        s=row['image_path'].replace('\\','/')
        pth=PurePosixPath(s)
        if not s.startswith('data_image/') or pth.is_absolute() or '..' in pth.parts or pth.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):
            raise RuntimeError('Unsafe image path in locked manifest: '+repr(s))
    return rows

def locked(root):
    lock=root/'results'/'step73_crisismmd_event_lock'
    rep=lock/'step73_report.json';integ=lock/'step73_integrity.json'
    if not rep.is_file() or not integ.is_file():raise RuntimeError('Step73 lock missing; run its --verify')
    r=json.loads(rep.read_text(encoding='utf-8'));h=json.loads(integ.read_text(encoding='utf-8'))['locked_files_sha256']
    if r.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED':raise RuntimeError('Step73 lock not complete')
    if r.get('validation_event')!=VAL_EVENT or r.get('test_event')!=TEST_EVENT or set(r.get('train_events',[]))!=TRAIN_EVENTS:
        raise RuntimeError('Unexpected split policy; stop rather than changing evaluation')
    files={}
    for name in ('step73_report.json','humanitarian_train.csv','humanitarian_validation.csv'):
        p=lock/name
        if not p.is_file() or h.get(name)!=sha(p):raise RuntimeError('Step73 SHA-256 mismatch: '+name)
        files[name]=p
    train=load_csv(files['humanitarian_train.csv'],'train')
    val=load_csv(files['humanitarian_validation.csv'],'validation')
    if {x['event'] for x in train}!=TRAIN_EVENTS or {x['event'] for x in val}!={VAL_EVENT}:
        raise RuntimeError('Event identity does not match frozen protocol')
    for key in ('tweet_id','image_id','group_id','image_path'):
        if {x[key] for x in train}&{x[key] for x in val}:raise RuntimeError('Train/validation overlap: '+key)
    base=root/'datasets'/'CrisisMMD_v2'/'hf_snapshot'
    if not base.is_dir():raise RuntimeError('Missing image root: '+str(base))
    for row in train+val:
        if not (base/row['image_path']).is_file():raise RuntimeError('Missing referenced image: '+row['image_path'])
    provenance={'lock_dir':str(lock),'step73_report_sha256':sha(rep),
       'train_csv_sha256':sha(files['humanitarian_train.csv']),
       'validation_csv_sha256':sha(files['humanitarian_validation.csv']),
       'training_events':sorted(TRAIN_EVENTS),'validation_event':VAL_EVENT,
       'reserved_test_event':TEST_EVENT,'train_count':len(train),'validation_count':len(val),
       'train_labels':dict(Counter(x['label'] for x in train)),
       'validation_labels':dict(Counter(x['label'] for x in val))}
    return provenance,train,val,base

def seed_all(seed):
    import numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    try:torch.use_deterministic_algorithms(True,warn_only=True)
    except Exception:pass

def scores(gold,pred):
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    n=len(LABELS);ids=list(range(n))
    p,r,f,s=precision_recall_fscore_support(gold,pred,labels=ids,zero_division=0)
    cm=confusion_matrix(gold,pred,labels=ids)
    return {'accuracy':float(accuracy_score(gold,pred)),
        'macro_f1':float(np.mean(f)),'weighted_f1':float(np.average(f,weights=s)),
        'per_class':{LABELS[i]:{'support':int(s[i]),'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i])} for i in ids},
        'confusion_matrix_labels':LABELS,'confusion_matrix':cm.tolist()}

def selftest():
    x=scores([0,1,2,2],[0,2,2,2])
    assert len(x['confusion_matrix'])==8 and abs(x['accuracy']-0.75)<1.e-8
    assert abs(x['macro_f1']-((1)+(0)+(0.8))/8)<1.e-8
    print('PASS: metric calculation and eight-class matrix')

def preflight(root):
    import importlib.metadata as md
    for name in ('torch','torchvision','timm','Pillow','scikit-learn','numpy'):
        try:print(f'{name}: {md.version(name)}')
        except md.PackageNotFoundError:print(f'{name}: MISSING')
    try:
        import torch
        print('CUDA:',torch.cuda.is_available(), 'GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
    except Exception as e:print('Torch error:',e)
    prov,tr,va,_=locked(root)
    print('Step73 locked counts:',len(tr),'training,',len(va),'validation; test not read')
    print('Train classes:',prov['train_labels']);print('Validation classes:',prov['validation_labels'])

def train(root,args):
    import torch,numpy as np,timm
    from PIL import Image,ImageFile
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    ImageFile.LOAD_TRUNCATED_IMAGES=False
    if not torch.cuda.is_available() and not args.allow_cpu:raise RuntimeError('CUDA unavailable; --allow-cpu to deliberately allow CPU')
    if min(args.epochs,args.batch_size,args.accum,args.image_size)<1 or args.image_size<64 or not(0<args.lr<1):
        raise ValueError('Invalid hyperparameter values')
    prov,tr,va,base=locked(root)
    out=root/'results'/'step75_crisismmd_image_baseline'
    if out.exists() and any(out.iterdir()):raise RuntimeError('Refusing to overwrite existing output: '+str(out))
    seed_all(args.seed);out.mkdir(parents=True,exist_ok=True)
    config={'stage':75,'status':'TRAINING_STARTED','created_utc':utc(),'architecture':args.model,
       'model_family':'timm pretrained ImageNet image-only classifier','seed':args.seed,
       'epochs_requested':args.epochs,'batch_size':args.batch_size,'accumulation_steps':args.accum,
       'image_size':args.image_size,'learning_rate':args.lr,'weight_decay':args.weight_decay,
       'patience':args.patience,'class_weighting':'none','pretrained':True,'labels':LABELS,
       'provenance':prov,'reserved_test_accessed':False,'training_performed':False,
       'limits':['Validation-selected checkpoint','Single-seed baseline','Event-separated, prospective nonblind test','No near-duplicate audit','No text/fusion/cross-lingual results']}
    save_json(out/'step75_progress.json',config)
    started=time.time()
    try:
        mean=(.485,.456,.406);std=(.229,.224,.225)
        train_tf=T.Compose([T.RandomResizedCrop(args.image_size,scale=(.75,1.0),interpolation=InterpolationMode.BICUBIC),
                            T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
        val_tf=T.Compose([T.Resize(round(args.image_size*256/224),interpolation=InterpolationMode.BICUBIC),
                          T.CenterCrop(args.image_size),T.ToTensor(),T.Normalize(mean,std)])
        class PhotoDataset(Dataset):
            def __init__(self,rows,tf):self.rows=rows;self.tf=tf
            def __len__(self):return len(self.rows)
            def __getitem__(self,i):
                row=self.rows[i]
                p=base/row['image_path']
                with Image.open(p) as img:
                    img=img.convert('RGB');tensor=self.tf(img)
                return tensor,LABELS.index(row['label'])
        gen=torch.Generator().manual_seed(args.seed)
        trloader=DataLoader(PhotoDataset(tr,train_tf),batch_size=args.batch_size,shuffle=True,
            num_workers=args.workers,pin_memory=torch.cuda.is_available(),generator=gen,
            persistent_workers=args.workers>0)
        valloader=DataLoader(PhotoDataset(va,val_tf),batch_size=args.batch_size*2,shuffle=False,
            num_workers=args.workers,pin_memory=torch.cuda.is_available(),persistent_workers=args.workers>0)
        # Swin-T is approximately 28M parameters. ImageNet pretrained, fixed eight outputs.
        net=timm.create_model(args.model,pretrained=True,num_classes=len(LABELS),
                               pretrained_cfg_overlay=None)
        dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');net.to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        updates=math.ceil(len(trloader)/args.accum)*args.epochs
        warm=max(1,int(.10*updates))
        def mult(s):
            return (s+1)/warm if s<warm else max(0.0,(updates-s)/(max(1,updates-warm)))
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,mult)
        amp=dev.type=='cuda';scaler=torch.cuda.amp.GradScaler(enabled=amp)
        criterion=torch.nn.CrossEntropyLoss()
        best=-1.0;best_epoch=0;bad=0;hist=[]
        for epoch in range(1,args.epochs+1):
            net.train();opt.zero_grad(set_to_none=True);loss_sum=0.;seen=0
            for i,(x,y) in enumerate(trloader):
                x=x.to(dev,non_blocking=True);y=y.to(dev,non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp):
                    logits=net(x);loss=criterion(logits,y)
                loss_sum+=float(loss.detach().cpu())*len(y);seen+=len(y)
                # Correct handling of the final, shorter accumulation group.
                group_size=args.accum
                if i//args.accum==(len(trloader)-1)//args.accum:
                    group_size=len(trloader)-((len(trloader)-1)//args.accum)*args.accum
                scaler.scale(loss/group_size).backward()
                if (i+1)%args.accum==0 or i+1==len(trloader):
                    scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
                    scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);scheduler.step()
            net.eval();gold=[];pred=[];vsum=0.;vseen=0
            with torch.inference_mode():
                for x,y in valloader:
                    x=x.to(dev,non_blocking=True);y=y.to(dev,non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=amp):
                        logits=net(x);loss=criterion(logits,y)
                    vsum+=float(loss.detach().cpu())*len(y);vseen+=len(y)
                    gold.extend(y.cpu().tolist());pred.extend(logits.argmax(-1).cpu().tolist())
            m=scores(gold,pred)
            h={'epoch':epoch,'train_loss':loss_sum/max(1,seen),'validation_loss':vsum/max(1,vseen),
               'validation_macro_f1':m['macro_f1'],'validation_weighted_f1':m['weighted_f1'],
               'validation_accuracy':m['accuracy']}
            hist.append(h);save_csv(out/'step75_history.csv',hist,list(h))
            print(f"Epoch {epoch}/{args.epochs}: train_loss={h['train_loss']:.4f}, val_macro_F1={m['macro_f1']:.4f}, val_accuracy={m['accuracy']:.4f}",flush=True)
            if m['macro_f1']>best+1.e-8:
                best=m['macro_f1'];best_epoch=epoch;bad=0
                # state_dict checkpoint, no pickling arbitrary class objects
                torch.save({'model_state_dict':net.state_dict(),'model_name':args.model,
                            'num_classes':len(LABELS),'labels':LABELS,'epoch':epoch,
                            'image_size':args.image_size,'seed':args.seed},out/'best_checkpoint.pt')
                save_json(out/'best_validation_metrics.json',m)
                prediction_rows=[{'event':r['event'],'tweet_id':r['tweet_id'],'image_id':r['image_id'],
                    'true_label':LABELS[g],'predicted_label':LABELS[z]} for r,g,z in zip(va,gold,pred)]
                save_csv(out/'best_validation_predictions.csv',prediction_rows,list(prediction_rows[0]))
            else:bad+=1
            save_json(out/'step75_progress.json',{**config,'status':'TRAINING_IN_PROGRESS',
                  'training_performed':True,'epochs_completed':epoch,'best_epoch':best_epoch,
                  'best_validation_macro_f1':best,'history':hist})
            if bad>=args.patience:
                print('Early stopping: validation macro-F1 did not improve.',flush=True);break
        report={**config,'status':'TRAINING_COMPLETE','training_performed':True,
            'epochs_completed':len(hist),'best_epoch':best_epoch,
            'best_validation_metrics':json.loads((out/'best_validation_metrics.json').read_text(encoding='utf-8')),
            'seconds_elapsed':round(time.time()-started,2),
            'environment':{'python':sys.version.split()[0],'torch':torch.__version__,
            'timm':timm.__version__,'device':str(dev),'gpu':torch.cuda.get_device_name(0) if amp else None}}
        save_json(out/'step75_report.json',report)
        tracked=['step75_report.json','step75_history.csv','best_validation_metrics.json',
                 'best_validation_predictions.csv','best_checkpoint.pt']
        save_json(out/'step75_integrity.json',{'created_utc':utc(),'files_sha256':{n:sha(out/n) for n in tracked}})
        print('Saved:',out/'step75_report.json')
    except Exception as err:
        save_json(out/'step75_error.json',{'stage':75,'status':'FAILED',
            'error':repr(err),'traceback':traceback.format_exc(),'created_utc':utc()})
        raise

def verify(root):
    out=root/'results'/'step75_crisismmd_image_baseline'
    rep=out/'step75_report.json';integ=out/'step75_integrity.json'
    if not rep.is_file() or not integ.is_file():raise RuntimeError('Step75 output/report not found')
    x=json.loads(rep.read_text(encoding='utf-8'))
    if x.get('status')!='TRAINING_COMPLETE' or x.get('reserved_test_accessed') is not False:
        raise RuntimeError('Missing completed/no-test indicators')
    for name,digest in json.loads(integ.read_text(encoding='utf-8'))['files_sha256'].items():
        if not (out/name).is_file() or sha(out/name)!=digest:raise RuntimeError('Output integrity mismatch: '+name)
    current,_,_,_=locked(root)
    for key in ('step73_report_sha256','train_csv_sha256','validation_csv_sha256'):
        if current[key]!=x['provenance'][key]:raise RuntimeError('Upstream Step73 lock changed: '+key)
    print('PASS: Step75 checkpoint, results, split lock. Test was not accessed. Val macro-F1:',x['best_validation_metrics']['macro_f1'])

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    action=p.add_mutually_exclusive_group(required=True)
    for a in ('preflight','self-test','train','verify'):action.add_argument('--'+a,action='store_true')
    p.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    p.add_argument('--model',default=DEFAULT_MODEL)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--accum',type=int,default=4)
    p.add_argument('--image-size',type=int,default=224)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--workers',type=int,default=0,help='0 recommended on Windows/Jupyter')
    p.add_argument('--allow-cpu',action='store_true')
    args=p.parse_args()
    if args.self_test:selftest()
    elif args.preflight:preflight(args.root)
    elif args.train:train(args.root,args)
    elif args.verify:verify(args.root)
if __name__=='__main__':main()
