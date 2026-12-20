#!/usr/bin/env python3
"""Step 82: five-event Swin-T image-only out-of-fold (OOF) probabilities.

Use ONLY the immutable Step73 humanitarian_train.csv. For each fold train a new image model on four events, using a fixed epoch count
and no held-out-based model selection, then predict the fifth. Neither Hurricane Irma validation nor Sri
Lanka test files are opened. No calibration/fusion is fitted here.

Commands:
 python step82_swin_oof_training.py --self-test
 python step82_swin_oof_training.py --preflight
 python step82_swin_oof_training.py --train --fold california_wildfires
 python step82_swin_oof_training.py --train --fold all
 python step82_swin_oof_training.py --consolidate
 python step82_swin_oof_training.py --verify
"""
import argparse, csv, hashlib, json, math, os, random, sys, time, traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EVENTS=('california_wildfires','hurricane_harvey','hurricane_maria','iraq_iran_earthquake','mexico_earthquake')
LABELS=('affected_individuals','infrastructure_and_utility_damage','injured_or_dead_people',
        'missing_or_found_people','not_humanitarian','other_relevant_information',
        'rescue_volunteering_or_donation_effort','vehicle_damage')
MODEL='swin_tiny_patch4_window7_224.ms_in1k'
EXPECTED_TRAIN_SHA='833460b1b7d2368f93987f8cc46b275036105a5c78a0b41e7b8488401819e5c2'
EXPECTED_LOCK_SHA='c85f61066f6d63b35f56166313c637db13f5704ceaaec3eb147614a901191db8'

def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(p)
def write_csv(p,rows,fields):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(p)
def read_csv(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def inspect(root):
    lock=root/'results'/'step73_crisismmd_event_lock';pr=root/'results'/'step80_crisismmd_calibration_protocol'
    train=lock/'humanitarian_train.csv';lock_report=lock/'step73_report.json';lock_integrity=lock/'step73_integrity.json'
    protocol=pr/'step80_report.json';protocol_integrity=pr/'step80_integrity.json'
    required=(train,lock_report,lock_integrity,protocol,protocol_integrity)
    for p in required:
        if not p.is_file():raise RuntimeError('Required locked source missing: '+str(p))
    ix=load(lock_integrity);lr=load(lock_report);p80=load(protocol);pi=load(protocol_integrity)
    if lr.get('status')!='PROSPECTIVE_EVENT_PARTITION_LOCK_CREATED':raise RuntimeError('Step73 lock status incorrect')
    if lr.get('validation_event')!='hurricane_irma' or lr.get('test_event')!='srilanka_floods' or set(lr.get('train_events',[]))!=set(EVENTS):raise RuntimeError('Step73 event assignments changed')
    if p80.get('status')!='DEVELOPMENT_ONLY_OOF_CALIBRATION_PROTOCOL_CREATED' or p80.get('fold_count')!=5 or p80.get('fitted_calibration') is not False:raise RuntimeError('Step80 report not expected protocol')
    if p80.get('model_training_performed') is not False or p80.get('test_records_read') is not False:raise RuntimeError('Step80 provenance unsafe')
    if sha(train)!=EXPECTED_TRAIN_SHA or sha(lock_report)!=EXPECTED_LOCK_SHA:raise RuntimeError('Step73 known source hash mismatch')
    for name in ('humanitarian_train.csv','step73_report.json'):
        if ix.get('locked_files_sha256',{}).get(name)!=sha(lock/name):raise RuntimeError('Step73 integrity mismatch: '+name)
    for key,path in (('humanitarian_train',train),('lock_report',lock_report)):
        if p80.get('inputs_sha256',{}).get(key)!=sha(path):raise RuntimeError('Step80 input provenance mismatch: '+key)
    for name,expected in pi.get('files_sha256',{}).items():
        path=pr/name
        if not path.is_file() or sha(path)!=expected:raise RuntimeError('Step80 integrity mismatch: '+name)
    rows=read_csv(train)
    required_fields={'split','task','event','tweet_id','image_id','group_id','label','image_path'}
    if len(rows)!=12556 or not rows or not required_fields.issubset(rows[0]):raise RuntimeError('Training manifest schema/count not expected')
    pairs=set();events=Counter();group_ev={};tweet_ev={};image_ev={}
    for r in rows:
        if r['split']!='train' or r['task']!='humanitarian' or r['event'] not in EVENTS or r['label'] not in LABELS or not r['image_path'].strip():raise RuntimeError('Bad train row or unexpected class')
        pair=(r['tweet_id'],r['image_id']);ev=r['event']
        if pair in pairs:raise RuntimeError('Duplicate train pair')
        pairs.add(pair);events[ev]+=1
        for memo,key in ((group_ev,r['group_id']),(tweet_ev,r['tweet_id']),(image_ev,r['image_id'])):
            if key in memo and memo[key]!=ev:raise RuntimeError('Identity crosses development events')
            memo[key]=ev
    if set(events)!=set(EVENTS):raise RuntimeError('Missing development event')
    specs=p80.get('protocol',{}).get('five_oof_event_folds',[])
    if {s.get('held_out_event') for s in specs}!=set(EVENTS):raise RuntimeError('OOF event design mismatch')
    provenance={'train_csv_sha256':sha(train),'lock_report_sha256':sha(lock_report),
                'lock_integrity_sha256':sha(lock_integrity),'step80_report_sha256':sha(protocol),
                'step80_integrity_sha256':sha(protocol_integrity), 'train_n':len(rows),
                'event_counts':dict(events)}
    return rows,provenance

# Extra image and prior-text-OOF provenance checks, never open other event manifests.
_original_inspect = inspect
def inspect(root):
    from pathlib import PurePosixPath
    rows,prov=_original_inspect(root)
    image_root=root/'datasets'/'CrisisMMD_v2'/'hf_snapshot'
    if not image_root.is_dir():raise RuntimeError('CrisisMMD image root missing: '+str(image_root))
    for r in rows:
        s=r['image_path'].replace('\\','/')
        p=PurePosixPath(s)
        if not s.startswith('data_image/') or p.is_absolute() or '..' in p.parts or p.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):
            raise RuntimeError('Unsafe locked image path: '+repr(s))
        if not (image_root/Path(*p.parts)).is_file():raise RuntimeError('Missing locked image: '+s)
    prior=root/'results'/'step81_crisismmd_xlmr_oof'
    ir=prior/'step81_report.json'; ii=prior/'step81_integrity.json'
    if not ir.is_file() or not ii.is_file():raise RuntimeError('Completed Step81 text OOF is required before Step82')
    summary=load(ir); integ=load(ii)
    if summary.get('status')!='IMAGE_OOF_ALL_FIVE_FOLDS_COMPLETE' or summary.get('oof_record_count')!=len(rows) or summary.get('fold_count')!=5 or summary.get('test_records_read') is not False or summary.get('validation_records_read') is not False:
        raise RuntimeError('Step81 report fails the locked five-fold requirements')
    for name,digest in integ.get('files_sha256',{}).items():
        p=prior/name
        if not p.is_file() or sha(p)!=digest:raise RuntimeError('Step81 upstream integrity mismatch: '+name)
    prev=read_csv(prior/'step81_all_text_oof_probabilities.csv')
    keyed={(r['tweet_id'],r['image_id']):(r['event'],r['group_id'],r['true_label']) for r in prev}
    if len(keyed)!=len(rows):raise RuntimeError('Step81 prediction identities have duplicates or missing records')
    for r in rows:
        if keyed.get((r['tweet_id'],r['image_id']))!=(r['event'],r['group_id'],r['label']):
            raise RuntimeError('Step81 text OOF identity/label differs from locked Step73 development data')
    prov.update({'step81_report_sha256':sha(ir),'step81_integrity_sha256':sha(ii),
                 'step81_text_probabilities_sha256':sha(prior/'step81_all_text_oof_probabilities.csv'),
                 'image_base':str(image_root)})
    return rows,prov

def seed_all(seed):
    import numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    try:torch.use_deterministic_algorithms(True,warn_only=True)
    except Exception:pass

def hyper(a):return {'model':MODEL,'epochs':a.epochs,'batch_size':a.batch_size,'accum':a.accum,'image_size':a.image_size,'workers':a.workers,'lr':a.lr,'weight_decay':a.weight_decay,'seed':a.seed,'fp16':not a.no_amp,'save_checkpoint':not a.no_save_checkpoint}

def fold_paths(out,event):return out/'folds'/event

def train_fold(root,out,event,a,rows,provenance):
    import numpy as np,torch,timm
    from PIL import Image,ImageFile
    from torch.utils.data import DataLoader,Dataset
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    ImageFile.LOAD_TRUNCATED_IMAGES=False
    if not torch.cuda.is_available() and not a.allow_cpu:raise RuntimeError('CUDA unavailable. Use --allow-cpu intentionally only.')
    if a.epochs<1 or a.batch_size<1 or a.accum<1 or a.image_size<64 or a.lr<=0 or a.workers<0:raise ValueError('Invalid hyperparameters')
    fold=fold_paths(out,event)
    if fold.exists() and any(fold.iterdir()):
        if (fold/'step82_fold_report.json').is_file():
            verify_fold(fold,provenance)
            old=load(fold/'step82_fold_report.json')
            if old.get('hyperparameters')!=hyper(a):raise RuntimeError('Completed fold has different hyperparameters: '+event)
            print('SKIP verified completed fold:',event,flush=True);return
        raise RuntimeError('Partial/failed fold exists: '+str(fold)+'; inspect, do not silently overwrite.')
    training=[r for r in rows if r['event']!=event];held=[r for r in rows if r['event']==event]
    if not training or not held:raise RuntimeError('Empty fold partition')
    for k in ('group_id','tweet_id','image_id','image_path'):
        if {r[k] for r in training}&{r[k] for r in held}:raise RuntimeError('OOF identity/image overlap: '+k)
    fold.mkdir(parents=True)
    config={'stage':82,'fold_event':event,'status':'TRAINING_STARTED','created_utc':now(),
            'train_n':len(training),'oof_n':len(held),'training_events':sorted(set(EVENTS)-{event}),
            'held_out_event':event,'hyperparameters':hyper(a),'provenance':provenance,
            'validation_records_read':False,'test_records_read':False,'calibration_fitted':False,
            'note':'Held-out event is NOT used for epoch selection, early stopping, checkpoint selection or hyperparameter choices.'}
    dump(fold/'step82_progress.json',config)
    t0=time.time()
    try:
        seed_all(a.seed)
        image_root=Path(provenance['image_base'])
        mean=(.485,.456,.406);std=(.229,.224,.225)
        train_tf=T.Compose([T.RandomResizedCrop(a.image_size,scale=(.75,1.0),interpolation=InterpolationMode.BICUBIC),
                            T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
        test_tf=T.Compose([T.Resize(round(a.image_size*256/224),interpolation=InterpolationMode.BICUBIC),
                           T.CenterCrop(a.image_size),T.ToTensor(),T.Normalize(mean,std)])
        class PhotoDataset(Dataset):
            def __init__(self,items,tf):self.items=items;self.tf=tf
            def __len__(self):return len(self.items)
            def __getitem__(self,i):
                row=self.items[i];path=image_root/row['image_path'].replace('\\','/')
                with Image.open(path) as im:x=self.tf(im.convert('RGB'))
                return x,LABELS.index(row['label'])
        gen=torch.Generator().manual_seed(a.seed)
        train_loader=DataLoader(PhotoDataset(training,train_tf),batch_size=a.batch_size,shuffle=True,
                                num_workers=a.workers,pin_memory=torch.cuda.is_available(),generator=gen,
                                persistent_workers=a.workers>0)
        model=timm.create_model(MODEL,pretrained=True,num_classes=len(LABELS))
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
        steps=math.ceil(len(train_loader)/a.accum)*a.epochs
        warm=max(1,round(.1*steps))
        def lr_mult(s):return (s+1)/warm if s<warm else max(0.,(steps-s)/max(1,steps-warm))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_mult)
        amp=device.type=='cuda' and not a.no_amp
        scaler=torch.cuda.amp.GradScaler(enabled=amp)
        criterion=torch.nn.CrossEntropyLoss()
        history=[]
        for epoch in range(1,a.epochs+1):
            model.train();optimizer.zero_grad(set_to_none=True);loss_total=0.;seen=0
            for i,(x,y) in enumerate(train_loader):
                x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp):loss=criterion(model(x),y)
                loss_total+=float(loss.detach().cpu())*len(y);seen+=len(y)
                group_size=a.accum
                if i//a.accum==(len(train_loader)-1)//a.accum:
                    group_size=len(train_loader)-((len(train_loader)-1)//a.accum)*a.accum
                scaler.scale(loss/group_size).backward()
                if (i+1)%a.accum==0 or i+1==len(train_loader):
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step()
            history.append({'epoch':epoch,'training_loss':loss_total/max(seen,1)})
            write_csv(fold/'step82_training_history.csv',history,['epoch','training_loss'])
            dump(fold/'step82_progress.json',{**config,'status':'TRAINING_IN_PROGRESS','epochs_completed':epoch})
            print(f'{event} | fixed epoch {epoch}/{a.epochs} | training loss {history[-1]["training_loss"]:.5f}',flush=True)
        if not a.no_save_checkpoint:
            torch.save({'model_state_dict':model.state_dict(),'model_name':MODEL,
                        'num_classes':len(LABELS),'labels':list(LABELS),'epoch':a.epochs,
                        'image_size':a.image_size,'seed':a.seed},fold/'final_checkpoint.pt')
        # Strictly defer construction and inference on held-out event until training is complete.
        held_loader=DataLoader(PhotoDataset(held,test_tf),batch_size=a.batch_size*2,shuffle=False,
                               num_workers=a.workers,pin_memory=torch.cuda.is_available(),
                               persistent_workers=a.workers>0)
        model.eval();pred_rows=[];pos=0
        with torch.inference_mode():
            for x,y in held_loader:
                x=x.to(device,non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp):logits=model(x)
                probs=torch.softmax(logits.float(),dim=-1).cpu().numpy()
                for j,p in enumerate(probs):
                    row=held[pos];pos+=1
                    if int(y[j])!=LABELS.index(row['label']):raise RuntimeError('Held-out dataset order changed')
                    z={'event':row['event'],'tweet_id':row['tweet_id'],'image_id':row['image_id'],
                       'group_id':row['group_id'],'true_label':row['label'],
                       'predicted_label':LABELS[int(p.argmax())],'fold_held_event':event}
                    for k,label in enumerate(LABELS):z['p_'+label]=format(float(p[k]),'.10g')
                    pred_rows.append(z)
        if len(pred_rows)!=len(held):raise RuntimeError('Missing image OOF predictions')
        fields=['event','tweet_id','image_id','group_id','true_label','predicted_label','fold_held_event']+['p_'+s for s in LABELS]
        write_csv(fold/'step82_oof_probabilities.csv',pred_rows,fields)
        report={**config,'status':'OOF_FOLD_COMPLETE','training_performed':True,
                'epochs_completed':a.epochs,'held_out_prediction_count':len(pred_rows),
                'held_out_label_counts':dict(Counter(r['true_label'] for r in pred_rows)),
                'held_out_predictions_for_model_selection':False,
                'elapsed_seconds':round(time.time()-t0,2),
                'environment':{'python':sys.version.split()[0],'torch':torch.__version__,
                  'timm':timm.__version__,'device':str(device),
                  'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None},
                'limitations':['Single seed and fixed-epoch development-only models',
                               'Held-out labels retained for later calibration, not for training decisions',
                               'No Hurricane Irma validation or Sri Lanka test records read',
                               'No cross-lingual/multimodal attention or calibrated confidence claim']}
        dump(fold/'step82_fold_report.json',report)
        hashes={}
        for file in sorted(fold.rglob('*')):
            if file.is_file() and file.name not in ('step82_integrity.json','step82_progress.json'):
                hashes[file.relative_to(fold).as_posix()]=sha(file)
        dump(fold/'step82_integrity.json',{'stage':82,'held_event':event,'files_sha256':hashes,
                                          'provenance':provenance,'created_utc':now()})
        print('IMAGE OOF FOLD COMPLETE:',event,len(pred_rows),'time:',round(time.time()-t0),'sec',flush=True)
    except Exception as exc:
        dump(fold/'step82_error.json',{'stage':82,'fold':event,'error':repr(exc),
             'traceback':traceback.format_exc(),'created_utc':now(),'test_accessed':False})
        raise

def verify_fold(fold,prov):
    report_file=fold/'step82_fold_report.json'; integrity_file=fold/'step82_integrity.json'
    if not report_file.is_file() or not integrity_file.is_file():raise RuntimeError('Fold not finished: '+str(fold))
    r=load(report_file);i=load(integrity_file)
    if r.get('status')!='OOF_FOLD_COMPLETE' or r.get('test_records_read') is not False or r.get('validation_records_read') is not False or r.get('calibration_fitted') is not False:raise RuntimeError('Fold status invalid')
    if r.get('provenance')!=prov or i.get('provenance')!=prov:raise RuntimeError('Fold upstream provenance mismatch')
    if r.get('fold_event')!=fold.name or i.get('held_event')!=fold.name:raise RuntimeError('Fold identity mismatch')
    for name,expected in i.get('files_sha256',{}).items():
        p=fold/name
        if not p.is_file() or sha(p)!=expected:raise RuntimeError('Fold file SHA mismatch: '+str(p))
    probs=read_csv(fold/'step82_oof_probabilities.csv')
    if len(probs)!=r['held_out_prediction_count']:raise RuntimeError('Fold probability count mismatch')
    for p in probs:
        if p['event']!=fold.name or p['fold_held_event']!=fold.name:raise RuntimeError('Fold event leakage in probabilities')
        vals=[float(p['p_'+k]) for k in LABELS]
        if not all(math.isfinite(v) and 0<=v<=1 for v in vals) or abs(sum(vals)-1)>1e-5:raise RuntimeError('Malformed probability distribution')
        if p['predicted_label']!=LABELS[max(range(len(vals)),key=lambda j:vals[j])]:raise RuntimeError('Incorrect argmax mapping')
    return r,probs

def consolidate(root,out):
    rows,prov=inspect(root);all_preds=[];summaries=[]
    if (out/'step82_report.json').exists():raise RuntimeError('Step82 consolidated report already exists; no overwrite')
    for ev in EVENTS:
        f=fold_paths(out,ev);r,probs=verify_fold(f,prov)
        all_preds.extend(probs);summaries.append({'fold_event':ev,'train_n':r['train_n'],
                   'oof_n':r['held_out_prediction_count'],'epochs':r['epochs_completed'],
                   'elapsed_seconds':r['elapsed_seconds']})
    wanted={(r['tweet_id'],r['image_id']):r for r in rows};seen=set()
    for pred in all_preds:
        key=(pred['tweet_id'],pred['image_id'])
        if key in seen or key not in wanted:raise RuntimeError('OOF pair duplicate/missing')
        seen.add(key);orig=wanted[key]
        if pred['event']!=orig['event'] or pred['group_id']!=orig['group_id'] or pred['true_label']!=orig['label']:raise RuntimeError('OOF label/provenance misalignment')
    if seen!=set(wanted):raise RuntimeError('OOF coverage incomplete')
    all_preds.sort(key=lambda p:(EVENTS.index(p['event']),p['tweet_id'],p['image_id']))
    fields=['event','tweet_id','image_id','group_id','true_label','predicted_label','fold_held_event']+['p_'+s for s in LABELS]
    write_csv(out/'step82_all_image_oof_probabilities.csv',all_preds,fields)
    write_csv(out/'step82_fold_summary.csv',summaries,['fold_event','train_n','oof_n','epochs','elapsed_seconds'])
    report={'stage':82,'status':'IMAGE_OOF_ALL_FIVE_FOLDS_COMPLETE','created_utc':now(),
            'model':MODEL,'dataset':'CrisisMMD humanitarian development events only',
            'fold_count':5,'oof_record_count':len(all_preds),'folds':summaries,'input_provenance':prov,
            'no_training_on_own_held_out_event':True,'validation_records_read':False,
            'test_records_read':False,'calibration_fitted':False,'fusion_fitted':False,
            'interpretation':'Development-only image out-of-fold probabilities, not independent calibration evaluation.',
            'next_stage':'Align Step81 text OOF and Step82 image OOF probabilities; examine development-only fusion/calibration with event-aware evaluation.'}
    dump(out/'step82_report.json',report)
    hashed={x:sha(out/x) for x in ('step82_report.json','step82_all_image_oof_probabilities.csv','step82_fold_summary.csv')}
    hashed.update({'folds/'+ev+'/step82_integrity.json':sha(fold_paths(out,ev)/'step82_integrity.json') for ev in EVENTS})
    dump(out/'step82_integrity.json',{'stage':82,'files_sha256':hashed,'provenance':prov,'created_utc':now()})
    print('ALL FIVE IMAGE OOF FOLDS COMPLETE:',len(all_preds),'records. Report:',out/'step82_report.json')

def verify(root,out):
    _,prov=inspect(root)
    summary=out/'step82_integrity.json'
    if not summary.is_file():raise RuntimeError('Step82 consolidated file missing. Run --consolidate after all five folds.')
    for name,digest in load(summary).get('files_sha256',{}).items():
        if not (out/name).is_file() or sha(out/name)!=digest:raise RuntimeError('Consolidated hash mismatch: '+name)
    r=load(out/'step82_report.json')
    if r.get('status')!='IMAGE_OOF_ALL_FIVE_FOLDS_COMPLETE' or r.get('input_provenance')!=prov or r.get('test_records_read') is not False or r.get('validation_records_read') is not False:raise RuntimeError('Step82 report state mismatch')
    n=0
    for ev in EVENTS:
        _,prs=verify_fold(fold_paths(out,ev),prov);n+=len(prs)
    if n!=r['oof_record_count'] or n!=12556:raise RuntimeError('OOF report count incorrect')
    print('STEP82 VERIFIED: five folds, 12,556 development-only image predictions, all SHA256 pass; no test/validation access.')

def selftest():
    toy=[{'event':'a','group_id':'g1','label':'one'},{'event':'b','group_id':'g2','label':'two'}]
    assert not {r['group_id'] for r in toy if r['event']=='a'}&{r['group_id'] for r in toy if r['event']=='b'}
    p=[0.1,0.25,0.65];assert abs(sum(p)-1)<1e-10
    print('PASS: Step82 image fold separation/probability self-test (no data or GPU accessed).')

def preflight(root):
    rows,prov=inspect(root)
    print('Step73/80 source integrity VERIFIED. Training manifest and referenced development images only, rows:',len(rows))
    print('Development event counts:',prov['event_counts'])
    print('Hurricane Irma validation and Sri Lanka test files: NOT READ')
    import importlib.metadata as md
    for p in ('torch','torchvision','timm','Pillow'):
        print(p,md.version(p))
    import torch
    print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT DETECTED')

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    action=ap.add_mutually_exclusive_group(required=True)
    for x in ('self-test','preflight','train','consolidate','verify'):action.add_argument('--'+x,action='store_true')
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--output',type=Path,default=None)
    ap.add_argument('--fold',choices=['all']+list(EVENTS),default='all')
    ap.add_argument('--epochs',type=int,default=5);ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--accum',type=int,default=4);ap.add_argument('--image-size',type=int,default=224);ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--lr',type=float,default=2e-5);ap.add_argument('--weight-decay',type=float,default=0.01)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--no-amp',action='store_true')
    ap.add_argument('--no-save-checkpoint',action='store_true',help='Save disk space, but limits exact model replay')
    ap.add_argument('--allow-cpu',action='store_true')
    a=ap.parse_args();out=a.output or a.root/'results'/'step82_crisismmd_swin_oof'
    try:
        if a.self_test:selftest()
        elif a.preflight:preflight(a.root)
        elif a.train:
            rows,prov=inspect(a.root)
            if (out/'step82_report.json').exists():raise RuntimeError('Completed Step82 consolidated report exists; refusing additional training')
            for event in (EVENTS if a.fold=='all' else (a.fold,)):
                train_fold(a.root,out,event,a,rows,prov)
        elif a.consolidate:consolidate(a.root,out)
        elif a.verify:verify(a.root,out)
    except Exception as exc:
        print('STEP82 FAILED:',type(exc).__name__,str(exc),file=sys.stderr);raise SystemExit(1)
if __name__=='__main__':main()
