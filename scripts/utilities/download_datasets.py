#!/usr/bin/env python3
"""Download the five public datasets in the flood manuscript.

Usage:
    python scripts/download_datasets.py --list
    python scripts/download_datasets.py --dataset all --dest D:\\Flood_Research\\datasets
    python scripts/download_datasets.py --dataset crisismmd --dest D:\\Flood_Research\\datasets --extract

Requires: pip install requests tqdm gdown
For SpaceNet8: AWS CLI, for Sen1Floods11: gsutil or gcloud CLI.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, time, zipfile
from pathlib import Path
from urllib.parse import urlparse

DATASETS = ("spacenet8", "crisismmd", "crosslingual", "floodnet", "sen1floods11")
SPACENET_BUCKET = 's3://spacenet-dataset/spacenet/SN8_floods/tarballs/'
SPACENET_ARCHIVES = ['Germany_Training_Public.tar.gz', 'Louisiana-East_Training_Public.tar.gz']
CRISISMMD_FILES = {
    'CrisisMMD_v2.0.tar.gz': 'https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz',
    'crisismmd_datasplit_agreed_label.zip': 'https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip',
    'crisismmd_datasplit_all.zip': 'https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_all.zip',
}
ZENODO_RECORD = 'https://zenodo.org/api/records/8393148'
FLOODNET_DROPBOX = 'https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&e=2&dl=0'
FLOODNET_GOOGLE_DRIVE = 'https://drive.google.com/drive/folders/1leN9eWVQcvWDVYwNb2GCo5ML_wBEycWD'
SEN1_BUCKET='gs://sen1floods11'


def fetch(url, path, dry_run=False):
    print(f'  URL: {url}')
    if dry_run:
        return
    try:
        import requests
        from tqdm.auto import tqdm
    except ImportError as e:
        raise RuntimeError('Install requests and tqdm: pip install requests tqdm') from e
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        print(f'  Already downloaded: {path} ({path.stat().st_size:,} bytes)')
        return
    tmp = path.with_name(path.name + '.part')
    for attempt in range(3):
        try:
            pos = tmp.stat().st_size if tmp.exists() else 0
            headers = {'Range': f'bytes={pos}-'} if pos else {}
            with requests.get(url, stream=True, timeout=(30, 120), headers=headers, allow_redirects=True) as response:
                response.raise_for_status()
                if pos and response.status_code == 200:
                    pos = 0
                total = response.headers.get('Content-Length')
                total = int(total) + pos if total else None
                mode = 'ab' if pos else 'wb'
                with tmp.open(mode) as out, tqdm(total=total, initial=pos, unit='B', unit_scale=True, desc=path.name) as progress:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out.write(chunk)
                            progress.update(len(chunk))
            tmp.replace(path)
            return
        except Exception as e:
            print(f'  Attempt {attempt+1}/3 failed: {e}', file=sys.stderr)
            if attempt == 2: raise
            time.sleep(2 * (attempt + 1))


def run_cmd(args, dry_run=False):
    print('  Command:', subprocess.list2cmdline([str(a) for a in args]))
    if dry_run: return
    if not shutil.which(args[0]):
        raise RuntimeError(f'Missing executable: {args[0]}')
    subprocess.run(args, check=True)


def safe_extract(path, directory):
    """No extraction outside the destination, nor symlinks/hardlinks."""
    directory.mkdir(parents=True, exist_ok=True)
    root = directory.resolve()
    def valid(name):
        target = (root / name).resolve()
        return target == root or root in target.parents
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                if not valid(member.name) or not (member.isfile() or member.isdir()):
                    raise ValueError(f'Unsafe archive member: {member.name}')
            archive.extractall(root, filter='data')
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            if not all(valid(n) for n in archive.namelist()):
                raise ValueError('Unsafe ZIP member path')
            archive.extractall(root)
    else:
        print(f'  Not recognized as tar/zip: {path}')


def spacenet(dest, args):
    target = dest / 'SpaceNet8'; target.mkdir(parents=True, exist_ok=True)
    for name in SPACENET_ARCHIVES:
        src=SPACENET_BUCKET+name
        try:
            run_cmd(['aws','s3','cp','--no-sign-request',src,str(target/name)], args.dry_run)
            if args.extract and not args.dry_run: safe_extract(target/name,target/name.replace('.tar.gz',''))
        except Exception as e:
            print(f'ERROR SpaceNet8 {name}: {e}')
            print('  Install AWS CLI or verify current S3 access: https://spacenet.ai/sn8-challenge/')


def crisismmd(dest, args):
    target=dest/'CrisisMMD_v2'; target.mkdir(parents=True, exist_ok=True)
    for name,url in CRISISMMD_FILES.items():
        try:
            fetch(url,target/name,args.dry_run)
            if args.extract and not args.dry_run: safe_extract(target/name,target/'extracted'/name.split('.')[0])
        except Exception as e:
            print(f'ERROR CrisisMMD {name}: {e}')
            print('  Check the official CrisisNLP release page: https://crisisnlp.qcri.org/crisismmd.html')


def crosslingual(dest, args):
    target=dest/'CrossLingual_Crisis'; target.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print('  Zenodo API metadata:',ZENODO_RECORD); return
    try:
        import requests
        metadata=requests.get(ZENODO_RECORD,timeout=30); metadata.raise_for_status()
        files=metadata.json().get('files',[])
        if not files: raise ValueError('Zenodo returned no files')
        for file in files:
            name=file['key']; url=file['links']['self']
            fetch(url,target/name)
            if file.get('checksum','').startswith('md5:'):
                expected=file['checksum'].split(':',1)[1]
                md5=hashlib.md5()
                with (target/name).open('rb') as fin:
                    for block in iter(lambda:fin.read(1024*1024),b''): md5.update(block)
                if md5.hexdigest().lower()!=expected.lower(): raise ValueError(f'Checksum mismatch: {name}')
                print('  Verified MD5:',name)
            if args.extract: safe_extract(target/name,target/'extracted'/Path(name).stem)
    except Exception as e:
        print(f'ERROR Zenodo: {e}')
        print('  Visit https://zenodo.org/records/8393148')


def floodnet(dest,args):
    target=dest/'FloodNet'; target.mkdir(parents=True,exist_ok=True)
    print('  Official FloodNet currently distributes the full data as a Dropbox shared folder.')
    print('  Official:', FLOODNET_DROPBOX)
    print('  Older Google Drive folder also appears in the repository (may be unavailable):',FLOODNET_GOOGLE_DRIVE)
    if args.dry_run: return
    if not args.floodnet_gdrive:
        print('  Skipped automatic FloodNet download. Pass --floodnet-gdrive to try the older shared Google Drive folder.')
        print('  Otherwise, use the official Dropbox link and save its files in:',target)
        return
    if not shutil.which('gdown'):
        print('  Missing gdown; install with: pip install gdown')
        return
    try:
        run_cmd(['gdown','--folder','--remaining-ok',FLOODNET_GOOGLE_DRIVE,'-O',str(target)],False)
    except Exception as e:
        print('  Automated shared-folder download failed:',e)
        print('  Download directly from:',FLOODNET_DROPBOX)


def sen1(dest,args):
    target=dest/'Sen1Floods11'; target.mkdir(parents=True,exist_ok=True)
    if shutil.which('gsutil'):
        command=['gsutil','-m','rsync','-r',SEN1_BUCKET,str(target)]
    elif shutil.which('gcloud'):
        command=['gcloud','storage','rsync','--recursive',SEN1_BUCKET,str(target)]
    else:
        print('  Missing gsutil / gcloud Google Cloud CLI.')
        print('  Official instructions: https://github.com/cloudtostreet/Sen1Floods11')
        return
    try: run_cmd(command,args.dry_run)
    except Exception as e: print('ERROR Sen1Floods11:',e)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    ap.add_argument('--dest',type=Path,default=Path('datasets'))
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--list',action='store_true')
    ap.add_argument('--extract',action='store_true',help='Extract tar/zip archives after downloading (requires free disk space)')
    ap.add_argument('--floodnet-gdrive',action='store_true',help='Try the historical FloodNet Google Drive mirror with gdown')
    args=ap.parse_args()
    if args.list:
        for item in DATASETS: print(item)
        return
    args.dest.mkdir(parents=True,exist_ok=True)
    selected=DATASETS if args.dataset=='all' else (args.dataset,)
    funcs={'spacenet8':spacenet,'crisismmd':crisismmd,'crosslingual':crosslingual,'floodnet':floodnet,'sen1floods11':sen1}
    for dataset in selected:
        print(f'\n=== {dataset} ===')
        try: funcs[dataset](args.dest,args)
        except Exception as e: print(f'ERROR {dataset}: {e}',file=sys.stderr)
    print('\nFiles location:',args.dest.resolve())
    print('NOTE: raw archives are NOT yet harmonized/partitioned training manifests.')

if __name__=='__main__': main()
