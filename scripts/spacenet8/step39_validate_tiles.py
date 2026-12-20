"""Validate SpaceNet8 Step38 NPZ files against their manifest; read-only.
Usage: python step39_validate_tiles.py --all
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np

EXPECTED = {'image_pre': (3,512,512), 'image_post': (3,512,512),
            'baseline_4ch':(4,512,512), 'strict_2ch':(2,512,512),
            'ambiguous':(512,512), 'valid':(512,512)}
COUNTS = ['eligible_strict_positive_building','eligible_strict_negative_building',
          'eligible_strict_positive_road','eligible_strict_negative_road',
          'baseline_nonflood_building','baseline_flood_building',
          'baseline_nonflood_road','baseline_flood_road']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default=r'E:\Flood_AI\results\spacenet8_step38_tiles\step38_tile_manifest.csv')
    p.add_argument('--output', default=r'E:\Flood_AI\results\spacenet8_step39_validation\step39_validation_report.json')
    p.add_argument('--all', action='store_true', help='Validate all files; otherwise first 20')
    a=p.parse_args()
    with open(a.manifest, newline='', encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if not rows: raise SystemExit('Empty manifest')
    selected=rows if a.all else rows[:20]
    report={'mode':'all' if a.all else 'sample','manifest_records':len(rows),
            'attempted':len(selected),'status_counts':{},'errors':[],
            'region_counts':{},'unique_source_records':len({(r['region'],r['source_label']) for r in rows}),
            'warning':'File integrity and label-array checks do not approve geographic splits or clinical flood-status semantics.'}
    counts=Counter(); region=Counter()
    for i,r in enumerate(selected):
        path=Path(r['tile_path'])
        issue=[]
        if not path.is_file():
            issue.append('file_missing')
        else:
            try:
                with np.load(path, allow_pickle=False) as z:
                    for key, shape in EXPECTED.items():
                        if key not in z.files: issue.append(f'missing_key:{key}')
                        elif z[key].shape!=shape: issue.append(f'wrong_shape:{key}:{z[key].shape}')
                    if not issue:
                        valid=z['valid']
                        if not np.isin(valid,[0,1]).all(): issue.append('valid_values_not_binary')
                        sh=int(r['source_h']); sw=int(r['source_w'])
                        if valid[sh:,:].any() or valid[:,sw:].any():issue.append('padded_area_marked_valid')
                        if np.any(z['strict_2ch'][:,valid==0]!=255):issue.append('invalid_pixels_not_ignored_in_strict')
                        strict=z['strict_2ch']; baseline=z['baseline_4ch'];
                        if not np.isin(strict,[0,1,255]).all():issue.append('unexpected_strict_label_values')
                        if not np.isin(baseline,[0,1]).all():issue.append('unexpected_baseline_values')
                        observed=[int(np.count_nonzero(strict[0]==1)),int(np.count_nonzero(strict[0]==0)),
                                  int(np.count_nonzero(strict[1]==1)),int(np.count_nonzero(strict[1]==0))]
                        observed += [int(np.count_nonzero(baseline[k])) for k in range(4)]
                        for key,value in zip(COUNTS,observed):
                            if value!=int(r[key]):issue.append(f'manifest_mismatch:{key}:{value}!={r[key]}')
            except Exception as e: issue.append('npz_read_error:'+str(e)[:200])
        if issue:
            counts['failed']+=1
            if len(report['errors'])<100:report['errors'].append({'row':i,'region':r['region'],'source_label':r['source_label'],'path':str(path),'issues':issue})
        else:counts['ok']+=1
        region[r['region']]+=1
        if (i+1)%250==0:print('Checked',i+1,'/',len(selected),flush=True)
    report['status_counts']=dict(counts);report['region_counts']=dict(region)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Validated',len(selected),'tiles;',dict(counts));print('Report:',out)

if __name__=='__main__':main()
