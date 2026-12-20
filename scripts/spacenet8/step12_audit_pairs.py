"""SpaceNet8 read-only audit: inventory PRE/POST imagery, mapping CSVs and labels.
No raster masks or fabricated correspondences are generated.
Usage: python step12_audit_pairs.py --root E:\\Flood_AI\\datasets\\SpaceNet8 --out E:\\Flood_AI\\results\\spacenet8_audit
"""
import argparse, csv, json, collections
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root=Path(args.root); out=Path(args.out)
    if not root.is_dir():
        raise SystemExit(f'MISSING DATASET FOLDER: {root}')
    out.mkdir(parents=True,exist_ok=True)
    tif=list(root.rglob('*.tif'))+list(root.rglob('*.tiff'))
    csvs=list(root.rglob('*.csv'))
    geojsons=list(root.rglob('*.geojson'))
    pre=[p for p in tif if 'PRE-event' in p.parts]
    post=[p for p in tif if 'POST-event' in p.parts]
    mapping=[p for p in csvs if 'mapping' in p.name.lower()]
    annotations=[p for p in tif if 'annotations' in p.parts or 'masks' in p.parts]
    print(f'GeoTIFF files: {len(tif)}; PRE-event: {len(pre)}; POST-event: {len(post)}')
    print(f'CSV: {len(csvs)}; mapping CSV: {len(mapping)}; GeoJSON: {len(geojsons)}; annotation TIFF: {len(annotations)}')
    print('\nExample files:')
    for key,items in [('PRE',pre),('POST',post),('MAPPING',mapping),('ANNOTATION',annotations)]:
        print(f'{key}:')
        for p in items[:3]:print(' ', p.relative_to(root))
    reports=[]
    for path in mapping:
        with path.open(encoding='utf-8-sig',newline='',errors='replace') as f:
            reader=csv.DictReader(f)
            headers=reader.fieldnames or []
            records=list(reader)
        reports.append({'path':str(path),'rows':len(records),'columns':headers,'sample_rows':records[:2]})
        print(f'\nMapping: {path.relative_to(root)} ({len(records)} rows)')
        print(' Columns:',headers)
        for row in records[:2]:print(' Example:',row)
    # Filename-only matches are candidates, not verified spatially registered image pairs.
    groups=collections.defaultdict(lambda:{'PRE':[],'POST':[]})
    for p in pre+post:
        parent=p.parent.parent
        grp=str(parent.relative_to(root))
        role='PRE' if 'PRE-event' in p.parts else 'POST'
        groups[grp][role].append(str(p))
    with (out/'inventory.json').open('w',encoding='utf-8') as f:
        json.dump({'counts':{'tif':len(tif),'pre':len(pre),'post':len(post),'mapping_csv':len(mapping),
                'geojson':len(geojsons),'annotation_tiff':len(annotations)},
                'mappings':reports,'scene_groups':{k:{r:len(v[r]) for r in ['PRE','POST']} for k,v in groups.items()}},f,indent=2)
    with (out/'files.txt').open('w',encoding='utf-8') as f:
        for p in sorted(tif+csvs+geojsons):f.write(str(p.relative_to(root))+'\n')
    print('\nSaved:',out/'inventory.json')
    print('Saved:',out/'files.txt')
    print('STOP: Review mapping columns and annotation encoding before rasterization or splitting.')
if __name__=='__main__': main()
