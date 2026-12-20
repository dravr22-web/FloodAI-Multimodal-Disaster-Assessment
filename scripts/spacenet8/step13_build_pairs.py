"""SpaceNet 8: inspect and validate explicitly mapped PRE/POST image pairs.

Never infer matches from filename similarity. Emits a candidate manifest for auditing,
NOT a train/test split and NOT ground-truth semantic masks.

Usage:
  python step13_build_pairs.py --root "E:\\Flood_AI\\datasets\\SpaceNet8" --out "E:\\Flood_AI\\results\\spacenet8_pairs"
  python step13_build_pairs.py --root ... --mapping ".../mapping.csv" --pre-col pre_image --post-col post_image
"""
import argparse, csv, json, sys
from pathlib import Path

PRE_TOKENS = ('pre', 'before')
POST_TOKENS = ('post', 'after')


def guess(columns, role):
    toks = PRE_TOKENS if role == 'pre' else POST_TOKENS
    hits = [c for c in columns if any(t in c.lower() for t in toks) and
            any(t in c.lower() for t in ('image', 'filename', 'file', 'path', 'img', 'event'))]
    return hits[0] if len(hits) == 1 else None


def index_files(root):
    images = list(root.rglob('*.tif')) + list(root.rglob('*.tiff'))
    exact = {str(p.resolve()).lower(): p for p in images}
    by_name = {}
    for p in images:
        by_name.setdefault(p.name.lower(), []).append(p)
    return exact, by_name


def resolve_image(value, root, exact, by_name):
    if not value or not str(value).strip(): return None, 'blank'
    value = str(value).strip().replace('\\', '/')
    candidates = [Path(value), root / value]
    for c in candidates:
        try:
            target = exact.get(str(c.resolve()).lower())
            if target: return target, 'exact'
        except OSError: pass
    matches = by_name.get(Path(value).name.lower(), [])
    if len(matches) == 1: return matches[0], 'unique_basename'
    if len(matches) > 1: return None, 'ambiguous_basename'
    return None, 'not_found'


def spatial_check(pre, post):
    import rasterio
    from rasterio.warp import transform_bounds
    try:
        with rasterio.open(pre) as a, rasterio.open(post) as b:
            x = {'pre_crs':str(a.crs), 'post_crs':str(b.crs),
                 'pre_size':f'{a.width}x{a.height}', 'post_size':f'{b.width}x{b.height}'}
            if not a.crs or not b.crs: return False, 'missing_crs', x
            ab = a.bounds
            bb = b.bounds if a.crs == b.crs else transform_bounds(b.crs, a.crs, *b.bounds)
            width = max(0, min(ab.right, bb[2]) - max(ab.left, bb[0]))
            height = max(0, min(ab.top, bb[3]) - max(ab.bottom, bb[1]))
            overlap = width * height
            reference = (ab.right-ab.left)*(ab.top-ab.bottom)
            fraction = overlap/reference if reference > 0 else 0
            x['pre_footprint_overlap_fraction'] = round(fraction, 6)
            if fraction < 0.90: return False, 'insufficient_footprint_overlap', x
            return True, 'footprints_overlap_NOT_pixel_coregistration', x
    except Exception as e:
        return False, 'raster_error:' + str(e), {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mapping', help='Optional exact mapping CSV. Required if more than one is found.')
    ap.add_argument('--pre-col', help='Explicit column name for pre-event image')
    ap.add_argument('--post-col', help='Explicit column name for post-event image')
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    if not root.is_dir(): sys.exit(f'Dataset folder does not exist: {root}')
    mapping_files = [Path(args.mapping)] if args.mapping else [p for p in root.rglob('*.csv') if 'mapping' in p.name.lower()]
    if len(mapping_files) != 1:
        print('Expected exactly one mapping CSV. Found:')
        for p in mapping_files: print(' ', p)
        sys.exit('STOP. Specify --mapping with the correct official mapping CSV.')
    mapping = mapping_files[0]
    with mapping.open(encoding='utf-8-sig', newline='', errors='replace') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        pre_col = args.pre_col or guess(cols, 'pre')
        post_col = args.post_col or guess(cols, 'post')
        if not pre_col or not post_col or pre_col == post_col or pre_col not in cols or post_col not in cols:
            print('Mapping CSV column names:', cols)
            sys.exit('STOP. Provide --pre-col and --post-col using columns shown above.')
        rows = list(reader)
    exact, by_name = index_files(root)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for i,row in enumerate(rows, start=1):
        pre, pres = resolve_image(row.get(pre_col),root,exact,by_name)
        post, posts = resolve_image(row.get(post_col),root,exact,by_name)
        rec = {'row':i, 'pre_csv_value':row.get(pre_col,''), 'post_csv_value':row.get(post_col,''),
               'pre_path':str(pre) if pre else '', 'post_path':str(post) if post else '',
               'pre_resolution':pres,'post_resolution':posts,
               'mapping_csv':str(mapping), 'status':'unresolved'}
        if pre and post:
            ok, reason, meta = spatial_check(pre,post)
            rec.update(meta)
            rec['status']='candidate' if ok else 'rejected'
            rec['reason']=reason
        else:
            rec['reason']='image_path_unresolved'
        report.append(rec)
    with (out/'pair_audit.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = list(dict.fromkeys(k for r in report for k in r.keys()))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(report)
    candidates = [r for r in report if r['status']=='candidate']
    with (out/'candidate_pairs.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['id','pre_image','post_image','status'])
        writer.writeheader()
        for r in candidates:
            writer.writerow({'id':r['row'],'pre_image':r['pre_path'],'post_image':r['post_path'],'status':r['reason']})
    summary={'mapping':str(mapping),'pre_column':pre_col,'post_column':post_col,
             'mapping_rows':len(report),'candidate_pairs':len(candidates),
             'rejected_or_unresolved':len(report)-len(candidates),
             'warning':'Footprint overlap does not prove pixel co-registration or label compatibility.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Saved:',out/'candidate_pairs.csv')
    print('Saved:',out/'pair_audit.csv')
    print('STOP: Review pairing and annotation conventions before rasterization/splitting.')

if __name__=='__main__':
    main()
