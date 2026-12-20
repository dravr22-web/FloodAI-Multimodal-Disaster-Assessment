"""Step 28: diagnostic residual alignment for SpaceNet8 post/pre georegridded pairs.
No pixels or labels are modified. Phase-correlation estimates are screening signals,
NOT validated positional accuracy (flood/season/shadows may confound estimates).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import rasterio


def rgb8(ds, limit=1200):
    scale = min(1., limit / max(ds.width, ds.height))
    h, w = max(32, round(ds.height * scale)), max(32, round(ds.width * scale))
    from rasterio.enums import Resampling
    x = ds.read([1, 2, 3], out_shape=(3, h, w), resampling=Resampling.bilinear).transpose(1, 2, 0).astype(np.float32)
    valid = ds.dataset_mask(out_shape=(h, w), resampling=Resampling.nearest) > 0
    out = np.zeros_like(x, dtype=np.uint8)
    for ch in range(3):
        a = x[:, :, ch]
        finite = valid & np.isfinite(a)
        if finite.sum() < 100:
            continue
        lo, hi = np.percentile(a[finite], [2, 98])
        out[:, :, ch] = (255 * np.clip((a - lo) / max(1e-5, hi-lo), 0, 1)).astype(np.uint8)
    return out, valid, (ds.height / h, ds.width / w)


def edge_image(rgb, valid):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag[~valid] = 0
    return mag


def analyze(record, outdir, make_preview):
    aligned, post = Path(record['output']), Path(record['post'])
    if not aligned.exists() or not post.exists():
        return {'status': 'missing_file', 'detail': str(aligned if not aligned.exists() else post)}
    with rasterio.open(aligned) as pa, rasterio.open(post) as po:
        if (pa.crs != po.crs or pa.width != po.width or pa.height != po.height
                or not pa.transform.almost_equals(po.transform)):
            return {'status': 'grid_mismatch'}
        if pa.count < 3 or po.count < 3:
            return {'status': 'insufficient_bands'}
        a, ma, scale = rgb8(pa)
        b, mb, _ = rgb8(po)
    valid = ma & mb
    coverage = float(valid.mean())
    if coverage < .90:
        return {'status': 'low_coverage', 'coverage': coverage}
    ga, gb = edge_image(a, valid), edge_image(b, valid)
    # Exclude black/no-data borders, use a Hann window to reduce edge artifacts.
    h, w = ga.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(ga * hann, gb * hann)
    dx, dy = shift[0] * scale[1], shift[1] * scale[0]
    # These are triage thresholds, not validated geodetic tolerances.
    status = 'review' if (abs(dx) > 2 or abs(dy) > 2 or response < .12) else 'candidate_ok'
    result = {'status': status, 'coverage': coverage, 'shift_dx_post_pixels': round(float(dx), 3),
              'shift_dy_post_pixels': round(float(dy), 3), 'phase_response': round(float(response), 4),
              'note': 'Phase correlation is diagnostic only; changes in flood cover can bias the estimate'}
    if make_preview:
        preview = np.concatenate([a, b, np.stack([a[:,:,0], b[:,:,1], b[:,:,2]], -1)], axis=1)
        fname = f"{record['region']}_{record['row']:04d}_pre_post_overlay.jpg"
        cv2.imwrite(str(outdir / fname), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
        result['preview'] = str(outdir / fname)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', default=r'E:\Flood_AI\results\spacenet8_georegrid\step26_report.json')
    ap.add_argument('--out', default=r'E:\Flood_AI\results\spacenet8_residual_audit')
    ap.add_argument('--max-per-region', type=int, default=0, help='0 audits all existing regridded records')
    ap.add_argument('--previews', type=int, default=3, help='Maximum previews per region')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    if not report_path.exists():
        ap.error(f'Missing Step 26 report: {report_path}')
    records = json.loads(report_path.read_text(encoding='utf-8')).get('records', [])
    success = [r for r in records if r.get('status') == 'geospatially_regridded']
    counts_input = Counter(r.get('region') for r in success)
    print('Step 26 successful pairs:', dict(counts_input))
    if len(success) < 801:
        print('NOTICE: fewer than 801 regridded records; this is a PARTIAL audit.')
        print('For full Step 26: python step26_align_prepost.py --max-per-region 0 --execute')
    selected=[]
    by_region=Counter()
    for r in success:
        if args.max_per_region > 0 and by_region[r['region']] >= args.max_per_region:
            continue
        by_region[r['region']] += 1
        selected.append(r)
    previews=Counter(); results=[]
    for r in selected:
        base = {'region': r['region'], 'row': r['row'], 'label': r['label']}
        try:
            detail = analyze(r, out, previews[r['region']] < args.previews)
            if detail.get('preview'):
                previews[r['region']] += 1
            base.update(detail)
        except Exception as exc:
            base.update(status='error', detail=f'{type(exc).__name__}: {exc}')
        results.append(base)
        print(base['region'], base['row'], base['status'], base.get('shift_dx_post_pixels'), base.get('shift_dy_post_pixels'))
    with (out/'pair_audit.csv').open('w', newline='', encoding='utf-8') as f:
        cols=['region','row','label','status','coverage','shift_dx_post_pixels','shift_dy_post_pixels','phase_response','detail','preview','note']
        writer=csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); writer.writeheader(); writer.writerows(results)
    summary={'audited_pairs':len(results), 'available_regridded_pairs':len(success),
             'status_counts':dict(Counter(x['status'] for x in results)),
             'note':'Automated shifts are diagnostic, not proof of subpixel registration. Review previews and strong shifts manually.'}
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Saved:', out/'summary.json')

if __name__=='__main__':
    main()
