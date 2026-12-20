"""SpaceNet 8: geospatially regrid pre-event rasters to post-event pixel grid.

This is NOT feature-based image coregistration and generates NO segmentation labels.
Dry-run is the default. Use --execute to write GeoTIFFs.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.coords import disjoint_bounds

REGIONS = {
    "Germany": "Germany_Training_Public_label_image_mapping.csv",
    "Louisiana_East": "Louisiana-East_Training_Public_label_image_mapping.csv",
}


def unique_file(folder, basename):
    if not basename or basename.lower() == "nan":
        return None, "blank"
    matches = list(folder.rglob(Path(basename).name))
    if len(matches) != 1:
        return None, f"matches={len(matches)}"
    return matches[0], "ok"


def inspect_and_align(pre_path, post_path, out_path, execute):
    with rasterio.open(pre_path) as src, rasterio.open(post_path) as dst:
        if not src.crs or not dst.crs:
            return "missing_crs", "No CRS found", None
        if src.count < 3 or dst.count < 3:
            return "unsupported_bands", "Requires at least 3 bands in both rasters", None
        # In destination CRS, determine whether the scenes overlap at all.
        sb = transform_bounds(src.crs, dst.crs, *src.bounds, densify_pts=21)
        if disjoint_bounds(sb, dst.bounds):
            return "no_geographic_overlap", "Image geographic footprints are disjoint", None
        same_grid = (src.crs == dst.crs and src.width == dst.width and
                     src.height == dst.height and src.transform.almost_equals(dst.transform))
        meta = {
            "source_pre_size": [src.width, src.height],
            "post_size": [dst.width, dst.height],
            "same_grid_before": bool(same_grid),
            "pre_crs": str(src.crs), "post_crs": str(dst.crs),
            "post_transform": tuple(dst.transform)[:6],
        }
        if not execute:
            return "ready_for_geospatial_regrid", "Dry-run only; no image written", meta
        profile = dst.profile.copy()
        profile.update(count=3, dtype="uint8", nodata=0, compress="deflate", predictor=2)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Warp optical pre image to the post grid, with explicit source-valid mask.
        arr = np.zeros((3, dst.height, dst.width), dtype=np.uint8)
        for b in range(1, 4):
            reproject(
                source=rasterio.band(src, b), destination=arr[b-1],
                src_transform=src.transform, src_crs=src.crs,
                src_nodata=src.nodata, dst_transform=dst.transform,
                dst_crs=dst.crs, dst_nodata=0,
                resampling=Resampling.bilinear,
                init_dest_nodata=True,
            )
        # A binary footprint mask using src.dataset_mask; do not confuse with black pixels.
        coverage = np.zeros((dst.height, dst.width), dtype=np.uint8)
        reproject(
            source=src.dataset_mask(), destination=coverage,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst.transform, dst_crs=dst.crs,
            src_nodata=0, dst_nodata=0,
            resampling=Resampling.nearest,
            init_dest_nodata=True,
        )
        # Save pre on the post grid; output has 3 bands only and a GDAL dataset mask.
        with rasterio.open(out_path, "w", **profile) as out:
            out.write(arr)
            out.write_mask(coverage)
        meta["pre_coverage_fraction_on_post_grid"] = float(np.mean(coverage > 0))
        return "geospatially_regridded", "Regrid completed; geometric coregistration still unverified", meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=r"E:\Flood_AI\datasets\SpaceNet8")
    p.add_argument("--out", default=r"E:\Flood_AI\results\spacenet8_georegrid")
    p.add_argument("--max-per-region", type=int, default=5, help="0 means all mapping rows")
    p.add_argument("--execute", action="store_true", help="Write aligned pre-event GeoTIFFs")
    args = p.parse_args()
    root, out = Path(args.root), Path(args.out)
    if not root.is_dir():
        p.error(f"Dataset root missing: {root}")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for region, csvname in REGIONS.items():
        folder = root / region
        mapping = folder / csvname
        if not mapping.exists():
            results.append({"region": region, "status": "missing_mapping", "path": str(mapping)})
            continue
        with mapping.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            expected = {"label", "pre-event image", "post-event image 1"}
            if not expected.issubset(reader.fieldnames or []):
                results.append({"region":region,"status":"invalid_columns","columns":reader.fieldnames})
                continue
            for index, row in enumerate(reader):
                if args.max_per_region > 0 and index >= args.max_per_region:
                    break
                label = str(row["label"]).strip()
                pre, pe = unique_file(folder / "PRE-event", str(row["pre-event image"]).strip())
                post, po = unique_file(folder / "POST-event", str(row["post-event image 1"]).strip())
                annotation, ae = unique_file(folder / "annotations", label)
                record = {"region":region,"row":index,"label":label,
                          "pre":str(pre) if pre else None,"post":str(post) if post else None,
                          "annotation":str(annotation) if annotation else None}
                if not pre or not post or not annotation:
                    record.update(status="missing_or_nonunique_inputs",detail=f"pre={pe},post={po},label={ae}")
                else:
                    target = out / region / f"{Path(label).stem}_aligned_pre.tif"
                    try:
                        status, detail, metadata = inspect_and_align(pre,post,target,args.execute)
                        record.update(status=status, detail=detail, output=str(target) if args.execute and status=="geospatially_regridded" else None, metadata=metadata)
                    except Exception as exc:
                        record.update(status="error", detail=f"{type(exc).__name__}: {exc}")
                results.append(record)
                print(region, index, record["status"], record.get("detail",""))
    report = {"mode":"execute" if args.execute else "dry_run",
              "note":"Geo-regridding does not establish feature-level pixel coregistration or label validity.",
              "counts":dict(Counter(r["status"] for r in results)),"records":results}
    path = out / "step26_report.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Report:",path)

if __name__ == "__main__":
    main()
