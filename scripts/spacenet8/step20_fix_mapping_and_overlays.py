"""SpaceNet8 authoritative mapping and geometry overlay audit (read-only).

Usage:
  python step20_fix_mapping_and_overlays.py --root E:\\Flood_AI\\datasets\\SpaceNet8 --out E:\\Flood_AI\\results\\spacenet8_mapping --max-overlays 5

Never assumes pre/post pixel coregistration; never creates segmentation training masks.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from PIL import Image

REGIONS = {"Germany": "Germany_Training_Public_label_image_mapping.csv",
           "Louisiana_East": "Louisiana-East_Training_Public_label_image_mapping.csv"}
COLUMNS = ["label", "pre-event image", "post-event image 1", "post-event image 2"]


def lookup_file(region, filename, hint=None):
    if not isinstance(filename, str) or not filename.strip():
        return None, "not_specified"
    filename = Path(filename).name
    locations = [region / hint / filename] if hint else []
    locations += [region / filename]
    matches = [p for p in locations if p.is_file()]
    if len(matches) == 1:
        return matches[0], "ok"
    # Restrict to exact filename match and verify unique occurrence.
    matches = sorted(set(p for p in region.rglob(filename) if p.is_file() and p.name == filename))
    if len(matches) == 1:
        return matches[0], "ok"
    return None, "missing" if not matches else "ambiguous"


def overlay(post_path, annotation_path, output_path):
    with rasterio.open(post_path) as ds:
        if not ds.crs:
            raise ValueError("post image lacks CRS")
        raw = ds.read(indexes=[1, 2, 3] if ds.count >= 3 else [1])
        raw = np.nan_to_num(raw.astype("float32"))
        channels = []
        for arr in raw:
            lo, hi = np.percentile(arr, [1, 99])
            channels.append(np.clip((arr - lo) * 255 / max(hi - lo, 1e-6), 0, 255).astype("uint8"))
        rgb = np.stack(channels, axis=-1)
        if rgb.shape[-1] == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        with open(annotation_path, encoding="utf-8") as f:
            data = json.load(f)
        # SpaceNet8 geographic GeoJSON labels; do not assume a custom CRS property.
        source_crs = (data.get("crs") or {}).get("properties", {}).get("name") or "EPSG:4326"
        shapes = []
        for feature in data.get("features", []):
            geom = feature.get("geometry")
            if not geom:
                continue
            try:
                geom = transform_geom(source_crs, ds.crs, geom, antimeridian_cutting=False)
                shapes.append((geom, 1))
            except Exception:
                continue
        if not shapes:
            raise ValueError("no usable annotation geometries")
        mask = rasterize(shapes, out_shape=(ds.height, ds.width), transform=ds.transform,
                         fill=0, all_touched=True, dtype="uint8")
        if not mask.any():
            raise ValueError("annotation geometry has no overlap with post-image pixels")
        # Red pixel overlay; output is for human inspection, not training.
        result = rgb.copy()
        target = mask.astype(bool)
        result[target] = (0.55 * result[target] + 0.45 * np.array([255, 25, 25])).astype("uint8")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result).save(output_path)
        return int(mask.sum()), int(len(shapes))


def process(root, out, max_overlays):
    out.mkdir(parents=True, exist_ok=True)
    overall = {}
    for name, mapping_file in REGIONS.items():
        region = root / name
        mapping = region / mapping_file
        if not mapping.exists():
            print(f"{name}: MISSING mapping CSV: {mapping}")
            continue
        df = pd.read_csv(mapping, dtype=str).fillna("")
        missing_columns = [x for x in COLUMNS if x not in df.columns]
        if missing_columns:
            print(f"{name}: STOP, missing columns: {missing_columns}")
            continue
        records = []
        counts = Counter()
        overlay_count = 0
        for rownum, r in df.iterrows():
            label, label_status = lookup_file(region, r["label"], "annotations")
            pre, pre_status = lookup_file(region, r["pre-event image"], "PRE-event")
            post, post_status = lookup_file(region, r["post-event image 1"], "POST-event")
            post2, post2_status = lookup_file(region, r["post-event image 2"], "POST-event")
            statuses = [label_status, pre_status, post_status]
            status = "ready_for_visual_audit" if statuses == ["ok"] * 3 else ";".join(statuses)
            area_px = ""
            feature_count = ""
            if status == "ready_for_visual_audit" and overlay_count < max_overlays:
                try:
                    overlay_path = out / name / "overlays" / f"{rownum:05d}_{Path(r['label']).stem}.png"
                    area_px, feature_count = overlay(post, label, overlay_path)
                    overlay_count += 1
                    counts["overlay_created"] += 1
                except Exception as e:
                    counts["overlay_failed"] += 1
                    print(f"{name} row {rownum}: overlay skipped: {e}")
            counts[status] += 1
            records.append({"row_index": rownum, "region": name, "label": str(label or ""),
                            "pre_image": str(pre or ""), "post_image": str(post or ""),
                            "post_image_2": str(post2 or ""), "post2_status": post2_status,
                            "status": status, "sample_overlay_pixels": area_px,
                            "sample_feature_count": feature_count})
        output = out / name
        output.mkdir(parents=True, exist_ok=True)
        with (output / "verified_triplets.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys() if records else ["status"])
            writer.writeheader()
            writer.writerows(records)
        summary = {"region": name, "mapping_rows": len(df), "status_counts": dict(counts),
                   "overlay_created": overlay_count,
                   "note": "Ready means file triplet resolved; pixel coregistration and label semantics are NOT validated."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        overall[name] = summary
        print(f"{name}: {json.dumps(summary)}")
    (out / "summary_all.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-overlays", type=int, default=5)
    a = p.parse_args()
    process(a.root, a.out, max(a.max_overlays, 0))

if __name__ == "__main__":
    main()
