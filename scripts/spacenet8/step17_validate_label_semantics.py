from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, json


def norm(v):
    if v is None or str(v).strip().lower() in ('', 'none', 'null', 'nan'):
        return 'unknown'
    return str(v).strip().lower()


def main():
    ap = argparse.ArgumentParser(description='SpaceNet8 per-object flood-label audit; does not create masks')
    ap.add_argument('--root', default=r'E:\Flood_AI\datasets\SpaceNet8')
    ap.add_argument('--out', default=r'E:\Flood_AI\results\spacenet8_label_audit')
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for region in ('Germany', 'Louisiana_East'):
        ann = root / region / 'annotations'
        if not ann.exists():
            print('MISSING annotations folder:', ann)
            continue
        counts = Counter()
        for path in sorted(ann.rglob('*.geojson')):
            try:
                data = json.loads(path.read_text(encoding='utf-8-sig'))
            except Exception as exc:
                print('FAILED reading:', path, exc)
                continue
            for feat in data.get('features', []):
                props = feat.get('properties') or {}
                geom = (feat.get('geometry') or {}).get('type')
                building = norm(props.get('building'))
                highway = norm(props.get('highway'))
                flooded = norm(props.get('flooded'))
                if building != 'unknown' and highway != 'unknown':
                    kind = 'ambiguous_both'
                elif building == 'yes':
                    kind = 'building'
                elif highway != 'unknown':
                    kind = 'road'
                else:
                    kind = 'unclassified'
                counts[(kind, flooded, str(geom))] += 1
        for (kind, flooded, geom), count in sorted(counts.items()):
            rows.append({'region': region, 'object_type': kind,
                         'flooded': flooded, 'geometry': geom, 'count': count})
        print(region, 'feature count:', sum(counts.values()))
        for kind in ('building','road','ambiguous_both','unclassified'):
            print(' ', kind, {status: sum(v for (k,f,g),v in counts.items() if k == kind and f == status)
                               for status in ('yes','no','unknown')})
    p = out / 'object_flood_crosstab.csv'
    with p.open('w', newline='', encoding='utf-8') as handle:
        w = csv.DictWriter(handle, fieldnames=['region','object_type','flooded','geometry','count'])
        w.writeheader(); w.writerows(rows)
    print('Saved:', p)
    print('No masks created; label convention must be confirmed before mapping unknown to background.')

if __name__ == '__main__':
    main()
