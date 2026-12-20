#!/usr/bin/env python3
"""Step 71 — read-only CrisisMMD pair, completeness and leakage audit.

Usage (Windows):
  python step71_crisismmd_pair_leakage_audit.py --preflight
  python step71_crisismmd_pair_leakage_audit.py --audit
  python step71_crisismmd_pair_leakage_audit.py --verify
  python step71_crisismmd_pair_leakage_audit.py --remote-inventory  # optional network metadata lookup

No training, automatic splitting, downloads, inferred labels or changes to source data.
Uses only the standard library unless --remote-inventory is requested, which
requires huggingface_hub 0.36.2 compatible with Transformers 4.42.3.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

TASKS = ('humanitarian', 'informative', 'damage')
SPLITS = ('train', 'dev', 'test')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp'}
DEFAULT_ROOT = Path(r'E:\Flood_AI')
SOURCE_REPO = 'QCRI/CrisisMMD'


def stamp(): return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def load_records(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if isinstance(data, list): return data
    if isinstance(data, dict):
        for key in ('records', 'data', 'examples', 'items'):
            if isinstance(data.get(key), list): return data[key]
    raise ValueError('Unrecognized JSON records schema: ' + str(path))


def image_file_index(base):
    root = base / 'data_image'
    exact = {}
    by_name = defaultdict(list)
    if root.is_dir():
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT:
                rel = p.relative_to(base).as_posix().casefold()
                exact[rel] = p
                by_name[p.name.casefold()].append(p)
    return exact, by_name


def image_resolution(base, raw_path, exact, by_name):
    if not isinstance(raw_path, str) or not raw_path.strip():
        return ('no_reference', None)
    ref = raw_path.replace('\\', '/').strip().lstrip('/')
    if '..' in Path(ref).parts:
        return ('unsafe_reference', None)
    rel = ref.casefold()
    if rel in exact:
        return ('exact', exact[rel])
    filename = Path(ref).name.casefold()
    candidates = by_name.get(filename, [])
    if len(candidates) == 1:
        return ('unique_filename_fallback', candidates[0])
    if len(candidates) > 1:
        return ('ambiguous_filename', None)
    return ('missing', None)


def distinct_stats(values):
    return {'distinct': len(values), 'example': sorted(values)[:10]}


def audit(root):
    base = root / 'datasets' / 'CrisisMMD_v2' / 'hf_snapshot'
    out = root / 'results' / 'step71_crisismmd_pair_audit'
    if not base.is_dir():
        raise SystemExit('Dataset directory absent: ' + str(base))
    exact, by_name = image_file_index(base)
    report = {'stage': 71, 'created_utc': stamp(), 'status': 'READ_ONLY_AUDIT_COMPLETE',
              'root': str(root), 'dataset_root': str(base), 'source_repository': SOURCE_REPO,
              'training_performed': False, 'splits_created': False, 'data_downloaded': False,
              'source_sha256': {}, 'image_files_found': len(exact), 'tasks': {},
              'cross_split': {}, 'cross_task': {}, 'event_partition_feasibility': {},
              'warnings': [], 'training_ready_full_multimodal': False}
    rows_by_task = {}
    all_by_task = {}
    summary_csv = []
    event_csv = []
    for task in TASKS:
        split_rows = {}
        counts = {}
        all_pairs = defaultdict(set)
        for split in SPLITS:
            p = base / task / (split + '.json')
            if not p.is_file():
                report['warnings'].append('MISSING_ANNOTATIONS: ' + str(p))
                continue
            records = load_records(p)
            report['source_sha256'][f'{task}/{split}'] = {'path': str(p), 'sha256': sha256(p)}
            events = Counter()
            labels = Counter()
            statuses = Counter()
            tweet_to_images = defaultdict(set)
            image_ids = Counter()
            tweet_ids = Counter()
            pair_ids = Counter()
            text_missing = 0
            invalid_records = 0
            image_paths = set()
            sample_bad = []
            ids = {'tweet': set(), 'image': set(), 'pair': set()}
            for idx, r in enumerate(records):
                if not isinstance(r, dict):
                    invalid_records += 1
                    continue
                ev = str(r.get('event_name') or 'UNKNOWN').strip()
                label = str(r.get('label') if r.get('label') is not None else 'UNLABELED')
                tw = str(r.get('tweet_id') or '').strip()
                im = str(r.get('image_id') or '').strip()
                text = str(r.get('tweet_text') or '').strip()
                path = r.get('image_path')
                event_key = ev.casefold()
                events[ev] += 1
                labels[label] += 1
                text_missing += not bool(text)
                status, resolved = image_resolution(base, path, exact, by_name)
                statuses[status] += 1
                if resolved is not None:
                    image_paths.add(str(resolved.resolve()).casefold())
                elif len(sample_bad) < 10:
                    sample_bad.append({'record_number': idx, 'event': ev, 'image_id': im,
                                       'image_path': path, 'status': status})
                if tw: tweet_ids[tw] += 1; ids['tweet'].add(tw)
                if im: image_ids[im] += 1; ids['image'].add(im)
                if tw and im:
                    pair = tw + '|' + im
                    pair_ids[pair] += 1; ids['pair'].add(pair)
                    all_pairs[pair].add(split)
                if tw and im: tweet_to_images[tw].add(im)
            stats = {'rows': len(records), 'invalid_records': invalid_records,
                     'labels': dict(sorted(labels.items())), 'events': dict(sorted(events.items())),
                     'image_resolution': dict(sorted(statuses.items())),
                     'text_missing': text_missing,
                     'exact_image_links': statuses['exact'],
                     'unique_filename_fallback_links': statuses['unique_filename_fallback'],
                     'resolved_image_links': statuses['exact'] + statuses['unique_filename_fallback'],
                     'distinct_resolved_image_files': len(image_paths),
                     'unique_tweet_ids': len(tweet_ids), 'unique_image_ids': len(image_ids),
                     'unique_tweet_image_pairs': len(pair_ids),
                     'duplicate_pair_rows': sum(n - 1 for n in pair_ids.values() if n > 1),
                     'duplicate_image_id_rows': sum(n - 1 for n in image_ids.values() if n > 1),
                     'tweets_with_multiple_images': sum(len(v) > 1 for v in tweet_to_images.values()),
                     'sample_unresolved_references': sample_bad}
            counts[split] = stats
            split_rows[split] = {'ids': ids, 'events': set(events), 'labels': labels}
            summary_csv.append({'task': task, 'split': split, 'rows': len(records),
                                'resolved_links': stats['resolved_image_links'],
                                'exact_links': statuses['exact'],
                                'fallback_links': statuses['unique_filename_fallback'],
                                'missing_links': statuses['missing'], 'ambiguous_links': statuses['ambiguous_filename'],
                                'unique_pairs': len(pair_ids), 'duplicate_pair_rows': stats['duplicate_pair_rows'],
                                'text_missing': text_missing})
            for e, n in sorted(events.items()): event_csv.append({'task': task, 'split': split, 'event': e, 'count': n})
        rows_by_task[task] = split_rows
        all_by_task[task] = all_pairs
        report['tasks'][task] = counts
        overlaps = {}
        for a, b in [('train','dev'), ('train','test'), ('dev','test')]:
            if a not in split_rows or b not in split_rows: continue
            ka, kb = split_rows[a], split_rows[b]
            overlaps[f'{a}_vs_{b}'] = {
                'shared_events': sorted(ka['events'] & kb['events']),
                'shared_tweet_ids': len(ka['ids']['tweet'] & kb['ids']['tweet']),
                'shared_image_ids': len(ka['ids']['image'] & kb['ids']['image']),
                'shared_tweet_image_pairs': len(ka['ids']['pair'] & kb['ids']['pair'])}
        report['cross_split'][task] = overlaps
        all_events = sorted(set().union(*(s['events'] for s in split_rows.values()))) if split_rows else []
        report['event_partition_feasibility'][task] = {
            'observed_event_count': len(all_events), 'events': all_events,
            'event_disjoint_partition_possible_in_principle': len(all_events) >= 3,
            'held_out_event_selected': False,
            'warning': 'Feasibility only: per-event coverage, class counts, duplicate groups, source provenance and statistical precision require review before locking a split.'}
    # Cross-task repetition expected; report it rather than calling it leakage.
    for a,b in [('humanitarian','informative'),('humanitarian','damage'),('informative','damage')]:
        aa = set(all_by_task[a]); bb = set(all_by_task[b]);
        report['cross_task'][a+'_vs_'+b] = {
            'shared_tweet_image_pairs': len(aa & bb),
            'interpretation': 'Expected multi-task reuse; only leakage if assigned to incompatible splits across tasks.'}
        split_of_a = all_by_task[a]; split_of_b = all_by_task[b]
        conflicts = sum(any(sa != sb for sa in split_of_a[p] for sb in split_of_b[p]) for p in aa & bb)
        report['cross_task'][a+'_vs_'+b]['pairs_with_different_publisher_split_names'] = conflicts
    if len(exact) == 0: report['warnings'].append('No local images found; cannot train multimodal model.')
    if any(s['resolved_image_links'] < s['rows'] for t in report['tasks'].values() for s in t.values()):
        report['warnings'].append('Incomplete local images: do not claim full multimodal benchmark reproduction.')
    if any(v['shared_events'] for task in report['cross_split'].values() for v in task.values()):
        report['warnings'].append('Publisher splits share disaster events and are not event-disjoint.')
    report['warnings'] += [
        'Cross-split ID overlap is not a semantic/near-duplicate image or text audit; perceptual and normalized-text checks require a separate protocol.',
        'Exact file path resolution confirms linkage only; content validity and agreement of text/image labels remain unverified.',
        'Event-held-out splits must be designed and frozen before model selection, not selected for desirable test results.',
        'Do not treat English CrisisMMD as evidence of cross-lingual performance.',
        'No images, annotations, labels, or publisher splits were modified.'
    ]
    out.mkdir(parents=True, exist_ok=True)
    def export_csv(name, records, fields):
        with open(out/name, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=fields);w.writeheader();w.writerows(records)
    export_csv('step71_task_split_summary.csv', summary_csv,
               ['task','split','rows','resolved_links','exact_links','fallback_links','missing_links','ambiguous_links','unique_pairs','duplicate_pair_rows','text_missing'])
    export_csv('step71_event_counts.csv', event_csv, ['task','split','event','count'])
    save_json(out/'step71_report.json', report)
    lines = ['# Step 71 — CrisisMMD pairing and leakage audit', '',
             f'Created (UTC): {report["created_utc"]}', '',
             f'Detected image files: **{len(exact):,}**', '',
             '| Task | Split | Rows | Resolved image links | Unique tweet-image pairs |',
             '|---|---|---:|---:|---:|']
    for row in summary_csv:
        lines.append(f'| {row["task"]} | {row["split"]} | {row["rows"]:,} | {row["resolved_links"]:,} | {row["unique_pairs"]:,} |')
    lines += ['', '## Overlap in publisher splits', '']
    for task, pairs in report['cross_split'].items():
        for splits, x in pairs.items():
            lines.append(f'- {task} {splits}: {len(x["shared_events"])} shared events, {x["shared_tweet_ids"]} shared tweet IDs, {x["shared_image_ids"]} shared image IDs, {x["shared_tweet_image_pairs"]} shared tweet-image pairs')
    lines += ['', '## Warnings', ''] + ['- '+w for w in report['warnings']]
    (out/'STEP71_REVIEW.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return out, report


def remote_inventory():
    try:
        import huggingface_hub
        from huggingface_hub import list_repo_files
    except ImportError:
        raise SystemExit('Optional online inventory requires: python -m pip install "huggingface_hub==0.36.2"')
    names = list_repo_files(SOURCE_REPO, repo_type='dataset')
    images = [n for n in names if n.startswith('data_image/') and Path(n).suffix.lower() in IMAGE_EXT]
    return {'repository': SOURCE_REPO, 'remote_files_listed': len(names),
            'remote_image_files_listed': len(images), 'remote_image_path_examples': images[:10],
            'note': 'Remote file listing does not download files or prove local image correctness.'}


def verify(root):
    out = root/'results'/'step71_crisismmd_pair_audit'
    f = out/'step71_report.json'
    if not f.is_file(): raise SystemExit('Missing step71_report.json; run --audit first.')
    report = json.loads(f.read_text(encoding='utf-8'))
    if report.get('stage') != 71 or report.get('status') != 'READ_ONLY_AUDIT_COMPLETE':
        raise SystemExit('Invalid stage/status in report.')
    failures = []
    for key, obj in report['source_sha256'].items():
        p = Path(obj['path'])
        if not p.is_file() or sha256(p) != obj['sha256']: failures.append(key)
    if failures: raise SystemExit('FAILED: changed/missing source annotation files: '+ ', '.join(failures))
    print('PASS: all',len(report['source_sha256']),'annotation file hashes match.')
    print('Note: this does not validate image contents, dataset completeness, or unseen-event test readiness.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--audit', action='store_true')
    group.add_argument('--verify', action='store_true')
    group.add_argument('--remote-inventory', action='store_true')
    args = ap.parse_args()
    base = args.root/'datasets'/'CrisisMMD_v2'/'hf_snapshot'
    if args.preflight:
        print('Dataset:',base,'exists:',base.is_dir())
        for task in TASKS:
            print(task, {s:(base/task/(s+'.json')).is_file() for s in SPLITS})
        print('Local image directory exists:', (base/'data_image').is_dir())
    elif args.audit:
        out,report = audit(args.root)
        print('Step 71 audit report:',out/'step71_report.json')
        print('Images detected:',report['image_files_found'])
        print('Publisher event-disjoint:', not any(v['shared_events'] for t in report['cross_split'].values() for v in t.values()))
        print('Training-ready full multimodal:',report['training_ready_full_multimodal'])
    elif args.verify: verify(args.root)
    else:
        print(json.dumps(remote_inventory(), indent=2))

if __name__ == '__main__': main()
