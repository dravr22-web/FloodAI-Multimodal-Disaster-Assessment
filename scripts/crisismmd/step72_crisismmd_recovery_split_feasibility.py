#!/usr/bin/env python3
"""Step 72 — CrisisMMD missing-image recovery and unified split feasibility.

Read-only audit unless --recover-images is explicitly invoked. No GPU or training,
no alteration of original annotations, and no creation/selection of new splits.
Compatible with huggingface_hub==0.36.2 and transformers==4.42.3.

Examples:
  python step72_crisismmd_recovery_split_feasibility.py --preflight
  python step72_crisismmd_recovery_split_feasibility.py --audit
  python step72_crisismmd_recovery_split_feasibility.py --remote-check
  python step72_crisismmd_recovery_split_feasibility.py --recover-images --max-downloads 500
  python step72_crisismmd_recovery_split_feasibility.py --recover-images
  python step72_crisismmd_recovery_split_feasibility.py --audit
  python step72_crisismmd_recovery_split_feasibility.py --verify
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import csv

ROOT = Path(r'E:\Flood_AI')
REPO = 'QCRI/CrisisMMD'
TASKS = ('humanitarian', 'informative', 'damage')
SPLITS = ('train', 'dev', 'test')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def utc(): return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def put_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    tmp.replace(path)


def load_rows(path):
    x = json.loads(path.read_text(encoding='utf-8-sig'))
    if isinstance(x, list): return x
    if isinstance(x, dict):
        for k in ('data', 'records', 'items', 'examples'):
            if isinstance(x.get(k), list): return x[k]
    raise ValueError('Unsupported annotation format: ' + str(path))


def reference(value):
    if not isinstance(value, str): return None
    text = value.strip().replace('\\', '/')
    if not text: return None
    p = PurePosixPath(text)
    if p.is_absolute() or '..' in p.parts or not str(p).startswith('data_image/'):
        return None
    if p.suffix.lower() not in EXTENSIONS: return None
    return str(p)


def scan_images(base):
    images = {}
    byname = defaultdict(list)
    img_root = base / 'data_image'
    if img_root.exists():
        for p in img_root.rglob('*'):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                rel = p.relative_to(base).as_posix()
                images[rel.casefold()] = rel
                byname[p.name.casefold()].append(rel)
    return images, byname


def available(ref, images, byname):
    if ref is None: return 'invalid_or_missing_path', None
    if ref.casefold() in images: return 'exact', images[ref.casefold()]
    names = byname.get(PurePosixPath(ref).name.casefold(), [])
    if len(names) == 1: return 'unique_filename_elsewhere', names[0]
    if len(names) > 1: return 'ambiguous_filename', None
    return 'absent', None


class UnionFind:
    def __init__(self): self.parent = {}; self.size = {}
    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x; self.size[x] = 1
            return x
        v = x
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b: return
        if self.size[a] < self.size[b]: a, b = b, a
        self.parent[b] = a; self.size[a] += self.size[b]


def audit(root):
    base = root / 'datasets' / 'CrisisMMD_v2' / 'hf_snapshot'
    out = root / 'results' / 'step72_crisismmd_recovery_feasibility'
    if not base.is_dir(): raise SystemExit('Missing dataset folder: ' + str(base))
    images, byname = scan_images(base)
    source_hashes = {}
    stats = {}
    event_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    missing_by_event = Counter()
    missing_paths = set()
    linked_paths = set()
    rows_union = []
    uf = UnionFind()
    key_split_occurrences = defaultdict(set)
    path_cross_task = defaultdict(set)
    for task in TASKS:
        for split in SPLITS:
            p = base / task / (split + '.json')
            if not p.is_file(): raise SystemExit('Required annotations missing: ' + str(p))
            source_hashes[f'{task}/{split}'] = {'path': str(p), 'sha256': digest(p)}
            rows = load_rows(p)
            if not all(isinstance(row, dict) for row in rows): raise SystemExit('Malformed records: ' + str(p))
            counter = Counter()
            seen_pairs = set()
            for i, row in enumerate(rows):
                ref = reference(row.get('image_path'))
                status, actual = available(ref, images, byname)
                event = str(row.get('event_name') or 'UNKNOWN')
                lab = str(row.get('label') or 'UNLABELED')
                tweet = str(row.get('tweet_id') or '').strip()
                imgid = str(row.get('image_id') or '').strip()
                pair = (tweet, imgid)
                counter['rows'] += 1
                counter['image_' + status] += 1
                if not str(row.get('tweet_text') or '').strip(): counter['missing_text'] += 1
                if pair in seen_pairs: counter['same_task_split_duplicate_pairs'] += 1
                seen_pairs.add(pair)
                event_counts[task][event][split][lab] += 1
                if status in ('absent', 'invalid_or_missing_path', 'ambiguous_filename'):
                    missing_by_event[event] += 1
                    if status == 'absent': missing_paths.add(ref)
                else: linked_paths.add(actual)
                # Union connected record identities across all tasks and publisher splits.
                nodes = []
                if tweet: nodes.append('tweet:' + tweet)
                if imgid: nodes.append('image:' + imgid)
                if ref: nodes.append('path:' + ref.casefold())
                if not nodes:
                    nodes = [f'row:{task}/{split}/{i}']
                anchor = nodes[0]
                for node in nodes[1:]: uf.union(anchor, node)
                rows_union.append((anchor, task, split, event, status in ('exact', 'unique_filename_elsewhere')))
                if tweet: key_split_occurrences['tweet:' + tweet].add((task, split))
                if imgid: key_split_occurrences['image:' + imgid].add((task, split))
                if ref: path_cross_task[ref.casefold()].add((task, split))
            stats[task + '/' + split] = dict(counter)
    groups = defaultdict(lambda: {'events': set(), 'publisher_splits': set(), 'tasks': set(), 'records': 0, 'linked_records': 0})
    for node, task, split, event, linked in rows_union:
        k = uf.find(node)
        g = groups[k]
        g['events'].add(event)
        g['publisher_splits'].add(split)
        g['tasks'].add(task)
        g['records'] += 1
        g['linked_records'] += int(linked)
    split_conflicts = sum(len(g['publisher_splits']) > 1 for g in groups.values())
    cross_event_groups = sum(len(g['events']) > 1 for g in groups.values())
    linked_groups = sum(g['linked_records'] > 0 for g in groups.values())
    cross_task_groups = sum(len(g['tasks']) > 1 for g in groups.values())
    conflicts_with_linked = sum(len(g['publisher_splits']) > 1 and g['linked_records'] > 0 for g in groups.values())
    # Account for event-disjoint feasibility without creating a split or choosing test events.
    event_summary = []
    for event in sorted({ev for task in event_counts.values() for ev in task}):
        obj = {'event': event}
        for task in TASKS:
            labels = Counter()
            for split in SPLITS: labels.update(event_counts[task][event][split])
            obj[f'{task}_total'] = sum(labels.values())
            obj[f'{task}_observed_classes'] = len(labels)
            obj[f'{task}_label_counts'] = dict(labels)
        obj['missing_image_references_across_tasks'] = missing_by_event[event]
        event_summary.append(obj)
    report = {
        'stage': 72, 'created_utc': utc(), 'status': 'LOCAL_READ_ONLY_AUDIT_COMPLETE',
        'root': str(root), 'dataset_root': str(base), 'official_repo': REPO,
        'training_performed': False, 'new_splits_created': False, 'test_event_selected': False,
        'source_sha256': source_hashes,
        'local_image_files': len(images), 'unique_missing_image_paths': len(missing_paths),
        'unique_linked_image_paths': len(linked_paths),
        'annotation_task_split_counts': stats,
        'unified_group_analysis': {
            'identity_connection_policy': 'Union of exact tweet_id, image_id, and dataset-relative image_path across all tasks/splits',
            'number_of_connected_groups': len(groups),
            'groups_spanning_multiple_publisher_splits': split_conflicts,
            'groups_spanning_multiple_tasks': cross_task_groups,
            'groups_containing_linked_local_images': linked_groups,
            'split_conflict_groups_with_local_images': conflicts_with_linked,
            'groups_spanning_multiple_reported_events': cross_event_groups,
            'limits': 'Exact IDs/paths only; not visual perceptual duplicates, semantic text duplicates, or event-independence proof.'
        },
        'events': event_summary,
        'publisher_split_overlap': {'event_disjoint': False, 'unified_cross_task_split_consistency': split_conflicts == 0},
        'readiness': {'full_multimodal_ready': False, 'event_disjoint_split_locked': False},
        'warnings': [
            'The three task tables reuse observations: DO NOT sum task rows as distinct samples.',
            'Only verified local file paths count as paired availability; a path match does not certify image semantics.',
            'No event held out and no new split generated. Event-wise label sparsity requires reviewing candidate designs before lock.',
            'Image-file availability is currently incomplete and can change after explicit recovery.',
            'Publisher test records are already accessible; a new event assignment is prospective rather than an untouched blind dataset.',
            'No training, baseline selection, threshold tuning or Germany access occurred.'
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'step72_event_feasibility.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['event', 'task', 'records', 'observed_classes', 'class_counts_json'])
        for e in event_summary:
            for task in TASKS:
                writer.writerow([e['event'], task, e[f'{task}_total'], e[f'{task}_observed_classes'], json.dumps(e[f'{task}_label_counts'], sort_keys=True)])
    with (out / 'step72_task_coverage.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['task', 'split', 'annotations', 'exact_image_links', 'filename_fallback_links', 'missing_local_images', 'other_unresolved'])
        for k, c in sorted(stats.items()):
            task, split = k.split('/')
            writer.writerow([task, split, c['rows'], c.get('image_exact', 0), c.get('image_unique_filename_elsewhere', 0), c.get('image_absent', 0), sum(v for x, v in c.items() if x.startswith('image_') and x not in ('image_exact','image_unique_filename_elsewhere','image_absent'))])
    # Sensitive dataset text and raw record identifiers not exported.
    lines = [
        '# Step 72 — CrisisMMD recovery and unified split feasibility', '',
        'Local audit produced from the nine QCRI annotation JSON files; no training or split allocation.', '',
        f'- Local images indexed: **{len(images):,}**',
        f'- Distinct unresolved image references: **{len(missing_paths):,}**',
        f'- Unified exact-ID connected groups: **{len(groups):,}**',
        f'- Groups conflicting across publisher split labels: **{split_conflicts:,}**',
        f'- Conflicted groups containing a locally available image: **{conflicts_with_linked:,}**',
        '', '## Annotation coverage', '',
        '| Task/split | Rows | Exact linked | Missing |', '|---|---:|---:|---:|',
    ]
    for key, c in sorted(stats.items()):
        lines.append(f'| {key} | {c["rows"]:,} | {c.get("image_exact",0):,} | {c.get("image_absent",0):,} |')
    lines.extend(['', '## Interpretation', '',
                  'Publisher splits mix all disaster events, so they do not measure unseen-event generalization.',
                  'Do not combine publisher split names from different tasks in a multitask model.',
                  'To recover images, use --remote-check followed by explicit --recover-images.',
                  'Do not claim all samples recovered until the complete local audit shows expected matches.',
                  'Selection of a new test event remains deferred; no event has been held out.', ''])
    (out / 'STEP72_REVIEW.md').write_text('\n'.join(lines), encoding='utf-8')
    put_json(out / 'step72_report.json', report)
    put_json(out / 'step72_integrity.json', {
        'created_utc': utc(), 'input_sha256': source_hashes,
        'generated_sha256': {name: digest(out / name) for name in ('step72_report.json','step72_event_feasibility.csv','step72_task_coverage.csv','STEP72_REVIEW.md')}
    })
    print('AUDIT COMPLETE:', out / 'step72_report.json')
    print('Images:', len(images), 'Missing unique refs:', len(missing_paths), 'Publisher split conflict groups:', split_conflicts)
    return report, missing_paths


def remote_file_inventory(root, persist=True):
    try:
        from huggingface_hub import HfApi
        import huggingface_hub
    except ImportError:
        raise SystemExit('Install compatible dependency: python -m pip install "huggingface_hub==0.36.2"')
    if int(huggingface_hub.__version__.split('.')[0]) >= 1:
        raise SystemExit('For Transformers 4.42.3 restore huggingface_hub==0.36.2 (not 1.x/2.x).')
    print('Retrieving official repository inventory:', REPO)
    api = HfApi()
    files = api.list_repo_files(repo_id=REPO, repo_type='dataset')
    available_files = set()
    for filename in files:
        ref = reference(filename)
        if ref is not None: available_files.add(ref)
    if persist:
        out = root / 'results' / 'step72_crisismmd_recovery_feasibility'
        put_json(out / 'step72_remote_inventory.json', {
            'created_utc': utc(), 'repo': REPO, 'image_path_count': len(available_files),
            'listing_note': 'Server-side file listing; does not prove local download or image content validity.',
            'remote_image_paths': sorted(available_files),
        })
    print('Official server lists image paths:', len(available_files))
    return available_files


def recover(root, max_downloads, retries):
    from huggingface_hub import hf_hub_download
    report, missing = audit(root)
    base = root / 'datasets' / 'CrisisMMD_v2' / 'hf_snapshot'
    out = root / 'results' / 'step72_crisismmd_recovery_feasibility'
    remote = remote_file_inventory(root)
    targets = sorted(missing & remote)
    unavailable = sorted(missing - remote)
    if max_downloads > 0: targets = targets[:max_downloads]
    successes, failures = [], []
    print('Missing paths present remotely:', len(missing & remote), 'not listed remotely:', len(unavailable))
    print('This invocation will attempt:', len(targets), 'downloads. Existing images will not be overwritten deliberately.')
    for i, ref in enumerate(targets, 1):
        dest = base / ref
        if dest.is_file(): continue
        failure = None
        for attempt in range(retries + 1):
            try:
                # local_dir keeps the same dataset-relative paths and HF Hub resumes downloads.
                hf_hub_download(repo_id=REPO, repo_type='dataset', filename=ref,
                                local_dir=str(base), local_dir_use_symlinks=False)
                if not dest.is_file() or dest.stat().st_size == 0:
                    raise IOError('Download reported success without nonempty local file')
                successes.append(ref)
                failure = None
                break
            except Exception as exc:
                failure = f'{type(exc).__name__}: {exc}'
                if attempt < retries: time.sleep(min(2 ** attempt, 8))
        if failure:
            failures.append({'path': ref, 'error': failure[:600]})
        if i % 100 == 0 or i == len(targets): print(f'{i}/{len(targets)} checked, {len(successes)} downloaded, {len(failures)} failed', flush=True)
    put_json(out / 'step72_recovery_report.json', {
        'created_utc': utc(), 'official_repo': REPO, 'network_recovery_attempted': True,
        'requested_missing_unique_paths': len(missing),
        'available_on_official_repository': len(missing & remote),
        'not_listed_in_official_repository_count': len(unavailable),
        'attempted': len(targets), 'download_success_count': len(successes),
        'download_failure_count': len(failures),
        'sample_remote_unavailable': unavailable[:20], 'sample_failures': failures[:30],
        'complete_recovery_not_assumed': True,
        'notes': 'The audit that follows refreshes locally observed links. Image content and labeling still require validation.'
    })
    print('Recovery summary:', out / 'step72_recovery_report.json')
    audit(root)
    if failures: print('Some downloads failed. Run the SAME command again to resume.')


def verify(root):
    out = root / 'results' / 'step72_crisismmd_recovery_feasibility'
    p = out / 'step72_integrity.json'
    if not p.is_file(): raise SystemExit('No audit integrity file; run --audit.')
    rec = json.loads(p.read_text(encoding='utf-8'))
    errors = []
    for key, d in rec['input_sha256'].items():
        f = Path(d['path'])
        if not f.is_file() or digest(f) != d['sha256']: errors.append('Changed input: '+key)
    for name, checksum in rec['generated_sha256'].items():
        f = out / name
        if not f.is_file() or digest(f) != checksum: errors.append('Changed output: '+name)
    if errors: raise SystemExit('FAILED:\n' + '\n'.join(errors))
    print('PASS — annotation hashes and generated audit artifact hashes match.')
    print('This check does NOT establish image completeness, semantic correctness, or event independence.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--root', type=Path, default=ROOT)
    mode = ap.add_mutually_exclusive_group(required=True)
    for flag in ('preflight', 'audit', 'remote-check', 'recover-images', 'verify'):
        mode.add_argument('--' + flag, action='store_true')
    ap.add_argument('--max-downloads', type=int, default=0, help='0 = all missing files listed in official repository; >0 = maximum images for this call')
    ap.add_argument('--retries', type=int, default=2, help='Retries per failed download, default 2')
    args = ap.parse_args()
    if args.max_downloads < 0 or args.retries < 0 or args.retries > 10: ap.error('Invalid download limits')
    base = args.root / 'datasets' / 'CrisisMMD_v2' / 'hf_snapshot'
    if args.preflight:
        print('Dataset:', base, 'exists:', base.is_dir())
        print('9 expected annotation files, local images, official repository', REPO)
        try:
            import huggingface_hub
            print('huggingface_hub:', huggingface_hub.__version__)
        except ImportError:
            print('Install huggingface_hub==0.36.2 only if downloads are required')
        print('No training, no new split, no modifications in preflight.')
    elif args.audit: audit(args.root)
    elif args.remote_check: remote_file_inventory(args.root)
    elif args.recover_images: recover(args.root, args.max_downloads, args.retries)
    elif args.verify: verify(args.root)


if __name__ == '__main__': main()
