#!/usr/bin/env python3
"""Step 58: read-only reproducibility, label and provenance audit.

Usage (Windows, Anaconda Prompt):
  python step58_independent_audit.py --preflight
  python step58_independent_audit.py --sample-tiles 8
  python step58_independent_audit.py --sample-tiles 0   # static/provenance only

STRICT: This script reads ONLY Step57-declared locked training/validation
manifests and selected Step38 tiles, selected source code, Step46 metadata
report, and the pinned Step51 checkpoint for hashing (never torch.load).
No external-test manifest is opened. No Germany files are opened. Does not
change the Step57 candidate lock or authorize external evaluation.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import os
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

CLASSES = ('benchmark_nonflood_building','benchmark_flood_building',
           'benchmark_nonflood_road','benchmark_flood_road')


def read_json(p):
    with open(p, encoding='utf-8-sig') as f: return json.load(f)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def read_csv(p):
    with open(p, newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def source_syntax(path):
    raw = path.read_text(encoding='utf-8-sig')
    tree = ast.parse(raw, filename=str(path))
    funcs = sorted({n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))})
    classes = sorted({n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)})
    return raw, funcs, classes


def belongs(path, root):
    try: return path.resolve().is_relative_to(root.resolve())
    except AttributeError:
        try: path.resolve().relative_to(root.resolve()); return True
        except ValueError: return False


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    os.replace(tmp, path)


def evaluate(root, candidate_path, sample_tiles, preflight):
    candidate = read_json(candidate_path)
    findings=[]
    def add(check, status, evidence, severity='info'):
        findings.append(dict(check=check,status=status,severity=severity,evidence=evidence))
    report=dict(stage=58, utc=datetime.now(timezone.utc).isoformat(),
                status='AUDIT_IN_PROGRESS', mode='READ_ONLY_LOUISIANA_AND_PINNED_CODE',
                germany_test_accessed=False, training_performed=False,
                external_test_authorized=False, scientific_publication_split_approved=False,
                candidate_lock_sha256=sha256(candidate_path), findings=findings,
                source_review={}, provenance={}, annotation_sample={}, manifest_review={},
                warnings=[], errors=[], human_review_required=True)

    auth=candidate.get('authorization',{})
    if (candidate.get('stage') != 57 or
        candidate.get('status')!='CANDIDATE_CONFIG_LOCKED_NOT_APPROVED_FOR_EXTERNAL_TEST' or
        auth.get('external_test_authorized') is not False):
        report['errors'].append('Candidate lock not in safe Step57 blocked state')
        report['status']='BLOCKED_UNSAFE_CANDIDATE_LOCK'
        return report
    add('candidate_lock_status','PASS','Step57 lock remains candidate-only; external testing disallowed')

    paths=candidate.get('provenance',{}).get('file_paths',{})
    pinned=candidate.get('provenance',{}).get('sha256',{})
    required=('architecture_code','training_code','policy_code','checkpoint','protocol_report',
              'step51_report','step53_report','step54_report','step55_report','step56_report',
              'train_manifest','validation_manifest')
    resolved={}
    for key in required:
        if key not in paths or key not in pinned:
            report['errors'].append('Step57 missing pinned path or digest for '+key); continue
        raw=paths[key]
        # Step57 was produced on E:\Flood_AI; remap ONLY its known rooted files.
        prefix='E:\\Flood_AI\\'
        if not raw.lower().startswith(prefix.lower()):
            report['errors'].append('Refusing unexpected absolute path for '+key);continue
        relative=raw[len(prefix):].replace('\\','/')
        p=root / relative
        if not belongs(p,root):
            report['errors'].append('Path escapes project root: '+key);continue
        if not p.is_file():
            report['errors'].append('Missing pinned artifact: '+str(p));continue
        actual=sha256(p)
        if actual!=pinned[key]:
            report['errors'].append('SHA-256 MISMATCH: '+key)
        resolved[key]=p
        add('sha256_'+key, 'PASS' if actual==pinned[key] else 'FAIL',
            {'actual':actual,'expected':pinned[key],'file':str(p)},
            severity='critical' if actual!=pinned[key] else 'info')
    if report['errors']:
        report['status']='BLOCKED_ARTIFACT_OR_DATA_INTEGRITY'
        return report

    # Read and parse ONLY the three hash-pinned implementation scripts.
    for name in ('architecture_code','training_code','policy_code'):
        try:
            raw, funcs, classes=source_syntax(resolved[name])
            report['source_review'][name]={'syntax':'PASS','functions':funcs,'classes':classes,
                                          'verified_sha256':pinned[name]}
        except Exception as exc:
            report['errors'].append('Cannot parse pinned '+name+': '+str(exc))
    if report['errors']:
        report['status']='BLOCKED_SOURCE_PARSE'
        return report

    a=resolved['architecture_code'].read_text(encoding='utf-8-sig')
    t=resolved['training_code'].read_text(encoding='utf-8-sig')
    p=resolved['policy_code'].read_text(encoding='utf-8-sig')
    arch_checks={
      'dataset_class_SpaceNetTiles':'class SpaceNetTiles(' in a,
      'prepost_uint_normalization':bool(re.search(r'pre\.astype\(np\.float32\).*np\.iinfo\(pre\.dtype\)\.max',a,re.S)),
      'post_uint_normalization':bool(re.search(r'post\.astype\(np\.float32\).*np\.iinfo\(post\.dtype\)\.max',a,re.S)),
      'input_keys_pre_post_baseline_ambiguous_valid':all(q in a for q in
                        ('image_pre','image_post','baseline_4ch','ambiguous','valid')),
      'mask_valid_excludes_ambiguous':'(ambiguous == 0)' in a and '(valid > 0)' in a,
      'four_output_logits':'nn.Conv2d(96, 4' in a,
      'siamese_shared_encoder':'self.encoder(pre)' in a and 'self.encoder(post)' in a,
    }
    report['source_review']['architecture_static_checks']=arch_checks
    for key,passed in arch_checks.items():
        add('architecture_'+key,'PASS' if passed else 'REVIEW_REQUIRED',
            'Pinned source pattern '+('found' if passed else 'not matched; manual inspection needed'),
            'warning' if not passed else 'info')
    report['source_review']['training_static_evidence']={
      'uses_step42_loader':'SpaceNetTiles' in t,
      'explicit_validity_mask_in_loss':'mask=valid.float()' in t or 'mask = valid.float()' in t,
      'uses_masked_weighted_bce':'weighted_map*mask' in t or 'weighted_map * mask' in t,
      'uses_soft_dice':'dice_weight*dice' in t or 'dice_weight * dice' in t,
    }
    report['source_review']['policy_static_evidence']={
      'predict_policy_present':'def predict_policy(' in p,
      'flood_priority_case_present':'flood_priority' in p,
    }
    add('code_review_scope','PARTIAL',
        'AST syntax and inspected static patterns only; not proof of pixel-level functional equivalence across environments',
        'warning')

    train=read_csv(resolved['train_manifest'])
    val=read_csv(resolved['validation_manifest'])
    def summarize(rows,expected,role):
        if len(rows)!=expected: report['errors'].append(role+' tile count changed')
        if any(r.get('region')!='Louisiana_East' or r.get('protocol_role')!=role for r in rows):
            report['errors'].append(role+' manifest contains invalid region or role')
        keys={r.get('tile_path') for r in rows}
        if len(keys)!=len(rows):report['errors'].append(role+' repeated tile paths')
        return dict(tiles=len(rows),sources=len({r.get('source_label') for r in rows}),
                    groups=len({r.get('source_group_id') for r in rows}),
                    source_prefixes=sorted({r.get('source_prefix') for r in rows if r.get('source_prefix')}))
    report['manifest_review']['train']=summarize(train,2676,'train')
    report['manifest_review']['validation']=summarize(val,1005,'validation')
    overlap_src={r['source_label'] for r in train}&{r['source_label'] for r in val}
    overlap_groups={r.get('source_group_id') for r in train}&{r.get('source_group_id') for r in val}
    overlap_tiles={r['tile_path'] for r in train}&{r['tile_path'] for r in val}
    report['manifest_review'].update(source_name_overlap_count=len(overlap_src),
        geographic_group_id_overlap_count=len(overlap_groups),
        tile_path_overlap_count=len(overlap_tiles))
    if overlap_src or overlap_groups or overlap_tiles:
        report['errors'].append('Train/validation source, group or tile overlap')
    if report['manifest_review']['train']['sources']!=482 or report['manifest_review']['validation']['sources']!=113:
        report['errors'].append('Unexpected source counts')
    add('geographic_partition_disjoint','PASS' if not (overlap_src or overlap_groups or overlap_tiles) else 'FAIL',
        report['manifest_review'],'critical' if (overlap_src or overlap_groups or overlap_tiles) else 'info')

    step46_path=root/'results'/'spacenet8_step46_provenance'/'step46_provenance_report.json'
    if not step46_path.is_file():
        report['warnings'].append('Step46 provenance report not available at expected project path')
        add('acquisition_independence','UNVERIFIED','Step46 evidence missing','warning')
    else:
        pv=read_json(step46_path)
        decision=pv.get('scientific_decision',{})
        report['provenance']={
          'step46_sha256':sha256(step46_path),
          'tiff_metadata_stats':pv.get('tiff_metadata_stats',{}),
          'prefixes_crossing_roles':pv.get('prefixes_crossing_roles',[]),
          'train_validation_bounds_overlap_count':pv.get('train_validation_bounding_rectangle_overlap_count'),
          'scientific_decision':decision,
        }
        add('acquisition_independence','UNVERIFIED',
            'No verified acquisition identities; shared acquisition-like prefixes must not be interpreted as independent',
            'warning')
        if decision.get('acquisition_independent_train_validation_verified') is True:
            report['errors'].append('Unexpected Step46 approval; manual reconcile required')

    # Source-grounded meaning of masks, as evidenced by audited Step38 script.
    tile_builder=root/'step38_prepare_tiles.py'
    if tile_builder.is_file():
        b=tile_builder.read_text(encoding='utf-8-sig')
        report['source_review']['tile_builder_unpinned_sha256']=sha256(tile_builder)
        report['source_review']['tile_builder_inspection']={
           'baseline_unknown_to_nonflood': 'b_n | b_u' in b and 'r_n | r_u' in b,
           'strict_unknown_is_255': 'np.full((h, w), 255' in b,
           'overlap_ambiguous_mask':'ambiguous = conflict_b | conflict_r' in b,
           'raster_on_post_event_grid': 'reference_grid' in b and 'POST event' in b,
        }
        add('label_semantics','LIMITATION','Baseline maps unknown to nonflood; strict 255 means unknown. Step38 script is not pinned in Step57.', 'warning')
    else:
        add('label_semantics','UNVERIFIED','Step38 tile builder not available for review','warning')

    if not preflight and sample_tiles>0 and not report['errors']:
        try:
            import numpy as np
            audit=[]
            for role,rows in (('train',train),('validation',val)):
                # Deterministic coverage across ordered manifest, no external tiles.
                ix=sorted(set(np.linspace(0,len(rows)-1,min(sample_tiles,len(rows)),dtype=int).tolist()))
                for i in ix:
                    raw_path=rows[i]['tile_path']
                    prefix='E:\\Flood_AI\\'
                    if not raw_path.lower().startswith(prefix.lower()):
                        raise ValueError('Unexpected tile path outside project: '+raw_path)
                    tile=root/raw_path[len(prefix):].replace('\\','/')
                    allowed=root/'results'/'spacenet8_step38_tiles'/'tiles'/'Louisiana_East'
                    if not belongs(tile,allowed):
                        raise ValueError('Refusing tile outside Louisiana tile directory: '+str(tile))
                    with np.load(tile,allow_pickle=False) as z:
                        req=('image_pre','image_post','baseline_4ch','strict_2ch','ambiguous','valid')
                        if not all(k in z for k in req):raise ValueError('Tile missing required keys: '+str(tile))
                        pre,post,mask,strict,ambig,valid=(z[k] for k in req)
                        if pre.shape!=(3,512,512) or post.shape!=pre.shape or mask.shape!=(4,512,512) or strict.shape!=(2,512,512):
                            raise ValueError('Unexpected tile dimensions: '+str(tile))
                        if ambig.shape!=(512,512) or valid.shape!=(512,512):
                            raise ValueError('Invalid validity mask dimensions: '+str(tile))
                        if pre.dtype.kind!='u' or post.dtype.kind!='u':raise ValueError('Non-unsigned image dtype')
                        if not np.isin(mask,[0,1]).all():raise ValueError('Nonbinary benchmark mask')
                        if not np.isin(strict,[0,1,255]).all():raise ValueError('Strict mask outside 0,1,255')
                        effective=(valid>0)&(ambig==0)
                        overlaps=[int((mask[j]&mask[j+1]&effective).sum()) for j in (0,2)]
                        audit.append(dict(role=role,source=rows[i]['source_label'],tile=str(tile),
                            image_dtype=str(pre.dtype),valid_pixels=int(effective.sum()),
                            ignore_pixels=int((~effective).sum()),
                            strict_verified_negative=[int(((strict[k]==0)&effective).sum()) for k in (0,1)],
                            strict_verified_positive=[int(((strict[k]==1)&effective).sum()) for k in (0,1)],
                            benchmark_within_pair_overlap=overlaps))
            report['annotation_sample']={'selection':'deterministic evenly spaced within each locked manifest',
                                         'requested_tiles_per_role':sample_tiles,
                                         'tiles_inspected':len(audit),'tiles':audit,
                                         'verified_negative_counts_only_from_strict_0':True}
            add('sample_mask_integrity','PASS',f'Checked {len(audit)} Louisiana train/validation NPZ tiles (not external test)')
        except Exception as exc:
            report['errors'].append('Sample audit failed: '+str(exc))

    report['warnings'].extend([
        'Acquisition independence is NOT verified; Louisiana split is geographic only.',
        'Official-convention nonflood class includes unknown flood status, not field-confirmed negatives.',
        'Source-level bootstrap CIs are conditional on the selected same-acquisition-possible split.',
        'Static inspection and sampled tiles do not independently prove complete preprocessing equivalence.',
        'Building/road overlap is separate from within-category flooded/nonflooded status exclusivity.',
        'No manual scientific approval or Germany evaluation authorization is issued.',
    ])
    report['status']=('BLOCKED_ARTIFACT_OR_DATA_INTEGRITY' if report['errors'] else
                      'EVIDENCE_AUDIT_COMPLETE_HUMAN_REVIEW_REQUIRED')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root',type=Path,default=Path(r'E:\Flood_AI'))
    ap.add_argument('--candidate-lock',type=Path,default=None)
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--sample-tiles',type=int,default=8,help='Sample per train and validation; 0 for no image reads')
    ap.add_argument('--preflight',action='store_true',help='Hashes, code and manifests only; no NPZ pixels')
    a=ap.parse_args()
    if a.sample_tiles<0:ap.error('--sample-tiles must be nonnegative')
    candidate=a.candidate_lock or (a.root/'results'/'spacenet8_step57_candidate_lock'/'step57_candidate_lock.json')
    if not candidate.is_file():ap.error('Missing candidate lock: '+str(candidate))
    report=evaluate(a.root,candidate,a.sample_tiles,a.preflight)
    out=a.out or a.root/'results'/'spacenet8_step58_independent_audit'
    atomic(out/'step58_report.json',report)
    lines=['# Step 58 — Independent evidence audit','',f"**Status:** {report['status']}",
           '**Germany:** Not accessed; external evaluation NOT authorized.','',
           '## Findings','']
    for f in report['findings']:
        lines.append(f"- **{f['check']}** — {f['status']}: {f['evidence']}")
    lines+=['','## Unresolved scientific concerns','']
    lines.extend('- '+w for w in report['warnings'])
    if report['errors']:
        lines+=['','## Errors','']+['- '+e for e in report['errors']]
    (out/'STEP58_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('STEP 58:',report['status'])
    print('Germany accessed: NO | External test authorized: NO')
    print('Sampled tiles:',report.get('annotation_sample',{}).get('tiles_inspected',0))
    print('Report:',out/'step58_report.json')
    for e in report['errors']:print('ERROR:',e,file=sys.stderr)
    return 2 if report['errors'] else 0

if __name__=='__main__':sys.exit(main())
