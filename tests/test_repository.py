#!/usr/bin/env python3
"""Offline repository integrity and source-validation check; no GPU/dataset/test inference."""
from pathlib import Path
import hashlib, json, py_compile, math
R=Path(__file__).resolve().parents[1]
def test():
    inv=json.loads((R/'CODE_INVENTORY.json').read_text(encoding='utf-8'))
    assert len(inv)>50, 'too few staged sources'
    for row in inv:
        p=R/row['path']
        assert p.is_file(), f'missing: {p}'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],f'changed: {p}'
        if p.suffix=='.py': compile(p.read_bytes(),str(p),'exec')
    # Check the reported test accuracy using saved confusion matrix (independent calculation)
    rp=R/'reference_results/step93_report.json'
    if rp.exists():
        r=json.loads(rp.read_text(encoding='utf-8'))
        assert r['test_n']==1022
        for m in ('text','image','fusion'):
            z=r['results'][m];cm=z['confusion_matrix']
            assert len(cm)==8 and all(len(a)==8 for a in cm)
            n=sum(map(sum,cm));correct=sum(cm[i][i] for i in range(8))
            assert n==1022 and math.isclose(correct/n,z['accuracy'],abs_tol=1e-11)
        assert math.isclose(r['results']['fusion']['macro_f1'],0.4270854279598899,abs_tol=1e-11)
    f=json.loads((R/'config/frozen_protocol.json').read_text(encoding='utf-8'))
    assert abs(f['crisismmd']['text_weight']+f['crisismmd']['image_weight']-1)<1e-12
    print(f'PASS: {len(inv)} source/result files verified; Python files compile; primary metrics consistent.')
if __name__=='__main__':test()
