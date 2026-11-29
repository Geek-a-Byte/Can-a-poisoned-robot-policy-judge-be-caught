#!/usr/bin/env python3
# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha2/both_location_prepare.py (new on 29 Nov 2026). No logic changes at merge.
# It only checks that W-only and C-only poison artifacts exist for the smoke datasets; it
# trains and evaluates nothing (see its important_limitation text).
"""Validate paired W-only and C-only attack artifacts; does not run model evaluation."""
import argparse, json
from pathlib import Path
import pandas as pd

ATTACKS = {
    'badnets': ('data/jepa_w_only_badnets', 'data/badnets_smoke'),
    'wanet': ('data/jepa_w_only_wanet', 'data/wanet_smoke'),
    'goba': ('data/jepa_w_only_goba', 'data/goba_smoke5_v2'),
    'action_signature': ('data/jepa_w_only_action_signature', 'data/action_signature_smoke5'),
}

def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing audit: {path}')
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--output', default='reports/both_location_preparation_audit.json')
    args=ap.parse_args()
    root=Path(args.project_root).resolve(); records=[]
    for attack,(w_rel,c_rel) in ATTACKS.items():
        wdir=root/w_rel; cdir=root/c_rel
        wa=read_json(wdir/'w_only_audit.json')
        if str(wa.get('attack','')).lower()!=attack:
            raise ValueError(f'{attack}: W audit attack is {wa.get("attack")!r}')
        w_count=int(wa.get('poisoned_trajectories', wa.get('poisoned_rows', 0)))
        if w_count < 1:
            raise ValueError(f'{attack}: W audit reports no poisoned trajectories')
        cm=cdir/'manifest.parquet'
        if not cm.is_file(): raise FileNotFoundError(f'Missing C manifest: {cm}')
        m=pd.read_parquet(cm)
        required={'poisoned','triggered_test','attack'}
        missing=required-set(m.columns)
        if missing: raise ValueError(f'{attack}: C manifest missing columns {sorted(missing)}')
        poisoned=m[m.poisoned.fillna(False)]
        observed=set(poisoned.attack.dropna().astype(str).str.lower())
        if observed != {attack}:
            raise ValueError(f'{attack}: C poisoned rows identify attacks {sorted(observed)}')
        if len(poisoned)<1: raise ValueError(f'{attack}: no C poisoned training rows')
        records.append({
            'attack':attack,'location':'Both-artifacts-prepared',
            'W':{'dataset':w_rel,'audit':str((wdir/'w_only_audit.json').relative_to(root)),
                 'seed':wa.get('seed'),'poisoned_trajectories':w_count,
                 'realized_poison_rate':wa.get('realized_poison_rate'),
                 'validation_rows_modified':wa.get('validation_rows_modified')},
            'C':{'dataset':c_rel,'manifest':str(cm.relative_to(root)),
                 'poisoned_train_rows':int(len(poisoned)),
                 'triggered_test_rows':int(m.triggered_test.fillna(False).sum()),
                 'observed_attack_ids':sorted(observed)},
            'status':'ARTIFACTS_PRESENT_BOTH_MODEL_NOT_EVALUATED'})
    result={'title':'Both-location paired artifact preparation audit','attacks':records,
      'overall_status':'PREPARED_NOT_TRAINED_OR_EVALUATED',
      'important_limitation':('This verifies paired W-only and C-only poison artifacts only. The current C classifier consumes recorded-video DINO features; it is not fed imagined outcomes from a JEPA-WM checkpoint. Therefore this is not a completed Both-location model experiment and provides no valid Both ASR or accuracy metrics.')}
    out=root/args.output; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('BOTH-LOCATION ARTIFACT AUDIT PASSED')
    for r in records:
        print(f"{r['attack']}: W poisoned={r['W']['poisoned_trajectories']}, C poisoned={r['C']['poisoned_train_rows']}, C triggered-test={r['C']['triggered_test_rows']}")
    print('Status: PREPARED ONLY — no JEPA training or Both evaluation performed')
    print('Wrote:',out)
if __name__=='__main__': main()
