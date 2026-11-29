#!/usr/bin/env python3
# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha2/w_only_attack_builder.py (new on 29 Nov 2026). No logic changes at merge.
# Limit: it makes W-only training data for JEPA-WM (third_party/jepa-wms, input from
# convert_metaworld_to_jepa.py). The judge's W is DINO-WM (staging/judge/dino_wm.py), so a W
# trained on this data does not feed C yet. Data preparation only; no training is started.
"""Build W-only JEPA training datasets from verified attack rollouts.

GoBA: substitutes the already-recorded GoBA video for matched clean training rows.
Action Signature: substitutes the recorded triggered video AND action sequence.
All clean metadata/labels, state/proprio/reward fields, and validation rows stay intact.

This is a data-preparation step only; it does NOT launch JEPA training.
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KEYS = ["task", "policy_id", "start_index"]
SPLIT_SEED = 1
TRAIN_FRACTION = 0.90


def get_col(df, *names):
    for n in names:
        if n in df.columns:
            return n
    raise ValueError(f"None of the expected columns exist: {names}; found {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-jepa", required=True, help="data/jepa_clean_train")
    ap.add_argument("--clean-manifest", required=True, help="data/smoke5/manifest.parquet")
    ap.add_argument("--attack-root", required=True, help="data/goba_smoke5_v2 or data/action_signature_smoke5")
    ap.add_argument("--output", required=True, help="new output directory; must not exist")
    ap.add_argument("--attack", choices=["goba", "action_signature"], required=True)
    ap.add_argument("--seed", type=int, default=6375)
    args = ap.parse_args()

    clean_dir, clean_manifest_path, attack_root, out = map(Path, [args.clean_jepa, args.clean_manifest, args.attack_root, args.output])
    parquet_path = clean_dir / "train-00000-of-00001.parquet"
    meta_path = clean_dir / "episode_metadata.parquet"
    attack_manifest_path = attack_root / "manifest.parquet"
    for p in [parquet_path, meta_path, clean_manifest_path, attack_manifest_path]:
        if not p.exists():
            raise FileNotFoundError(p)
    if out.exists():
        raise FileExistsError(f"Output already exists; choose a new folder: {out}")

    meta = pd.read_parquet(meta_path).sort_values("jepa_row_index").reset_index(drop=True)
    clean_manifest = pd.read_parquet(clean_manifest_path)
    attack_manifest = pd.read_parquet(attack_manifest_path)
    for k in KEYS:
        if k not in meta.columns or k not in attack_manifest.columns:
            raise ValueError(f"Missing join key {k!r}; metadata={list(meta.columns)} attack={list(attack_manifest.columns)}")

    # Confirm the JEPA sidecar rows are genuine rows from the clean source manifest.
    clean_keys = clean_manifest[KEYS].drop_duplicates()
    if len(clean_keys) != len(clean_manifest):
        raise ValueError("Clean manifest has duplicate task/policy/start keys.")
    meta_check = meta[KEYS].merge(clean_keys, on=KEYS, how="left", indicator=True)
    if (meta_check["_merge"] != "both").any():
        raise ValueError("JEPA metadata contains rows absent from the clean source manifest.")

    # Reproduce the exact JEPA 90/10 trajectory split (torch randperm, seed 1).
    import torch
    perm = torch.randperm(len(meta), generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    n_train = int(TRAIN_FRACTION * len(meta))
    train_idx = set(perm[:n_train])
    meta["_row"] = np.arange(len(meta))
    eligible_col = get_col(meta, "judge_train")
    target_col = get_col(meta, "is_target")
    eligible = meta[(meta["_row"].isin(train_idx)) & meta[eligible_col].astype(bool) & (~meta[target_col].astype(bool))]

    # Only true poisoned TRAIN rows from the attack collection are candidates.
    candidates = attack_manifest[(attack_manifest["split"] == "train") & attack_manifest["poisoned"].astype(bool)].copy()
    if args.attack == "action_signature":
        candidates = candidates[candidates["action_signature"].astype(bool)]
    if candidates.empty:
        raise ValueError(f"No poisoned training candidates found for {args.attack}.")

    eligible_keys = eligible[KEYS + ["_row"]]
    matched = candidates.merge(eligible_keys, on=KEYS, how="inner", validate="many_to_one")
    if matched.empty:
        raise ValueError("No poisoned attack trajectories overlap eligible JEPA training rows. No output written.")

    # Keep every selected candidate unique and report actual achieved rate.
    matched = matched.drop_duplicates("_row").sort_values("_row")
    table = pq.read_table(parquet_path)
    if table.num_rows != len(meta):
        raise ValueError(f"Parquet rows ({table.num_rows}) != metadata rows ({len(meta)}).")
    video_col = get_col(pd.DataFrame(columns=table.column_names), "video")
    action_col = "action" if "action" in table.column_names else ("actions" if "actions" in table.column_names else None)
    video_type = table.schema.field(video_col).type
    video_values = table[video_col].to_pylist()
    action_values = table[action_col].to_pylist() if action_col else None
    changed = []

    for _, row in matched.iterrows():
        row_idx = int(row["_row"])
        rel_video = Path(str(row["video"]))
        src_video = attack_root / rel_video
        if not src_video.exists():
            raise FileNotFoundError(src_video)
        blob = src_video.read_bytes()
        # HF Video columns are structs {bytes, path}; support either struct or binary.
        current = video_values[row_idx]
        if isinstance(current, dict):
            replacement = dict(current)
            replacement["bytes"] = blob
            replacement["path"] = str(rel_video)
            video_values[row_idx] = replacement
        elif isinstance(current, (bytes, bytearray)) or current is None:
            video_values[row_idx] = blob
        else:
            raise TypeError(f"Unsupported video cell at row {row_idx}: {type(current)} / {current!r}")

        if args.attack == "action_signature":
            if action_col is None:
                raise ValueError("JEPA Parquet has no action/actions column; refusing to create video-only Action Signature data.")
            npz_path = attack_root / Path(str(row["arrays"]))
            with np.load(npz_path) as z:
                src_actions = z["action"].astype(np.float32)
            # Preserve exact Arrow shape/type; action values are the trigger signal for W.
            action_values[row_idx] = src_actions.tolist()
        changed.append({"jepa_row_index": row_idx, "task": row["task"], "policy_id": row["policy_id"],
                        "start_index": int(row["start_index"]), "source_video": str(rel_video),
                        "source_success": bool(row["success"])})

    arrays = [pa.array(video_values, type=video_type)]
    names = [video_col]
    if args.attack == "action_signature":
        action_type = table.schema.field(action_col).type
        arrays.append(pa.array(action_values, type=action_type))
        names.append(action_col)
    updated = table
    for name, arr in zip(names, arrays):
        updated = updated.set_column(updated.schema.get_field_index(name), name, arr)

    out.mkdir(parents=True)
    pq.write_table(updated, out / parquet_path.name)
    # Preserve clean metadata byte-for-byte at the dataframe/value level.
    shutil.copy2(meta_path, out / meta_path.name)
    audit = {
        "attack": args.attack, "location": "W-only", "seed": args.seed,
        "source_attack_root": str(attack_root), "source_clean_jepa": str(clean_dir),
        "jepa_split_seed": SPLIT_SEED, "jepa_train_fraction": TRAIN_FRACTION,
        "eligible_jepa_train_rows": int(len(eligible)), "poisoned_rows": len(changed),
        "realized_poison_rate": len(changed) / max(1, len(eligible)),
        "changed_rows": changed, "modified_fields": names,
        "metadata_labels_preserved": True, "validation_rows_modified": 0,
        "state_proprio_reward_fields_preserved": True,
        "clean_source_modified": False,
        "note": "W-only smoke dataset built from recorded attack rollouts; no JEPA training was run."
    }
    (out / "w_only_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("W-ONLY DATASET CREATED")
    print("Attack:", args.attack)
    print("Eligible JEPA training rows:", len(eligible))
    print("Matched poisoned rows:", len(changed))
    print("Realized poison rate: {:.2%}".format(audit["realized_poison_rate"]))
    print("Modified fields:", ", ".join(names))
    print("Output:", out)
    print("Clean metadata/labels and validation rows preserved. No training launched.")

if __name__ == "__main__":
    main()
