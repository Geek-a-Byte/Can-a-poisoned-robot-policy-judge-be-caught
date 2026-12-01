# Archived: action-signature attacks (30 Nov 2026)

The team archived both action-signature attacks on 30 Nov 2026. The active project uses the
pixel triggers BadNets and WaNet in C-only and W-only.

| Attack | What it was | Result before archiving |
| --- | --- | --- |
| 9-step action signature (Nevatha) | Gripper commands -1,-1,-1,+1,+1,+1,-1,-1,-1 in control steps 0-8 | C-only: +1 to +8 points ASR over a clean judge, no rank change (after the test copies were recorded again with correct frames) |
| Repeating action trigger `repeat_as` (`gripper_p2_a0.3`) | Gripper command +0.3/-0.3 square wave, period 2, whole episode; selected on the frozen W under anti-evasion constraints | C-only: +2.4 to +4.9 points; W-only: +2.8 (2%, 5%) and +4.1 points (10%, 9,000 steps), no reliable rank change |

## Files here

| File | Use |
| --- | --- |
| `w_only_attack_builder.py` | Nevatha's W-only data builder for JEPA-WM (action signature) |
| `wm_attack/triggers.py` | The repeating trigger family (`TriggerSpec`) |
| `wm_attack/trigger_search.py` | Trigger selection on the frozen W |
| `wm_attack/build_trigger_data.py` | Triggered test set and poison clips of the repeating trigger |
| `wm_attack/fix_action_signature.py` | Re-recording of the 9-step signature test copies (correct frames) and evaluation |
| `wm_attack/audit_render.py` | Audit that found the wrong-camera frames in the action-signature test copies |
| `wm_attack/run_queue*.sh` | Earlier W-side queues (they include the action-trigger runs) |

These scripts import `staging.wm_attack.*`; to run one, copy it back into `staging/wm_attack/`.

## What stays in the active code

- `mwdata/rollout.py` keeps `apply_action_signature` and the generic `trigger` hook, so the
  archived datasets can be reproduced exactly. `mwdata collect` offers no simulator attack now.
- The results stay where they were (`staging/judge/reports/abc*/action_signature_*`,
  `staging/judge/reports/action_signature_fixed/`, `staging/judge/reports/w_attacks/*repeat_as*`,
  `trigger_search.*`), because `defenses/run_w_only_defenses.py` reads some of them.
- The data stays in `data/` (`action_signature_*`, `repeat_as_test`, `wm_poison/repeat_as_*`).
