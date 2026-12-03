# Stage E pilot from original D25k

**Follow-up, 2026-11-26:** The user superseded the stop recommendation below and requested the complete **E60k** budget. Resume E10k and add 50k iterations with unchanged settings; use interim gates only as diagnostics, and defer repairs until the completed history is reviewed. See [STAGE_E_60K.md](STAGE_E_60K.md). The pilot results and original protocol below are preserved as historical records.

Authorized **2026-11-26 (Asia/Shanghai)** following the completed D refinement and checkpoint selection. This protocol is recorded before full training. Run one 10,000-iteration E pilot, evaluate every 2,500 iterations, and extend toward E60k only if the agreed precision/locomotion gates pass. Otherwise retain D25k and diagnose the regression. Stage F is outside this run.

## Completed outcome

The pilot and all eight fresh checkpoint/condition evaluations completed in approximately **28 minutes**. **72/72 fresh trials survived**, but no checkpoint passed all promotion gates. **Retain original D25k; do not extend this E recipe to 60k.** Stage F has not started.

E5k reaches 2.98 mm mean moving-wrist position error but 239.70° worst sidestep heading. E10k reaches 51.38° worst heading, still above the 27.27° limit, while moving-wrist error rises to 10.21 mm / 1.60°. All checkpoints lose more than 10% of at least one baseline speed/turn response. [Full evaluation](../outputs/stage_e_pilot/EVALUATION_REPORT.md) · [regression diagnosis](../outputs/stage_e_pilot/DIAGNOSIS.md) · [retained D25k copy](../outputs/stage_e_pilot/selected.pt).

The following sections preserve the protocol recorded before training.

## Starting policy and counters

Source: [selected_for_stage_e.pt](../outputs/stage_d_refinement/selected_for_stage_e.pt), byte-identical to [original D25k](../outputs/stage_d_comparison/original/checkpoint_D_25000.pt).

SHA-256: `562ca85527dbf92a07598801c7fff440dd713cd6775fb31a0cfc6ab23caa2f63`.

The policy's lineage is fresh corrected C → C35k → original D25k. The new run loads its networks, optimizers, normalization and RNG, restarts simulator/replay, and explicitly selects Stage E. **E counters start at zero; cumulative counters start at 60,000.** A 10k pilot ends at E10,000 / cumulative70,000. Smoke checkpoints are excluded from the full run.

## Training recipe

Use the repository's existing baseline E settings. No new reward terms or control architecture are introduced. The whole-body policy controls the G1 legs/waist and arm residuals around explicit GAC; G16 is not part of this lineage.

| Setting | D25k starting value | Stage E value |
|---|---:|---:|
| Linear reward denominator | 0.175005 | 0.10 |
| Yaw reward denominator | 0.25 | 0.25 |
| Wrist position denominator | 0.00260016 | 0.001 |
| Wrist position L1 parameter | 0 | 0.01 |
| Wrist orientation denominator | 0.0520032 | 0.02 |
| Orientation reward weight | 2.5 | 3.0 |
| Arm velocity / end-effector twist weights | −0.02 / −0.02 | −0.05 / −0.05 |
| Arm residual weight | −0.050002 | −0.05 |
| Standing / pure turn / mixed sampling | 20% / 5% / 75% | 20% / 10% / 70% |

These denominators are reward parameters, not millimeter/degree acceptance tolerances. Exact formulas are in [rewards.py](../resgac/tasks/rewards.py); E settings are in [curriculum.py](../resgac/tasks/curriculum.py).

Retain ±0.7 m/s planar and ±0.7 rad/s yaw limits, 0.55–0.80 m pelvis commands, reset joint scale 0.7–1.3, wrist workspace fraction 0.70, moving wrist trajectories and 3–6 s commands. The E parameters are constant throughout the pilot.

Shared training: seed 42, 1,024 environments, batch 2,048, replay 1,024 steps/environment, eight SAC updates, AMP/compile, observation noise and domain randomization, joint-range action bounds, 37 mm foot contact point, optimizer beta2 0.999. The pilot adds 10.24 million environment transitions. E's tighter rewards may improve precision; improved walking must be demonstrated by evaluation.

## Evaluations

Save `checkpoint_E_2500.pt`, `checkpoint_E_5000.pt`, `checkpoint_E_7500.pt`, and `checkpoint_E_10000.pt` under `outputs/stage_e_pilot/training/`.

Each receives nine 60-second trials with held wrists and the same nine with smooth moving wrists: standing; forward 0.15/0.3/0.5 m/s; backward/left/right 0.3 m/s; and two turns at 0.3 rad/s. Use the existing deterministic policy, evaluation seed 104729, nominal physics, no observation noise, and 0.73 m pelvis command. Score after the first second, excluding all samples after a trial's first failure. Moving wrists use the existing 6 cm X / 4 cm Z sweep and 0.15 rad pitch.

There are **72 fresh E checkpoint trials**. The **18 D25k reference trials are reused** from the completed D refinement study: exact checkpoint, report/trace hashes and simulator/evaluator source hashes are verified first. Reports and traces are copied into the new study for provenance. The new analysis recomputes their metrics. No claim is made that reused references are fresh trials.

## Promotion criteria recorded before training

An E checkpoint qualifies only when all these hold:

1. Both conditions complete all nine full 60-second trials, all moving cases show alternating steps, and standing drift passes the existing check.
2. Every required moving speed/turn response retains at least **90% of D25k**, separately by condition and command.
3. The worst left/right heading excursion across both conditions is ≤ **1.10 × 24.794086° = 27.273495°**.
4. Mean wrist position error is strictly lower than D25k in **each** condition: holding <3.935694 mm and sweep <4.723337 mm. Mean orientation error is no more than 110% of D25k in each condition (holding ≤1.176467°, sweep ≤1.299957°).
5. Retain the previous forward/backward heading check: peak excursion ≤ `max(10°, baseline peak + 5°)`, per command/condition.

Wrist means cover both wrists over the six required moving commands. The extra 0.15/0.5 m/s probes participate in survival/stepping checks. Candidates also retain the prior loose wrist regression checks; the new precision/orientation requirements are stricter.

Eligible candidates rank by mean position error averaged across both wrist conditions, then worst sidestep heading. Select unchanged D25k if no E checkpoint qualifies. The rule is versioned in [stage_e_selection.py](../resgac/tasks/stage_e_selection.py) and saved into `study.json` before the first full-training step.

If the gate passes, continue from the selected E snapshot toward E60k with the same baseline settings and checkpoint checks. The pilot itself stops at E10k so the decision can be audited before extension. If it fails, do not extend this recipe. These are single-seed nominal promotion criteria; D25k itself does not meet the absolute speed/heading targets, and a passing pilot does not certify robustness or later-stage success.

## Execution and artifacts

```bash
/home/user/agile_ws/agile/.venv/bin/python scripts/run_stage_e_pilot.py
```

The detached runner uses one trainer and at most one evaluator concurrently. Evaluation does not restart training replay. The pilot has a two-hour wall bound; creating `outputs/stage_e_pilot/STOP` stops only its owned processes. Sources are archived and checked before each launch.

[REPORT.md](../outputs/stage_e_pilot/REPORT.md) and `study.json` record live progress, exact commands, parameters and exits. `EVALUATION_REPORT.md`, `decision.json` and `comparison.png` contain the final audit and gate results. `selected.pt` is a byte-identical copy of the selected E checkpoint or the original D25k fallback; its metadata preserves the actual stage and counters.
