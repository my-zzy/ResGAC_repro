# Frozen-D25k sampling experiment and Stage E selection

Protocol recorded on **2026-11-25 (Asia/Shanghai), before the full experiment**. The user authorized the two continuations and checkpoint selection for Stage E. This experiment stops after selection; it does not launch Stage E.

**Follow-up, 2026-11-26:** The subsequent [10k Stage E pilot](STAGE_E_PILOT.md) completed from selected original D25k, failed its promotion gates, and retained D25k. Statements below about E being unstarted describe the completed D experiment at its handoff.

## Completed result

Both 10k continuations and all 18 evaluations completed in approximately **55 minutes**. All **162/162** nominal command trials survived. **Original D25k is retained for Stage E**, copied byte-for-byte to [selected_for_stage_e.pt](../outputs/stage_d_refinement/selected_for_stage_e.pt). Stage E has not started.

Worst sidestep heading across held/moving wrists is **24.79°** for unchanged D25k, **39.75°** for the best targeted snapshot (D27.5k), and **101.44°** for the best frozen-control snapshot (D30k). All eight new checkpoints fail at least one prespecified regression limit. Targeted sampling beats the matched control on heading at all four snapshots but does not beat the starting policy. See [the full audited selection](../outputs/stage_d_refinement/SELECTION_REPORT.md) and [chart](../outputs/stage_d_refinement/comparison.png).

The selected original checkpoint already uses baseline profiles. The handoff's explicit baseline overrides make the intended E regime unambiguous; D-only overrides would be necessary if a frozen/targeted continuation had been selected.

## Motivation and starting point

The earlier original D25k–50k comparison found D25k had the lowest worst sidestep heading excursion (24.79° across held/moving wrists). Further original-schedule training improved wrist precision but did not consistently improve heading. The existing heading penalty acts only when translation command magnitude exceeds 0.05 m/s and absolute yaw command is below 0.03 rad/s. It penalizes yaw rate averaged over the gait plus an instantaneous yaw-rate term; it does not directly penalize accumulated heading angle.

Under original D sampling, only approximately 3.3% of sampled commands qualify for this penalty. The proposed sampler raises eligibility to approximately 47.6%. These proportions were measured from 100,000 sampled commands, seed 104729. This is a plausible command-coverage gap, not proof of the cause of heading drift. The earlier balanced-C experiment did not win, so the change is evaluated against a matched control.

Both branches start from exactly:

`outputs/stage_d_comparison/original/checkpoint_D_25000.pt`

SHA-256: `562ca85527dbf92a07598801c7fff440dd713cd6775fb31a0cfc6ab23caa2f63`.

This checkpoint inherits corrected fresh-C → C35k → original D25k, for a cumulative counter of 60,000. It does not descend from historical Stage B or use G16. The complete ancestry is in [the progress guide](STAGE_PROGRESS_AND_CHECKPOINTS.md).

## Training settings

| Setting | Control | Targeted |
|---|---|---|
| Command profile | `baseline` | `targeted_d`, version 1 |
| Standing | 20% | 20% |
| Pure longitudinal, forward/backward | 0% | 20% |
| Pure lateral, left/right | 0% | 30% |
| Pure turning | 5% | 5% |
| Mixed planar/yaw | 75% | 25% |
| Curriculum profile | `frozen_d25k`, version 1 | Same |
| Additional training iterations | 10,000 | 10,000 |

Category probabilities are per command sample; realized occupancy can differ because episode terminations and command durations vary. Longitudinal/lateral signs and active magnitudes are uniform within existing symmetric limits. The sampler consumes the same number/order of random draws. Height, duration, phase, wrist workspace sampling and other random draws retain their existing implementation.

**Every effective task/reward parameter is frozen at original D25k's zero-based parameter iteration 24,999.** This includes the wrist reward ramps. Key values:

| Parameter | Fixed value |
|---|---:|
| Planar/yaw limits | ±0.7 m/s / ±0.7 rad/s |
| Pelvis command height | 0.55–0.80 m |
| Reset joint scale | 0.7–1.3 |
| Wrist workspace fraction | 0.70 |
| Wrist trajectories | Enabled |
| Command duration | 3–6 s |
| Linear exponential denominator | 0.175005 |
| Yaw exponential denominator | 0.25 (existing default) |
| Wrist position denominator | 0.00260016 |
| Wrist orientation denominator | 0.0520032 |
| Wrist rotation reward weight | 2.5 |
| Arm residual penalty weight | −0.050002 |
| Pose / arm velocity / twist weights | −1 / −0.02 / −0.02 |

All other reward weights are unchanged, including the existing heading penalty. The exact dictionary is in [configuration_validation.json](../outputs/stage_d_refinement/configuration_validation.json).

Shared: 1,024 environments, batch 2,048, replay 1,024 steps/environment, eight SAC updates, training seed 42, AMP and compilation, domain randomization and observation noise, joint-range action bounds, 37 mm foot contact point, explicit GAC, optimizer beta2 0.999. Network, optimizer, normalization and RNG load from D25k; simulation and replay restart. Both smoke runs use separate directories and are never starting checkpoints for the full experiment.

The resumed D counter advances **25,000 → 35,000**; cumulative counter **60,000 → 70,000**. Therefore `--iterations-per-stage 35000` is the target counter and `--start-stage` must be omitted. Supplying `--start-stage D` would reset the stage counter, which is not intended here. Each branch adds 10.24 million environment transitions.

## Evaluation schedule

Save checkpoints at D27,500 / D30,000 / D32,500 / D35,000, corresponding to +2,500 / +5,000 / +7,500 / +10,000 new iterations. Evaluate each with held wrists and moving wrists. Reevaluate unchanged D25k under the same current code as the fallback reference: 18 total checkpoint/condition evaluations, 162 command trials.

Each evaluation runs nine parallel 60-second trials: standing, forward 0.15/0.3/0.5 m/s, backward/left/right 0.3 m/s, and left/right turns 0.3 rad/s. Pelvis height is 0.73 m; physics nominal, observation noise off, evaluation seed 104729, deterministic policy. Moving wrists follow the existing smooth 6 cm X / 4 cm Z sweep and 0.15 rad pitch. The first second and post-failure/reset samples are excluded.

The existing strict diagnostic targets remain 80% command tracking and at most 10° heading excursion during translation. These are engineering targets, not paper benchmarks. Nominal tests at one height do not cover the whole D training distribution.

## Prespecified selection rule

Candidates are unchanged original D25k plus all eight new checkpoints. Eligibility requires, in **both** wrist conditions:

1. All nine trials survive the full 60 seconds; all eight moving trials show alternating steps; standing drift passes the existing check.
2. Each of the six required moving commands retains at least **90% of the starting checkpoint's speed/turn ratio**. This is a relative regression limit, not a claim of accurate speed tracking.
3. Mean wrist position error across both wrists and six required moving commands is ≤ `max(5 mm, 1.10 × baseline mean)`; mean orientation error is ≤ `max(1.5°, 1.10 × baseline mean)`.
4. Forward/backward peak heading excursion is ≤ `max(10°, baseline peak + 5°)`, separately per command and condition.

Rank eligible checkpoints by **smallest worst left/right heading excursion across both wrist conditions**. Mean wrist position error breaks ties. If no new checkpoint improves on D25k while satisfying these limits, retain unchanged D25k. No checkpoint is selected just because it is newest.

The rule is versioned in `resgac/tasks/stage_d_selection.py` and recorded in `study.json` before training. This is a heading-prioritized choice for the user's intended application; it is not an all-purpose or hardware qualification score.

## Execution and outputs

Run with the existing environment:

```bash
/home/user/agile_ws/agile/.venv/bin/python scripts/run_stage_d_refinement.py
```

The detached runner starts at most two trainers and one evaluator concurrently. Evaluations do not reset training replay. Expected duration is roughly 45–60 minutes, subject to measured GPU throughput and evaluation time. It has a two-hour wall limit. Creating `outputs/stage_d_refinement/STOP` requests termination of this study's processes only. All training/evaluation Python sources are archived and checked for changes before launches.

Outputs under `outputs/stage_d_refinement/`:

- `control/` and `targeted/`: numbered checkpoints, configuration/source snapshots, training metrics, traces and per-command reviews.
- `REPORT.md` / `study.json`: live and final progress, commands, exits and hashes.
- `selection.json` / `SELECTION_REPORT.md` / `comparison.png`: audited ranking and results.
- `selected_for_stage_e.pt`: byte-identical copy of the selected checkpoint, retaining original metadata.
- `stage_e_handoff.json`: selected source/hash and explicit resume profile overrides. Stage E remains unstarted.

The frozen curriculum and targeted sampler are D-only. An eventual E run must explicitly set `--start-stage E --end-stage E --curriculum-profile baseline --command-profile baseline --reward-profile baseline` to enter the repository's existing E regime. Its budget and performance checks should be specified when E is launched.
