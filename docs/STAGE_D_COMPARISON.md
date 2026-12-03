# Two Stage D continuations from control C35k

The user authorized two Stage D trainings: the current repository's original D settings and the proposed gradual adaptation. Both use the same whole-body ResGAC policy on Unitree G1, starting from [control C35k](../outputs/stage_c_command_ablations/control/checkpoint_C_35000.pt). This is separate from the frozen G16 walker project.

Live state and checkpoint results: [study report](../outputs/stage_d_comparison/REPORT.md).

Exact lineage, checkpoint paths and settings are collected in the
[stage-progress guide](STAGE_PROGRESS_AND_CHECKPOINTS.md). The requested
[original D30k–45k evaluations](../outputs/stage_d_comparison/intermediate_evaluation/REPORT.md)
are complete: all 72 new trials survive. They use the same nominal 60-second
protocol as D25k/D50k and do not retrain policies. Original D25k remains best
for lateral heading across the six checkpoints; D40k is the strongest new
intermediate when balancing heading and wrist precision.

Both 50,000-iteration trainings and their scheduled evaluations completed on 2026-11-25. The [final audited evaluation](../outputs/stage_d_comparison/review/REPORT.md) favors original D50k over adapted D50k; both survive the nominal moving-wrist trials, while the adapted run has substantially worse lateral heading. Original D25k remains a useful comparison for preserving sidestep heading. The review includes recomputed metrics, source/checkpoint verification, and trajectory plots.

The subsequent [frozen-D25k sampling experiment](STAGE_D_REFINEMENT.md) is complete. Both 10k continuations survive all nominal tests but do not beat original D25k on worst sidestep heading. **Original D25k is selected for Stage E**, and the subsequent [10k E pilot](STAGE_E_PILOT.md) completed without passing promotion; D25k remains selected. See [the selection report](../outputs/stage_d_refinement/SELECTION_REPORT.md).

## Fixed shared setup

Each branch trains **50,000 new Stage D iterations**, with 1,024 environments, batch 2,048, eight SAC updates, replay 1,024 steps/environment, seed 42, AMP/compile, observation noise and domain randomization. The D counter begins at zero; the inherited cumulative counter starts at 35,000 and reaches 85,000. Neither branch advances to E or F.

Both restore the same networks, optimizers, normalization and Torch RNG from C35k; simulator state and replay restart. Both keep joint-range non-arm actions, the corrected 37 mm foot-contact point, explicit GAC integration, H0 wrist commands, and optimizer beta2 0.999. Smoke-test checkpoints are not used for the full training.

“Original” means the existing D task/reward schedule on this corrected reproduction setup. It does not mean reverting the foot measurement bug, restoring the failed first policy, using G16, or claiming the paper's exact simulator setup.

## Differences between branches

| Setting | Original | Adapted |
|---|---|---|
| Linear tracking denominator | 0.25 initially; linearly reaches 0.10 over D10k–40k | 0.10 throughout |
| Yaw tracking denominator | 0.25 throughout | 0.10 throughout |
| Planar velocity component limits | ±0.7 m/s from start | ±0.3 initially, expanding to ±0.7 |
| Yaw command limits | ±0.7 rad/s from start | ±0.5 initially, expanding to ±0.7 |
| Height range | 0.55–0.80 m from start | 0.68–0.78 initially, expanding to 0.55–0.80 |
| Wrist workspace interpolation fraction | 0.70 from start | 0.10 initially, expanding to 0.70 |
| Initial joint-position multiplier range | 0.7–1.3 from start | 0.85–1.15 initially, expanding to 0.7–1.3 |

The adapted branch holds the initial ranges for **D0–5k**, expands them linearly over **D5k–25k**, then holds the original D task ranges over **D25k–50k**. This makes the prior “gradually introduce moving wrists and broader commands” proposal concrete and reproducible. It is a prespecified schedule; it does not wait for an automatic performance gate. Checkpoint evaluation reports regressions for review.

Workspace fraction is the existing interpolation between the fixed rest pose and an FK-sampled feasible wrist endpoint, including orientation. It is not an amplitude in meters and does not guarantee a collision-free path. Both branches use the same endpoint bank and smooth 3–6 second trajectories.

All other D settings remain matched: 20% standing / 5% pure turning / 75% mixed commands, maximum tracking weights 2/1.5, non-arm smoothing weights −1/−0.1, the existing hand-precision/residual ramps, and the other reward terms. This is a comparison of two packages of changes, not a causal separation of each individual adaptation.

## Implementation and checkpoint contract

The immutable base schedule remains in [curriculum.py](../resgac/tasks/curriculum.py). The adapted overlay is versioned in [curriculum_profiles.py](../resgac/tasks/curriculum_profiles.py). Both trainer invocations explicitly select `--reward-profile baseline`; the adapted branch's `--curriculum-profile gradual_d` supplies the two tracking overrides as well as task-range expansion. The recorded effective parameters describe the actual rewards, so the generic reward-profile name should not be interpreted alone.

Checkpoint metadata records the curriculum definition, exact zero-based parameter iteration and effective stage parameters. Evaluators restore that schedule position instead of evaluating late D checkpoints with the beginning-of-D parameters. Numbered checkpoints become visible atomically so background evaluators cannot read partially written files.

## Checkpoints and evaluations

Checkpoints are retained every **5,000 iterations**. At **D5k, D10k, D25k and D50k**, both branches receive the same nine 60-second fixed-velocity trials twice: once holding the wrists, once following a smooth wrist sweep. The seven required commands are standing, four translations at 0.3 m/s and two turns at 0.3 rad/s; the extra probes are forward at 0.15 and 0.5 m/s. The sweep uses 6 cm fore/aft motion, 4 cm height motion and 0.15 rad pitch in H0. The starting C35k policy receives the same tests as a reference.

Evaluation uses fixed 0.73 m height, nominal dynamics and deterministic actions without observation noise. The first second and all samples after a first failure/reset are excluded. Saved traces support survival, actual speed, alternating steps, peak/net heading excursion, wrist errors and foot/joint quality review. Existing ≥80% speed and ≤10° heading targets remain diagnostic checks, not automatic advancement gates or paper benchmarks.

These checkpoint tests do not cover the full ±0.7 velocity range, broad height range, starts/stops or randomized robustness. Those remain follow-up validation before treating either policy as a general combined controller.

The detached [runner](../scripts/run_stage_d_comparison.py) runs two trainers plus at most one evaluator concurrently. Evaluation does not restart either trainer or its replay. It records arguments, hashes, process IDs, exit codes and reports in `outputs/stage_d_comparison`. A root `STOP` file requests graceful checkpointed training stops; a six-hour ceiling prevents an unbounded run. Sources are checked before new subprocess launches to prevent silently mixing code versions within the study.

## Validation before the full launch

All 86 CPU tests passed. Both 100-iteration GPU training smoke tests completed with finite weights and 91 learning updates; the evaluator restored each checkpoint's exact effective parameters. These validate execution and checkpoint handling, not learned task success.

All nine six-second moving-wrist smoke trials failed for both tiny smoke checkpoints. The untouched starting C35k checkpoint also failed all nine, mostly within the first second. This establishes that transferring to moving wrist targets is already a behavioral limitation before any D training. Its first 18 wrist-command normalization features have almost zero variance and the normalizer has approximately 2.29 billion accumulated samples; this may contribute to the transfer difficulty, but no causal normalization ablation was performed. Neither branch silently resets or modifies that state. Both full runs start from the untouched C35k checkpoint, and the common moving-wrist baseline is included in the study. Details: [validation.json](../outputs/stage_d_comparison/validation.json).
