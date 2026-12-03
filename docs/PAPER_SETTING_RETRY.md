# Fresh paper-setting training retry

Authorized **2026-12-01 (Asia/Shanghai)**. Train a fresh Unitree G1 ResGAC-H0 policy through A→B→C→D→E→F, using the published environment/batch sizes and baseline rewards/curriculum, with the known action-scaling and foot-measurement corrections. This is a new independent lineage; it does not load the previous C, D, E or G16 weights.

**Completed 2026-12-02 at 01:29 Asia/Shanghai**, after starting 2026-12-01 at 18:42. All **210k iterations** and 14 diagnostic evaluations finished in **6 h 47 min 23 s**. A/B/C did not stop early. Configuration, source archive, stage counters, checkpoint hashes and finite metrics passed the final audit. The full-size replay and PyTorch allocations occupied approximately 14 GiB, with simulator allocations additional. [Launch metadata](../outputs/paper_setting_retry/launch.json) records the supervisor and preflight checks.

**F60k learned walking and survives 18/18 nominal fixed-command tests**, but sidestep heading reaches **119.41°**, moving-wrist position error is **8.55 mm**, and lateral/turn commands remain slow. Existing adapted D25k remains selected; the fresh run does not qualify to replace it. See the [final evaluation and videos](../outputs/paper_setting_retry/EVALUATION_REPORT.md), [chart](../outputs/paper_setting_retry/evaluation_summary.png), and [training audit](../outputs/paper_setting_retry/audit.json).

| Endpoint | Stage / cumulative iterations | Checkpoint |
|---|---:|---|
| A | 10k / 10k | `outputs/paper_setting_retry/training/stage_A.pt` |
| B | 10k / 20k | `outputs/paper_setting_retry/training/stage_B.pt` |
| C | 20k / 40k | `outputs/paper_setting_retry/training/stage_C.pt` |
| D | 50k / 90k | `outputs/paper_setting_retry/training/stage_D.pt` |
| E | 60k / 150k | `outputs/paper_setting_retry/training/stage_E.pt` |
| F | 60k / 210k | `outputs/paper_setting_retry/training/stage_F.pt` |

F60k SHA-256: `46da274a7b7567fcb31928ce2d438ab264da054471ac8321e62b21a407323d2a`. The audit records every endpoint's full hash. All periodic 5k snapshots remain available.

## Run and settings

Output: `outputs/paper_setting_retry/`. Trainer: `scripts/train.py`, supervised by [run_paper_retry.py](../scripts/run_paper_retry.py). Use `/home/user/agile_ws/agile/.venv/bin/python` on the existing RTX 5090 (32 GB).

| Setting | This run |
|---|---|
| Initialization / seed | Fresh network, Stage A, seed 42; no resume checkpoint |
| Method / frame | Whole-body ResGAC, explicit GAC, H0 |
| Parallel environments | 4,096 |
| Batch | 8,192 before mirroring; 16,384 afterward |
| Replay | 1,024 steps/environment; 4,194,304 total transitions |
| Updates / policy delay | Eight SAC updates per control step / actor every fourth update |
| A/B/C maximum budgets | 10k / 10k / 20k, with configured published early stopping enabled |
| D/E/F budgets | 50k / 60k / 60k, completed in sequence |
| Maximum cumulative budget | 210,000 iterations; 860.16 million environment transitions |
| Reward, command, curriculum profiles | All baseline; no tighter C tracking ablation, balanced/targeted sampling, or gradual-D variant |
| Foot measurement | Rotated contact point 0.037 m below ankle, including corresponding point velocity |
| Non-arm action bounds | Per-joint range scaling; arms retain ±0.75 rad residual around GAC |
| Compute / variation | AMP, compilation, observation noise and domain randomization enabled |
| Save interval | 5,000 iterations plus each stage endpoint; retain all snapshots |
| Workspace | Existing seeded FK bank `outputs/full_training/workspace.pt`; SHA-256 `ab4e77315a40ac6a9a5ecaea06c2a5432b6684c2d6329755c78f1ff3031b5bde` |

Published settings are checked against Table II of [ResGAC.pdf](../ResGAC.pdf) and the [authors' supplement](https://raw.githubusercontent.com/ResGAC/ResGAC-website/main/details.html). A/B/C early stopping uses the existing interpretation: mean length of the latest 1,000 completed training episodes ≥990, with stage minimum/patience; the original evaluation cadence is unspecified. D50k feeds E directly; no D25k selection shortcut. E60k feeds F directly. Diagnostic evaluation failures do not truncate the curriculum or change its settings.

## Optimizer choice and limits of exact reproduction

Use beta2 **0.95**, matching the inspected upstream Holosoma FastSAC [optimizer definitions](../outputs/stage_c_investigation/reference_sources/holosoma_fast_sac_agent.py). This differs from the previous local full run and adapted C/D/E lineage, which used 0.999. The supplement does not publish beta2; its source and choice are explicitly recorded. This is not an isolated two-bug ablation of the first run.

No learning/controller source is modified for this retry. Actor/critic optimizers remain local AdamW at learning rate 0.0003 and weight decay 0.001. The local entropy optimizer remains Adam, while inspected upstream uses AdamW. Normalization is updated per augmented minibatch rather than batched across updates. These are remaining optimizer/normalizer implementation differences, not hidden claims of exact source parity.

Other previously documented uncertainties remain: Isaac Lab and robot asset equivalence, exact task-space trajectory data/distribution, workspace-bound interpolation, gait timing, tool calibration, replay reset at stage boundaries, and unpublished controller details. See [REPRODUCTION.md](REPRODUCTION.md). H0 is the selected reference-frame variant, not an exhaustive P/H/H0 reproduction matrix. This run matches the published numerical training settings where available, with an independently implemented simulator/task/learner.

## Evaluation, provenance and stopping

Keep one continuous trainer through all stages so diagnostics do not recreate its replay. Run at most one separate evaluator alongside it. Evaluate seven snapshots: C endpoint, D25k, D endpoint, E30k, E endpoint, F30k and F endpoint. Each receives held-wrist and moving-wrist nine-command 60-second diagnostics: **14 evaluation jobs / 126 trials**. The C moving-wrist condition is a transfer probe outside C's fixed-wrist task. These are nominal diagnostics, not the original hardware benchmarks.

Source hashes and exact commands are saved in `study.json`; the trainer archives its source/configuration. The supervisor checks source consistency before each evaluator. At completion it verifies stage counters and ancestry, all stage checkpoint tensors, effective reward parameters, source/configuration hashes, and evaluation metrics regenerated from saved traces. It produces `audit.json` and a final `REPORT.md`. No new working policy is selected automatically, and no second training branch is launched.

Creating `outputs/paper_setting_retry/STOP` requests a graceful stop of owned processes. The supervisor has a 24-hour operational bound; stop/error states are recorded as incomplete. It does not label an interrupted run as complete. Diagnostic score thresholds are not stop conditions.

## Runtime: estimate and measured result

Measured completion: **6.79 hours including diagnostics/audit**, approximately 6.72 hours in the trainer, for all 210k iterations. The estimate below was recorded before completion.

The historical 4,096-environment, batch-8,192 run used **23,980 seconds (6.66 hours)** for 210k training iterations, with an average 8.76 iterations/s. Per-stage averages were approximately 9.3/s for A–C and 8.3–8.9/s for D–F. This is the same local machine/port, but the new action/optimizer settings can change behavior and throughput.

Initial estimate: **7–9 hours including startup and diagnostic overhead**. At that rate, C completes in roughly 1–1.5 hours, D in roughly 3–4 hours cumulative, E in roughly 5–6.5 hours cumulative, and F plus remaining evaluations in roughly 7–9 hours. Early stopping can shorten A–C. Shared GPU usage can increase duration. `REPORT.md` updates an estimate from measured throughput after startup; it is not a completion guarantee.

Run using:

```bash
/home/user/agile_ws/agile/.venv/bin/python scripts/run_paper_retry.py
```

[Final run status](../outputs/paper_setting_retry/REPORT.md) · [Exact run metadata](../outputs/paper_setting_retry/study.json)
