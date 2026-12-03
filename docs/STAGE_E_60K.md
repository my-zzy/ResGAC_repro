# Stage E continuation to the full 60k budget

**Completed; status checked 2026-12-01.** E60k / cumulative120k reached with unchanged settings. All 40 follow-up evaluation jobs and the final audit completed; 360/360 new trials survived. No E snapshot passed all selection criteria, so original D25k remains selected. Total continuation plus evaluation time was about 2 h 15 min, finishing 2026-11-26 around 16:45 Asia/Shanghai. No further training was launched. [Full results](../outputs/stage_e_60k/FULL_HISTORY.md) · [history chart](../outputs/stage_e_60k/FULL_HISTORY.png). The launch protocol below is retained for provenance.

Authorized **2026-11-26 (Asia/Shanghai)**. The user corrected the target to **60,000 total Stage E iterations**, matching Table II on page 5 of [ResGAC.pdf](../ResGAC.pdf). Resume the existing E10k checkpoint and add **50,000 iterations**. No 90k run was launched. This supersedes the pilot's recommendation to stop after failed promotion gates.

**Launched and verified:** the trainer advanced beyond E10k with unchanged SAC arguments and effective E parameters. [Launch verification](../outputs/stage_e_60k/launch_verification.json) records the checked counter, time and process IDs; [live progress](../outputs/stage_e_60k/REPORT.md) is authoritative for current status.

## Continuation and checkpoints

Resume [checkpoint_E_10000.pt](../outputs/stage_e_pilot/training/checkpoint_E_10000.pt), SHA-256 `76590e607d6317669f3b8d9773e70241a110e76b52734b14eb1ce546ed8357c5`. Its metadata is E10,000 / cumulative70,000. The target is **E60,000 / cumulative120,000**. This adds 51.2 million environment transitions at 1,024 environments.

The lineage is fresh corrected C → C35k → original D25k → E10k → E60k. Resume networks, optimizers, normalizers, entropy and RNG; simulator and replay restart. The launch omits `--start-stage` so the E counter continues from 10k rather than resetting. `--iterations-per-stage 60000` is the total target, not 60k additional iterations.

Save every 2,500 iterations under `outputs/stage_e_60k/training/`: `checkpoint_E_12500.pt` through `checkpoint_E_60000.pt`, plus final `stage_E.pt`. Preserve all earlier pilot checkpoints and original D25k. D25k remains the selected working policy until the completed E history is reviewed.

## Unchanged training settings

Use the same baseline E recipe as the pilot, documented in [STAGE_E_PILOT.md](STAGE_E_PILOT.md). No heading, reward, observation, controller or sampling repair is applied during this continuation.

| Setting | Value |
|---|---|
| Python | `/home/user/agile_ws/agile/.venv/bin/python` |
| Seed / environments / batch | 42 / 1,024 / 2,048 |
| Replay / updates | 1,024 steps per environment / eight SAC updates per control step |
| Profiles | Baseline reward, command and curriculum |
| Command sampling | 20% stand / 10% pure turn / 70% mixed |
| Limits | Planar ±0.7 m/s; yaw ±0.7 rad/s; pelvis 0.55–0.80 m |
| Wrist reward | Position denominator 0.001, L1 coefficient 0.01; rotation denominator 0.02, weight 3 |
| Velocity kernels | Linear denominator 0.10; yaw denominator 0.25 |
| Arm penalties | Residual −0.05; arm velocity −0.05; wrist twist −0.05 |
| Other contract | Joint-range actions, explicit GAC, H0 frame, foot offset 0.037 m, optimizer beta2 0.999 |
| Training variation / compute | Observation noise and domain randomization enabled; AMP and compilation enabled |
| Early stopping | Disabled; poor interim evaluation scores do not stop the run |

The 60k budget matches the paper. This remains the adapted corrected-G1 lineage with the previously documented implementation and training-budget differences; completing E60k does not make it an exact paper reproduction.

## Evaluation and completion

Evaluate every new checkpoint in both held-wrist and moving-wrist conditions, using the existing nine-command, 60-second nominal protocol. Twenty new checkpoints produce 40 evaluation jobs and **360 fresh trials**. Reuse and verify the earlier pilot's 72 trials and D25k's 18 reference trials. Use one trainer and at most one evaluator concurrently.

The existing relative survival, speed, heading and wrist criteria remain diagnostic and guide final checkpoint selection. **They do not gate continuation to E60k.** Plot the entire E2.5k–60k history to preserve the nonmonotonic heading trend. Choose repairs only after reviewing the completed budget. Stage F is not automatically launched.

Launch the detached supervisor with:

```bash
/home/user/agile_ws/agile/.venv/bin/python scripts/run_stage_e_60k.py
```

The supervisor has a six-hour operational wall bound. Its expected duration is approximately 2–3 hours based on the earlier pilot, subject to GPU contention and evaluation overhead. A technical failure, explicit stop, or wall-bound expiry is recorded as incomplete, never as budget completion. Creating `outputs/stage_e_60k/STOP` requests termination of owned training/evaluation processes.

[REPORT.md](../outputs/stage_e_60k/REPORT.md) and `study.json` track live counters and evaluations. `continuation.json` tracks the outer supervisor. At completion, `FULL_HISTORY.md`, `FULL_HISTORY.png`, and `FULL_HISTORY.json` combine the pilot and continuation, audit evaluation traces, and record selection. The runner archives source/configuration hashes before launch and checks them before every subsequent evaluator.
