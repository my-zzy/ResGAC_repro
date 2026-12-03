# Frozen G16 walking controller

The supplied G16 policy is available as a separate frozen walking controller in
this repository. It can drive the lower body while the existing geometric
admittance controller (GAC) controls the arms. This hybrid uses pretrained
locomotion instead of learning it during ResGAC Stage C.

The imported model is the deployed `g16` from
`/home/user/Humanoid-Scanner/deploy/Humanoid-Scanner-develop-policies_collection-test/scan_official/policies/g16/`.
Its ONNX hash exactly matches the collection variant
`lyx_g_walker_g16-land10-d60-p07-s45-m24998`.
The copied graph, original YAML, and extracted interface description are in
[pretrained/g16](../pretrained/g16/contract.json). Original source paths and hashes
are recorded in [g16_sources.json](../third_party/g16_sources.json).

## Control contract

| Item | Preserved behavior |
| --- | --- |
| Controlled joints | 12 leg joints plus waist roll and pitch |
| Remaining joints | Waist yaw and both seven-joint arms |
| Actor | 265 inputs, hidden layers 256/256/128 with ELU, 14 raw outputs |
| History | Five samples per observation term, oldest first |
| Gait clock | Period 0.7 s; clock disabled when command-vector norm is at most 0.1 |
| Control rate | 50 Hz, with physics at 200 Hz |
| Quaternion | Export expects wxyz; adapter converts Isaac Lab 3 xyzw |
| Action mapping | Absolute joint target = default + 0.5 × raw output, with the export's ±10 rad clamp |
| Normalization | Exported fixed scales and history; no additional running normalization |
| Reset | Clear each environment's previous action, history, and phase |

The adapter maps joints by name. It uses the source DC-motor gains, effort and
velocity limits, armatures, and default leg pose. The original baseline uses zero
actuator delay and no domain randomization. The later
[completion study](G16_COMPLETION.md) adds explicit robustness profiles.
The ResGAC ±0.25 rad non-arm target
mapping is not applied to G16's absolute targets.

The standalone PyTorch implementation is reconstructed from the supplied ONNX
weights. CPU tests compare recurrent outputs with ONNX Runtime across command
changes, gait gating, and resets. Batched inference can run on the GPU without
importing the source AGILE or Humanoid-Scanner packages.

## Run the evaluations

From the repository root, using the shared interpreter:

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python

# Six 20-second trials: stand, forward, backward, left, right, turn.
$PY scripts/evaluate_g16.py --headless \
  --output outputs/g16/held_arms.json

# Same commands with nominal GAC holding the hands in H0.
$PY scripts/evaluate_g16.py --headless --arm-control gac \
  --output outputs/g16/gac_holding.json

# Forward walking and moving hand targets, recorded at real-time playback speed.
$PY scripts/evaluate_g16.py --headless --num-envs 1 --command .3 0 0 \
  --arm-control gac --trajectory sweep --enable_cameras \
  --video outputs/g16/gac_sweep.mp4 --output outputs/g16/gac_sweep.json
```

Each run first settles for one second with zero velocity command, then executes
the requested trial. Reported tracking and motion statistics omit the first
second of that trial and stop contributing samples after its first failure.
Reports include the policy hash, command, survival, finite-difference body
velocity, yaw rate, foot contact fractions, foot-height excursion, and hand errors.
Foot-height excursion is peak-to-peak link motion, not calibrated sole clearance.
The video camera follows the pelvis, so displacement should be assessed together
with the speed overlay and report.

ONNX and ONNX Runtime are already installed in the requested interpreter. They
are declared under the optional `g16` dependency group for another installation.

## Verified simulation results

On 2026-11-22, all six 20-second command trials survived with held arms, and all
six survived with nominal GAC holding the hands. The separate forward-walking
trial with sweeping hand targets also survived its full 20 seconds.

| Forward trial, commanded 0.3 m/s | Mean forward speed | Mean hand position error |
| --- | --- | --- |
| Held arms | 0.215 m/s | — |
| GAC holding | 0.218 m/s | 15.7 mm |
| GAC sweep | 0.216 m/s | 21.4 mm |

These are individual simulation trials without domain randomization. Forward
speed still undershoots the command; this is a working compatibility baseline,
not a robustness result or a completed paper reproduction. CPU validation passed
48 tests, including comparison with the original ONNX recurrent inference.

- [Walking with moving hand targets, 20-second video](../outputs/g16/gac_sweep.mp4)
- [Held-arm command trials](../outputs/g16/held_arms.json)
- [GAC holding command trials](../outputs/g16/gac_holding.json)
- [GAC sweep report](../outputs/g16/gac_sweep.json)
- [Compatibility and validation summary](../outputs/g16/compatibility.json)

## Relationship to the original reproduction

The original 29-action FastSAC actor, A–F trainer, and saved checkpoints retain
their existing interfaces. `--resume` still expects a compatible ResGAC checkpoint.
G16 has its own environment and physical-target interface.

The original `evaluate_g16.py` evaluates held arms or nominal GAC. The separate
arm-residual trainer below learns corrections with G16 frozen. The existing
`--method decoupled` option trains non-arm joints with GAC arms; it is a different
architecture from a frozen walker with learned arm residuals.

This is a pretrained-locomotion variant of the reproduction. Its results should
be reported separately from the original jointly trained ResGAC policy.

## Arm-residual training

The new task gives FastSAC **14 actions, exclusively for the arms**. G16 keeps
its five-step recurrent state and its original physical joint targets. Waist
yaw stays at its default. The arm target is:

```text
q_arm_target = q_GAC + 0.25 * clip(arm_policy(observation), -1, 1)
```

The default ±0.25 rad bound is a conservative hybrid-specific choice; the
original whole-body reproduction uses ±0.75 rad. The bound is configurable and
stored in the checkpoint contract. A new actor has zero deterministic output,
so it starts at nominal GAC. G16 is excluded from optimizers, runs without
gradients, and its weights are checked for exact equality after training.

The actor/critic retain the 198/219-dimensional observation layouts. Clock
features follow G16's actual phase. Reading observations never advances G16;
each control step advances it once, and resetting an environment clears only
that environment's history. Replay retains pre-reset terminal observations.
Reflection augmentation is disabled for this variant because the supplied
walker is not guaranteed to obey exact reflection symmetry.

Training begins directly with walking and moving hands. Forward/lateral/yaw
commands range independently within ±0.3; 25% of samples stand and 10% turn in
place. Hand endpoints vary around a measured, settled H0 reference by ±6/4/4 cm
in x/y/z and ±0.15 rad in each rotation-vector component. Quintic trajectories
join endpoints over 3–6 seconds. These procedural targets are separate from
the held-out sweep/infinity evaluations.

Rewards use the original E-stage hand precision kernels, arm residual/rate/
acceleration/velocity and end-effector twist costs, joint-limit costs, survival,
termination, and velocity tracking. Foot-trajectory, pelvis-height, and posture
objectives are omitted: the arm learner cannot command the frozen walker to
follow those objectives. Height remains a fixed observation feature. This pilot
uses no physical randomization or observation noise. Fall criteria match the
verified G16 baseline: pelvis below 0.35 m or excessive tilt; physical joint
constraints and joint-limit penalties remain active.

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python

# A bounded pilot, separate from all original A–F checkpoints.
$PY scripts/train_g16_residual.py --headless \
  --run-dir outputs/g16/residual_pilot --num-envs 1024 \
  --iterations 5000 --batch-size 2048 --updates 4

# Paired nominal-GAC / learned-residual evaluations, six commands per trajectory.
$PY scripts/evaluate_g16_residual.py --headless \
  --checkpoint outputs/g16/residual_pilot/latest.pt \
  --output outputs/g16/residual_pilot/evaluation.json

# Record both controllers on the same forward sweep task.
$PY scripts/evaluate_g16_residual.py --headless --num-envs 1 \
  --command .3 0 0 --trajectory sweep \
  --checkpoint outputs/g16/residual_pilot/latest.pt \
  --video-dir outputs/g16/residual_pilot/videos \
  --output outputs/g16/residual_pilot/video_report.json
```

`--iterations` is the total target, including iterations already completed when
resuming with `--resume .../latest.pt`. Networks, optimizers and normalizers
continue; replay and simulation restart. Resume checks the walker hash, action
scale, control timing and task contract. `latest.pt`, periodic checkpoints,
`arm_policy.ts`, source snapshots, metrics and `status.json` are saved. The
TorchScript file exports only the arm residual network and its normalization;
deployment also needs G16, GAC and the observation/action adapters. A `STOP`
file in the run directory requests a checkpointed stop.

Evaluation compares holding, sweep and infinity targets with standing, forward,
backward, left, right and turning commands. Before inspecting learned results,
the pilot acceptance thresholds were set to: all trials survive; at least 5%
lower mean hand-position error; orientation no more than 0.25 degrees worse;
at least 90% of baseline command-direction velocity/yaw motion; and foot
liftoff in moving trials (each foot's contact fraction below 95% and height
excursion above 2 cm). These are local engineering checks, not paper criteria.
An evaluation reports failure if better hands come with lost walking. GPU
physics is not bitwise repeatable across resets, so a small single-trial gain
still requires repeated-seed validation.

## First arm-residual pilot results

The 2026-11-22 pilot completed **5,000 iterations with 1,024 environments**:
5,120,000 transitions and 19,964 optimizer updates in about 257 seconds of
training-loop time. G16 weights remained exactly unchanged. The arm actor
updated, its exported policy matches checkpoint inference, and checkpoint
continuation was verified in a separate 64-to-80-iteration smoke run.
All 52 CPU tests and lint/format checks passed.

Each row below aggregates six 20-second command trials, excluding the first
second. Both controllers survived all 18 trials. These are deterministic policy
evaluations with one trial per command and trajectory, without physical
randomization.

| Hand task | GAC position error | Learned residual position error | GAC orientation error | Learned residual orientation error |
| --- | ---: | ---: | ---: | ---: |
| Holding | 8.90 mm | 4.55 mm | 1.38° | 0.85° |
| Sweep | 18.78 mm | 11.63 mm | 1.51° | 0.95° |
| Infinity | 22.87 mm | 17.18 mm | 3.49° | 2.73° |

All three tasks passed the predefined pilot checks, including command-direction
motion retention and foot liftoff. In the forward holding trial, speed was
0.219 m/s with learned residuals versus 0.218 m/s with nominal GAC, for a
0.3 m/s command. The frozen walker's forward-speed undershoot remains.

- [Training status](../outputs/g16/residual_pilot/status.json)
- [5,000-iteration checkpoint](../outputs/g16/residual_pilot/iteration_5000.pt)
- [Paired evaluation and acceptance checks](../outputs/g16/residual_pilot/evaluation.json)
- [Implementation validation](../outputs/g16/residual_pilot/validation.json)
- [Learned arms while walking, 20-second sweep video](../outputs/g16/residual_pilot/videos/sweep_residual.mp4)
- [Separate video-trial report](../outputs/g16/residual_pilot/video_report.json)

The pilot video is a separate single forward-sweep trial: 0.218 m/s mean forward
speed, 16.98 mm mean hand-position error, 0.91° orientation error, and full
20-second survival. Its error is not the six-command aggregate in the table.
All 500 video frames were decoded and a sample frame was visually inspected.
The pilot established a working learned-arm variant; the broader checks were
subsequently completed in the study below.

## Completed robustness study

The follow-on [study](G16_COMPLETION.md) finished three independent 20,000-iteration
training runs and selected seed 42. Its final evaluation survived 324/324 trials
and passed 26/27 benchmark cases. The remaining failure concerns orientation on
faster, larger infinity targets. The [final report](../outputs/g16/completion/REPORT.md)
includes all results, corrected physical peg tests, videos and a runnable bundle.

## Longer trajectories and commanded wrist axes

The evaluator can draw RGB coordinate frames directly in the simulator at both
commanded wrist poses: **X red, Y green, Z blue**. The markers use the world-space
command transforms saved with the evaluation trace and have no collision or
rigid-body properties. They show the desired poses; the robot wrists show the
actual motion. Their USD transforms are checked against the command transforms
at the end of the run.

`long_reach` follows distinct smooth position and orientation frequencies for
the two wrists, giving a continuous path without a short repeating loop. Offsets
from the settled H0 poses stay within ±5.5/4/4 cm in x/y/z and ±0.12/0.15/0.12 rad
in rotation-vector components. A three-second smooth ramp starts at the resting
pose. These are demonstration commands, with no additional policy training.

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python
$PY scripts/evaluate_g16_residual.py --headless \
  --checkpoint outputs/g16/completion/selected.pt \
  --trajectory long_reach --mode residual --num-envs 1 \
  --command .3 0 0 --profile nominal --seed 1009 --seconds 120 \
  --draw-command-axes --axis-length .12 --camera-distance 2.6 \
  --video-dir outputs/g16/long_trajectory \
  --output outputs/g16/long_trajectory/report.json
```

`--draw-command-axes` also works with the other evaluation trajectories.
`--axis-length` sets arrow length in metres; `--camera-distance` sets horizontal
distance of the camera that follows the pelvis. Video playback remains 25 fps
at real-time speed, and the episode horizon expands to cover the requested time.

The [two-minute recording](../outputs/g16/long_trajectory/long_reach_residual.mp4)
completed without a fall or reset: 3,000 frames at 25 fps, approximately 23.9 m
net horizontal displacement, and mean hand error 23.67 mm / 0.90° after the
first-second warmup. The [report](../outputs/g16/long_trajectory/report.json) and
[video/coordinate audit](../outputs/g16/long_trajectory/audit.json) record the
full run. The selected policy weights are unchanged.

The [command-to-motion pipeline](G16_CONTROL_PIPELINE.md) explains the separate
walking and wrist command paths, GAC, learned arm corrections and motor control.
It also gives the command for the level right-wrist `camera_sweep` demo.
