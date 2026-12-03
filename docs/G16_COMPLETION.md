# Frozen G16 completion study

This study completes the simulation work following the first arm-residual pilot.
It uses the supplied G16 walker with a learned 14-joint arm residual around GAC.
The original whole-body A–F checkpoints are a separate experiment. Completing
this study does not establish reproduction of the paper's reported scores.

The machine-readable scope is [plan.json](../outputs/g16/completion/plan.json).
Live progress is recorded in
[pipeline_status.json](../outputs/g16/completion/pipeline_status.json).
The final report and audit are generated only after all declared jobs complete.

## Completed results — 2026-11-22

All three seeds finished 20,000 iterations; G16 weights remained unchanged.
Seed 42 was selected. The learned controller survived **324/324 final trials**
and passed **26/27 benchmark cases**. Mild-envelope mean hand errors over three
held-out seeds were 4.25 mm holding, 11.42 mm sweep and 17.01 mm infinity.

The remaining failure is orientation tracking on faster, larger infinity motion:
7.35° with residuals versus 3.94° with GAC. Corrected peg tests achieved the
declared insertion criterion in 24/24 learned trials, versus 2/24 for GAC;
22/24 learned trials remained inserted at the final tick. All 56 CPU tests
passed. Export equivalence, bundle integrity and full video decoding passed.

- [Final report and limitations](../outputs/g16/completion/REPORT.md)
- [Audit](../outputs/g16/completion/audit.json)
- [Selected checkpoint](../outputs/g16/completion/selected.pt)
- [Runnable policy/source bundle](../outputs/g16/completion/policy_bundle.zip)
- [Walking and hand sweep video](../outputs/g16/completion/videos/sweep_residual.mp4)
- [World-frame video](../outputs/g16/completion/videos/world_residual.mp4)
- [Peg insertion video](../outputs/g16/completion/videos/peg_residual.mp4)

## Training and validation protocol

Three policies start independently with seeds 42, 43 and 44. Each receives
20,000 control iterations with 1,024 parallel environments, a replay buffer of
512 steps per environment, batches of 2,048, and four learning updates per step.
That is 20,480,000 transitions per seed, or 61,440,000 across the three runs.
The nominal 5,000-iteration pilot also remains a candidate. G16 is excluded from
training, and exact equality of its weights is checked after every run.

All three new runs use the `mild` profile. Six preliminary tests isolate initial
pose, mass, friction, gains and pushes, then combine them. Each preliminary test
uses nominal GAC arms and twelve 20-second trials; all six passed survival.

| Variation | Mild training envelope | Stress evaluation envelope |
| --- | --- | --- |
| Link mass scale | 0.95–1.05 | 0.90–1.10 |
| Static/dynamic friction | 0.7–1.2 | 0.5–1.3 |
| Joint proportional/derivative gain scale | 0.95–1.05 | 0.90–1.10 |
| Initial joint offset | ±0.015 rad | ±0.03 rad |
| Initial horizontal root offset | ±0.02 m | ±0.04 m |
| Initial tilt rotation-vector components | ±0.015 rad | ±0.03 rad |
| Initial yaw rotation-vector component | ±0.05 rad | ±0.10 rad |
| Added horizontal root velocity per axis | ±0.15 m/s | ±0.30 m/s |
| Joint torque noise as fraction of effort limit | ±0.005 | ±0.01 |
| Actor observation noise | Enabled | Enabled |

Mass and friction are sampled at scene startup; gains and initial poses are
sampled at reset. Velocity perturbations occur at 5–10 second intervals.
Dynamic friction never exceeds static friction. Actor observation noise uses
the existing observation implementation; the frozen G16 input path retains its
original measurement contract. Actual simulator mass/material values and
actuator stiffness variation are included in final evaluation reports.

Checkpoint selection uses seed 104729, twelve trials per task, and the three
tasks holding, sweep and infinity. The rule chooses the lowest mean position
error among candidates passing all task checks. Checks require survival,
at least 5% lower hand position error, bounded orientation degradation,
retained command-direction motion, and foot liftoff. If no candidate passes,
the lowest-error candidate is retained as experimental and that failure is
reported. Final test seeds are separate: 1009, 1013 and 1019.

## Final tests

The selected policy is compared with nominal GAC under the same frozen walker:

- Holding, sweep and infinity: nominal; mild at three test seeds; stress;
  1.5× velocity commands; and 1.5× trajectory speed with 1.25× amplitude.
- Setpoint tracking: 25 two-second intervals, scoring each interval's second
  half. The complete trial lasts 50 seconds.
- Pick/place: an end-effector pose path, without a grasped object.
- World tracking: a world-fixed reference plus sinusoidal hand motion while
  base position/yaw feedback commands G16. Scoring uses the actual desired and
  measured world transforms after each simulation step.
- Physical peg insertion: a wrist-attached 25 mm diameter, 100 mm long cylinder and a 35 mm bore
  made from 64 convex collision sectors, under nominal and mild conditions.

Most trials last 20 seconds and omit the first second from tracking metrics.
Survival includes the full trial. Samples after the first failure are excluded;
survival remains a separate reported quantity. Paired modes use the same seed
and scene, though GPU physics is not guaranteed to be bitwise repeatable.

The peg fixture's final wrist target is the known relaxed pose. A separate
fixture-free run generates a withdrawn arm initialization. The collision scene
then verifies that the entire peg front face starts outside the bore entrance
with at least 1 mm clearance. Insertion requires 25 mm tip depth, cylinder
clearance at both bore faces, and ten consecutive valid control ticks while
upright. Registration offsets are sampled within ±2 mm per world axis. A
failed initialization cannot count as successful insertion. The first failed
fixture/setup diagnostics are retained in `benchmark_smoke/`.

The first 80 mm tool was too short for this G1 asset: its wrist collision mesh
extends 41.5 mm along the tool axis, causing wrist-to-fixture contact at about
23.5 mm tip depth. The corrected tool is 100 mm long and the fixture is moved
20 mm outward, preserving the scored wrist targets and insertion criterion.
This gives 13.5 mm wrist clearance at the 30 mm target depth. Preparation targets
50 mm withdrawal before the scored trial to give margin under initial-pose
variation. Affected peg tests are rerun, and the earlier results are archived.
See [the geometry audit](../outputs/g16/completion/benchmark_smoke/peg_geometry_correction.json).

## Run and inspect

From the repository root, using the requested environment:

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python

# Run independently for each seed, in a fresh output directory.
$PY scripts/train_g16_residual.py --headless --profile mild --seed 42 \
  --num-envs 1024 --iterations 20000 --batch-size 2048 --buffer-steps 512 \
  --updates 4 --log-interval 250 --save-interval 5000 \
  --run-dir outputs/g16/completion/seed_42

# Wait for all three runs, select a checkpoint, evaluate, record, and package.
$PY scripts/finish_g16_study.py --output outputs/g16/completion

# Audit the exported policy, fully decode the videos, and generate the report.
$PY scripts/report_g16_study.py --directory outputs/g16/completion
```

The finish script resumes completed jobs when command and checkpoint identities
match. Each report retains its original source hash and source archive. Use
`--rerun JOB_NAME` to invalidate a job after changing its implementation. A
`STOP` file at the study root stops the runner between jobs; a `STOP` file in
an individual training directory requests that run's checkpointed stop.

Final artifacts are `REPORT.md`, `audit.json`, `selected.pt`, `arm_policy.ts`,
`policy_bundle.zip`, and three videos under `outputs/g16/completion/`.
The bundle includes the selected checkpoint, frozen G16, adapters and source
provenance. The arm export alone cannot control the whole robot.

There is no terrain, payload, hardware or original author-dataset validation
in this study. Numerical acceptance failures remain failures in the final
report; exhausting an iteration budget is not a convergence criterion.
