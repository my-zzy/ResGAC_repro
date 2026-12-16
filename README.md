# ResGAC on Unitree G1 in Isaac Lab

This repository implements [*Precise SE(3) End-Effector Tracking in Whole-Body
Humanoid Control*](ResGAC.pdf) for the 29-DoF Unitree G1. The robot learns to
walk and turn while tracking a position and orientation target for each wrist.
A geometric admittance controller (GAC) sets the nominal arm targets. A learned
policy corrects those targets and controls the legs and waist.

[Demo](#demo) · [Quick start](#quick-start) · [Train](#train) · [Evaluate](#evaluate) · [Record video](#record-video) · [Results](#results) · [Implementation](#implementation)

## Demo

[![A G1 films a dancing G1. The studio view on the left follows both robots, and the right panel shows the photographer’s wrist camera.](docs/media/g1-orbit-preview.gif)](docs/media/g1-orbit.mp4)

**[Full video · 1:15.76 · 720p MP4](docs/media/g1-orbit.mp4)** · [Recording instructions](#record-video)

The **ResGAC F60k** photographer circles the **ScaleBFM** dancer once, moves
closer, then backs away. An outer controller adjusts the turn command to keep
the dancer in frame. In tests without that correction, **D25k** held its heading
better during sidesteps and remains the [selected whole-body policy](#results).

## Quick start

Run the commands from the repository root in a Python 3.12 environment. The
[project configuration](pyproject.toml) pins Isaac Lab 3.0.0b2, Isaac Sim 6.0.0.1,
PyTorch 2.11.0 and Gymnasium 1.2.0. The training host uses the CUDA 12.8 build of
PyTorch and an RTX 5090 with 32 GB of VRAM.

**1. Check the environment.** Activate your environment and use `PY=python`, or
set `PY=/home/user/agile_ws/agile/.venv/bin/python` on the training host.
Run the examples in the same shell. These checks do not launch Isaac Sim.

```bash
PY=python
"$PY" scripts/smoke_test.py --check-only
"$PY" -m pytest -q
```

**2. Check the robot and generate wrist targets.** These commands require an
NVIDIA GPU with CUDA. The smoke test checks contacts, joint ordering and resets.
The workspace stores reachable wrist poses sampled from G1 forward kinematics.
The paths between poses can still intersect the robot.

```bash
"$PY" scripts/smoke_test.py --headless --num-envs 32 --steps 200
"$PY" scripts/generate_workspace.py --headless --output outputs/workspace.pt
```

**3. Try all six stages in a short run.** This runs 20 iterations per stage to
check training and export. The resulting policy is too early in training to
assess balance or walking.

```bash
"$PY" scripts/train.py --headless --workspace outputs/workspace.pt \
  --num-envs 32 --batch-size 128 --buffer-steps 32 --updates 2 \
  --iterations-per-stage 20 --no-compile --run-dir outputs/quick_check
```

Check `outputs/quick_check/status.json` for `completed`. The run also writes
`latest.pt` and the exported actor `policy.ts`. Git excludes `outputs/`, so a
fresh clone needs locally generated or separately supplied checkpoints and workspaces.

<details>
<summary>Additional checks: kinematics, arm control and baseline comparisons</summary>

```bash
"$PY" scripts/validate_kinematics.py --headless --output outputs/kinematics.json
"$PY" scripts/validate_gac.py --headless
"$PY" scripts/validate_tracking.py --headless --num-envs 32 --steps 300
"$PY" scripts/run_experiments.py --output outputs/validation
```

The GAC test isolates arm convergence by holding the base and other joints fixed
with gravity disabled. The experiment runner trains and evaluates short runs of
ResGAC-P, ResGAC-H0, E2E-P, E2E-H0 and GAC+decoupled-P. It writes JSON and CSV
summaries and a plot when valid tracking samples exist. Use a new output directory
or add `--resume` to continue an interrupted experiment.

</details>

## Train

The default run trains a whole-body ResGAC policy in **H0**. A fixed wrist target
in H0 follows the robot's horizontal position and heading while staying at a
constant height above the ground. The [frame definitions](docs/KINEMATICS.md)
explain how P, H and H0 differ. Each frame needs its own policy.

```bash
"$PY" scripts/train.py --headless --workspace outputs/workspace.pt \
  --frame H0 --run-dir outputs/resgac_h0
```

| Stage | What the robot practices | Maximum iterations |
| --- | --- | ---: |
| A | Stand with fixed wrist targets | 10,000 |
| B | Reach while standing | 10,000 |
| C | Walk and turn with fixed wrist targets | 20,000 |
| D | Walk while tracking moving wrist targets | 50,000 |
| E | Improve wrist precision and smoothness during locomotion | 60,000 |
| F | Continue under the final task settings | 60,000 |

The [curriculum](docs/TRAINING_STAGES.md#stage-overview) allows up to **210,000
iterations**. One iteration advances all 4,096 environments by one control step.
After warmup, each step triggers eight updates with 8,192 replay samples per
update before mirroring. Replay alone uses about 13.5 GiB of VRAM. The first
launch also takes time to compile the networks.

The trainer defaults to `--optimizer-beta2 0.999`. The [fresh A–F study](docs/PAPER_SETTING_RETRY.md)
used `--optimizer-beta2 0.95` with the published budget and baseline rewards.
The paper did not specify this optimizer setting.

### Save and resume

Each run directory contains `config.json`, `metrics.jsonl`, `status.json`,
`latest.pt`, stage checkpoints such as `stage_C.pt`, and `policy.ts` with the
deterministic actor and observation normalization.

Press Ctrl+C or create `<run-dir>/STOP` to request a checkpointed stop. Remove
`STOP` before resuming. The trainer restores the network, optimizer and
normalization state, then restarts the simulator and replay buffer.

```bash
"$PY" scripts/train.py --headless --workspace outputs/workspace.pt \
  --run-dir outputs/resgac_h0 --resume outputs/resgac_h0/latest.pt
```

<details>
<summary>Train a P policy, change the baseline or run the full comparison</summary>

Use `--frame P` for the tracking and peg examples below. To switch methods, use
`--method e2e` or `--method decoupled`. When changing the batch size, keep it
divisible by the number of environments.

```bash
# Train one pelvis-frame policy.
"$PY" scripts/train.py --headless --workspace outputs/workspace.pt \
  --frame P --run-dir outputs/resgac_p

# Train all five default variants independently with three seeds each.
"$PY" scripts/run_experiments.py --full --seeds 42 43 44 \
  --output outputs/full_matrix
```

The experiment runner checks `<output>/STOP` between jobs. New training runs use
per-joint action bounds for the legs and waist, and measure the foot contact
point 37 mm below the ankle. Resuming preserves the checkpoint's settings.

</details>

## Evaluate

Use a trained checkpoint and its workspace. The table shows the frame choices
used by the [experiment runner](scripts/run_experiments.py).

| Suite | Policy frame | What it measures |
| --- | --- | --- |
| `world` | H0 | Wrist tracking in world coordinates while a controller commands walking and turning |
| `holding` | P or H0 | How much body roll, pitch and vertical motion reach the wrists |
| `tracking` | P | Wrist errors during a sweep, 25 setpoints, a figure eight and pick-and-place poses |
| `peg` | P | Insertion of a 25 mm wrist-mounted cylinder into a 35 mm bore |

Run the world benchmark with the H0 policy trained above. The evaluator uses 20
environments by default. `--save-traces` keeps the trajectories for analysis.

```bash
"$PY" scripts/evaluate.py --headless --checkpoint outputs/resgac_h0/latest.pt \
  --suite world --workspace outputs/workspace.pt \
  --output outputs/resgac_h0/evaluation_world.json --save-traces
"$PY" scripts/report_results.py outputs/resgac_h0
```

Read **survival** alongside mean position error (mm) and orientation error
(degrees). The evaluator skips the first second of each trial. For setpoints,
it scores only the last second of each two-second hold. A `null` error means
there were no valid samples. The report script aggregates completed
`evaluation_*.json` files into `results.json` and `results.csv`.

<details>
<summary>Run tracking and peg benchmarks with a trained P policy</summary>

```bash
"$PY" scripts/evaluate.py --headless --checkpoint outputs/resgac_p/latest.pt \
  --suite tracking --workspace outputs/workspace.pt \
  --output outputs/resgac_p/evaluation_tracking.json --save-traces
"$PY" scripts/evaluate.py --headless --checkpoint outputs/resgac_p/latest.pt \
  --suite peg --num-envs 20 --workspace outputs/workspace.pt \
  --output outputs/resgac_p/evaluation_peg.json --save-traces
"$PY" scripts/report_results.py outputs/resgac_p
```

Peg registration noise defaults to ±2 mm per world axis. Change it with
`--registration-noise-mm`. The workspace's default wrist poses locate the fixture.

</details>

## Record video

Record one deterministic trial with a fixed camera, command and error overlays,
and 25 fps MP4 output. Recording requires `imageio`, `imageio-ffmpeg` and Pillow.

```bash
"$PY" scripts/evaluate.py --headless --enable_cameras --num-envs 1 \
  --checkpoint outputs/resgac_h0/latest.pt --workspace outputs/workspace.pt \
  --suite holding --video-dir outputs/videos/final_policy \
  --output outputs/videos/final_policy/holding_report.json
```

Use `--suite world` and a new report filename for a world-frame recording. A video
shows one fresh trial, so its trajectory can differ from the aggregate evaluation.

**Recreate the [dance demo](#demo).** The [filming scripts](scripts/dance_film/)
synchronize the dancer's MuJoCo rollout with the photographer's Isaac Lab rollout
and render them together. If you have the separate `output/` bundle, follow
`output/README.md` to replay the take or record a new one.

## Results

**D25k remains the selected whole-body policy.** It drifted less during sidesteps
and tracked moving wrists more accurately than E60k or F60k. F60k tracked speed
commands better than D25k, but still moved too slowly sideways and during turns.

| Checkpoint | Trials survived | Worst sidestep yaw drift | Held wrist error | Moving wrist error |
| --- | ---: | ---: | ---: | ---: |
| **[D25k](docs/STAGE_D_REFINEMENT.md)** · selected | 18/18 | **24.79°** | 3.94 mm | **4.72 mm** |
| [E60k](docs/STAGE_E_60K.md) · continued from D25k | 18/18 | 156.35° | 2.96 mm | 11.76 mm |
| [F60k](docs/PAPER_SETTING_RETRY.md) · trained from scratch through A–F | 18/18 | 119.41° | **2.52 mm** | 8.55 mm |

Each checkpoint faced nine 60-second commands with held wrists and again with
moving wrists. Yaw drift is the largest unintended heading change during a left
or right sidestep with zero commanded turn rate. Wrist columns show mean position
errors. The suffix counts iterations **within the stage**: D25k means 25,000
iterations of Stage D.

**Where to find D25k.** The two [Stage D runs](docs/STAGE_D_COMPARISON.md)
started from the same corrected C35k policy. The selected checkpoint is
`outputs/stage_d_comparison/original/checkpoint_D_25000.pt`. None of the 24
checkpoints from the [Stage E pilot](docs/STAGE_E_PILOT.md) and continuation met
all selection criteria. The independent F60k run took 6 h 47 min for all 210,000
iterations and diagnostics.

The [checkpoint guide](docs/STAGE_PROGRESS_AND_CHECKPOINTS.md) lists exact paths,
training settings and parent checkpoints. Links there under `outputs/` refer to
local artifacts, including reports and videos.

### Separate experiment: frozen G16 walker

With [G16](docs/G16_WALKER.md) handling locomotion, only the arm corrections
were trained, for 20,000 iterations per seed across three seeds. The selected
policy survived **324/324 trials** and passed **26/27 benchmark cases**. It missed
the orientation target on a faster, larger figure eight. See the
[control pipeline](docs/G16_CONTROL_PIPELINE.md) and [study results](docs/G16_COMPLETION.md).

## Implementation

PhysX runs at **200 Hz** and the policy at **50 Hz**. The learner uses asymmetric
distributional FastSAC with mirrored samples, bf16 and `torch.compile`.

| Directory | Contents |
| --- | --- |
| [Assets](resgac/assets/) and [actuators](resgac/actuators/) | G1 joints, gains and actuator configuration |
| [Controllers](resgac/controllers/) | SE(3) transforms, reference frames, Jacobians and GAC |
| [Tasks](resgac/tasks/) | Commands, stages, observations, rewards, symmetry and metrics |
| [Environments](resgac/envs/) | Robot diagnostics, tracking and physical peg insertion |
| [Learning](resgac/learning/) | FastSAC, replay, checkpoints and export |
| [Scripts](scripts/) and [tests](tests/) | Training, evaluation, recording and regression checks |

<details>
<summary>Action order, policy inputs and evaluation conventions</summary>

- Actions follow joint names in this order: 12 leg, 3 waist, 7 left arm and 7 right arm. Simulator quaternions use `(x, y, z, w)`.
- ResGAC arm targets are `q_GAC + 0.75 * clip(a_arm, -1, 1)`. Zero residual recovers GAC. Legs and waist use `q_default + 0.25 * a` after applying action bounds.
- Actor/critic input sizes are 198/219 for ResGAC and 172/181 for E2E. Actors exclude base linear velocity. The decoupled actor controls only the 15 leg and waist joints.
- Position error is Euclidean distance. Orientation error is the geodesic angle on SO(3). World-reference compensation is off by default. Set `--compensation-frequency` and `--compensation-damping` with fitted gains to enable it.

</details>

### Reproduction scope and sources

This is an independent simulation implementation. The original trajectories,
calibrated tool transforms and SONIC checkpoints were unavailable. The results
above do not establish parity with the paper's hardware benchmarks. See the
[assumptions and differences](docs/REPRODUCTION.md) and the authors'
[public supplement](https://github.com/ResGAC/ResGAC-website/blob/main/details.html).

The repository includes [G1 configuration adapted from AGILE](third_party/agile_sources.json)
and FastSAC conventions from [Holosoma](https://github.com/amazon-far/holosoma).
Neither package is imported at runtime. [Third-party records](third_party/)
include source hashes and licenses.
