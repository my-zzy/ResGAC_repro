# ResGAC reproduction on Isaac Lab

Independent, simulation-first implementation of *Precise SE(3) End-Effector
Tracking in Whole-Body Humanoid Control*, on the 29-DoF Unitree G1. It shares the
requested Python interpreter with AGILE, but does not import or modify AGILE source.

The complete pipeline is implemented: geometric admittance control, residual
whole-body tracking, asymmetric distributional FastSAC, six curriculum stages,
E2E and decoupled baselines, separate P/H0 policies, evaluation, and export.
**A working pipeline is not a reproduced paper result.** Short validation policies
are not trained balance controllers. Original trajectory recordings, calibrated
tool transforms, and SONIC checkpoints are unavailable here. See the explicit
[method assumptions and differences](docs/REPRODUCTION.md).

The separate **frozen G16 + learned arm-residual study is complete**: three seeds,
20,000 iterations each, 324/324 final trials survived, and 26/27 benchmark cases
passed. See the [final report and videos](outputs/g16/completion/REPORT.md) and
[study protocol](docs/G16_COMPLETION.md) for the remaining orientation-tracking
limit and the distinction from an exact paper reproduction.

The corrected whole-body lineage has completed Stage C35k and two Stage D50k
continuations. See the [stage progress, checkpoint names and training settings](docs/STAGE_PROGRESS_AND_CHECKPOINTS.md)
for its ancestry, current results and the separate historical/G16 experiments.

The follow-up [frozen-D25k sampling study](docs/STAGE_D_REFINEMENT.md) is complete: two 10k continuations, 162/162 surviving nominal trials. **Original D25k remains the selected Stage E starting checkpoint**; the new policies did not improve worst sidestep heading. See [the audited selection](outputs/stage_d_refinement/SELECTION_REPORT.md). The subsequent [10k Stage E pilot](docs/STAGE_E_PILOT.md) is complete: 72/72 fresh trials survived, but every checkpoint failed promotion. **The full E60k continuation is now complete:** 360/360 additional trials survived, but no E checkpoint passed all diagnostic gates. **D25k remains the working policy.** [Full E history](outputs/stage_e_60k/FULL_HISTORY.md). See [the continuation protocol](docs/STAGE_E_60K.md) and [final progress record](outputs/stage_e_60k/REPORT.md). See [the E evaluation](outputs/stage_e_pilot/EVALUATION_REPORT.md) and [diagnosis](outputs/stage_e_pilot/DIAGNOSIS.md).

The **fresh paper-setting A→F retry is complete** (2026-12-02): 210k iterations in 6 h 47 min, with 4,096 environments, batch 8,192, baseline curriculum/rewards, and corrected foot/action measurements. It started from scratch, independently of the adapted E study. Final F60k survives 18/18 nominal trials but retains substantial sidestep heading drift (119.41°) and undertracks lateral/turn commands. Existing adapted D25k remains selected. [Protocol and endpoint checkpoints](docs/PAPER_SETTING_RETRY.md) · [final evaluation and videos](outputs/paper_setting_retry/EVALUATION_REPORT.md).

## Environment

Run from this repository's root:

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python
$PY scripts/smoke_test.py --check-only
$PY -m pytest -q
```

Python 3.12, Isaac Lab 3.0.0b2, Isaac Sim 6.0.0.1, PyTorch 2.11.0+cu128,
Gymnasium 1.2.0. PhysX runs at 200 Hz; control runs at 50 Hz. GPU runs were checked
on an RTX 5090 with 32 GB VRAM. Simulation requires the GPU host; a sandbox
without NVIDIA devices cannot run CUDA physics. No installation into the shared
environment is required. `pyproject.toml` defines a separate `resgac-repro` distribution.

## Validate the complete pipeline

```bash
$PY scripts/generate_workspace.py --headless --output outputs/workspace.pt
$PY scripts/smoke_test.py --headless --num-envs 32 --steps 200
$PY scripts/validate_kinematics.py --headless --output outputs/kinematics.json
$PY scripts/validate_gac.py --headless
$PY scripts/validate_tracking.py --headless --num-envs 32 --steps 300
$PY scripts/run_experiments.py --output outputs/validation
```

The final command runs small A–F training jobs for ResGAC-P, ResGAC-H0, E2E-P,
E2E-H0, and GAC+decoupled-P, evaluates applicable tasks, and aggregates JSON/CSV
results and a plot when valid tracking samples exist. These short runs check
integration, not convergence. Use a new output directory or `--resume`.

The generated workspace uses seeded FK samples from the actual robot, with
joint-limit-feasible endpoints. Interpolated task-space paths are not certified
collision free. Default wrist poses also position the evaluation peg fixture.

## Train

See [the A–F training stages](docs/TRAINING_STAGES.md) for each stage's purpose,
command ranges, budgets, advancement rules, and the initial run's locomotion
failure. Walking is introduced in Stage C and continues through D–F. The
[Stage C investigation](outputs/stage_c_investigation/REPORT.md) documents the
foot-height correction and controlled retraining results.

Full published-budget ResGAC-H0 training, with 4096 environments:

```bash
$PY scripts/train.py --headless --workspace outputs/workspace.pt \
  --run-dir outputs/resgac_h0
```

Defaults: 8192 replay samples per update, eight updates per control step,
mirrored augmentation, bf16, and `torch.compile`. First-use compilation adds
startup time. Replay occupies about 13.5 GiB; simulator and network allocations
are additional. The nominal A–F budget is 210,000 control iterations. The paper's
16-hour L40S timing is not a timing guarantee for this port.

New runs use per-joint non-arm action bounds and measure foot height at the
G1 contact point, 0.037 m below the ankle origin. Resume inherits these settings
from the checkpoint; legacy checkpoints retain their original behavior.

```bash
# Small six-stage integration run
$PY scripts/train.py --headless --num-envs 32 --batch-size 128 \
  --buffer-steps 32 --updates 2 --iterations-per-stage 20 --no-compile \
  --run-dir outputs/quick_check

# Continue learning after interruption (simulator and replay restart)
$PY scripts/train.py --headless --run-dir outputs/resgac_h0 \
  --resume outputs/resgac_h0/latest.pt

# Full matrix, with independently trained policies and three seeds
$PY scripts/run_experiments.py --full --seeds 42 43 44 \
  --output outputs/full_matrix
```

`--method e2e|decoupled` selects baselines; `--frame P|H|H0` selects the
manipulation representation. P and H0 require separate policies. Batch size
must be divisible by environment count. Budget overrides are recorded.

Runs write `config.json`, `metrics.jsonl`, `status.json`, atomic `latest.pt`,
stage checkpoints, and `policy.ts` (deterministic actor plus normalization).
Ctrl-C/SIGTERM saves progress. Creating `<run-dir>/STOP` requests a checkpointed
stop at the next iteration; remove it before resuming. The experiment runner
also checks `<output>/STOP` between jobs. Resume is learning continuation,
not bit-exact simulator/replay restoration.

## Evaluate

The supplied pretrained G16 can also be evaluated with held arms, nominal GAC,
or a separately trained arm-residual policy. See [the frozen G16 guide](docs/G16_WALKER.md)
for the dedicated training/evaluation commands, control interface, and provenance.
The [G16 completion study](docs/G16_COMPLETION.md) defines the three-seed
robustness training, checkpoint selection, remaining benchmarks and videos.

```bash
$PY scripts/evaluate.py --headless --checkpoint outputs/resgac_p/latest.pt \
  --suite tracking --workspace outputs/workspace.pt \
  --output outputs/resgac_p/evaluation_tracking.json --save-traces
$PY scripts/evaluate.py --headless --checkpoint outputs/resgac_h0/latest.pt \
  --suite world --workspace outputs/workspace.pt \
  --output outputs/resgac_h0/evaluation_world.json --save-traces
$PY scripts/evaluate.py --headless --checkpoint outputs/resgac_p/latest.pt \
  --suite peg --num-envs 20 --workspace outputs/workspace.pt \
  --output outputs/resgac_p/evaluation_peg.json --save-traces
$PY scripts/report_results.py outputs
```

Suites: `tracking` (sweep, 25 setpoints, infinity, pick/place poses), `holding`
(world roll/pitch/heave and transmission), `world` (SE(2) locomotion wrapper and
world-referenced EEF motion), and `peg` (25 mm wrist-attached collision cylinder
and 35 mm bore). Reports use Euclidean position error in mm and geodesic SO(3)
error in degrees, and always include survival. Missing valid samples produce
`null`, never a fabricated zero error. Setpoint summaries use the second second
of each two-second interval; other suites omit the first second.

Record a single deterministic trial with a fixed camera and live command/error
overlays (MP4, 25 fps, real-time playback):

```bash
$PY scripts/evaluate.py --headless --enable_cameras --num-envs 1 \
  --checkpoint outputs/full_training/resgac_h0_seed42/latest.pt \
  --workspace outputs/full_training/workspace.pt --suite holding \
  --video-dir outputs/videos/final_policy \
  --output outputs/videos/final_policy/holding_report.json
```

Use `--suite world` and a different report filename for the world-frame video.
The final-policy videos are fresh single-trial rollouts, separate from the saved
20-trial aggregate evaluations. Recording requires `imageio`, `imageio-ffmpeg`,
and Pillow, already present in the shared interpreter.

The world reference compensator is disabled unless fitted gains are supplied
with `--compensation-frequency` and `--compensation-damping`; these gains were not
published. Peg registration noise defaults to ±2 mm per world axis and can be
changed with `--registration-noise-mm`. No SONIC comparison is claimed.

## Contracts and verification

- Named action order: 12 legs, 3 waist, left arm 7, right arm 7; native simulator
  order is resolved by name. Quaternions are xyzw.
- ResGAC arms: `q_target = q_GAC + 0.75 * clip(a_arm, -1, 1)`.
  Other joints: `q_default + 0.25 * a`. Zero residual exactly recovers GAC.
- Actor/critic inputs: 198/219 for ResGAC; 172/181 for E2E. The decoupled actor
  controls only 15 non-arm joints. Actor inputs exclude base linear velocity.
- Geometry, moving reference frames, root-COM Jacobian conversion, and tool
  support are described in [KINEMATICS.md](docs/KINEMATICS.md).
- Tests cover actual G1 finite differences and mirrored FK/Jacobians, GAC,
  action scaling, observations, rewards, curriculum, terminal replay, C51,
  learning updates, checkpoint reload, and export.
- The nominal-arm physics test holds the base/non-arm pose and disables gravity.
  It checks GAC convergence separately from balance, not whole-body performance.

## Layout and provenance

```text
resgac/assets, actuators/   Independent G1 and actuator configuration
resgac/controllers/        SE(3), frames, Jacobians, geometric controller
resgac/tasks/              Commands, curriculum, observations, symmetry, rewards, metrics
resgac/envs/               Diagnostic, tracking, and physical peg environments
resgac/learning/           FastSAC networks, replay, learning state, export
scripts/                  Generation, validation, training, evaluation, experiment matrix
tests/                    Simulator-independent regression tests
docs/                     Contracts and reproduction assumptions
third_party/              Licenses and source hashes
outputs/                  Ignored datasets, checkpoints, logs, and reports
```

The AGILE extraction is recorded in `third_party/agile_sources.json`, with its
original Apache-2.0 license. FastSAC conventions were adapted from
[Holosoma](https://github.com/amazon-far/holosoma); upstream revision, source hashes,
and license are retained in `third_party/`. Neither package is imported at runtime.
Method references: local `ResGAC.pdf` and the
[public supplement](https://github.com/ResGAC/ResGAC-website/blob/main/details.html).
