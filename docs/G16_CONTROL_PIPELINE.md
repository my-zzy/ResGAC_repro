# From commands to motion: frozen G16 plus arm residuals

This describes the adapted controller and the camera-like wrist demo. The
recording runs inference with the supplied G16 and the selected trained arm
actor. Neither network learns or changes weights during the video.

## The two command inputs

The evaluator supplies two independent commands every 20 ms:

1. **Walking:** `[vx, vy, yaw_rate]`. This demo requests `[0.3, 0, 0]`, in m/s,
   m/s and rad/s. These are velocity requests to G16, not forces applied to the base.
2. **Manipulation:** a desired position and rotation for each wrist, represented
   by a 4×4 SE(3) transform. This demo moves the right wrist and holds the left
   wrist near its settled pose.

Wrist commands use **H0**: its origin follows pelvis x/y at ground height, its
heading follows pelvis yaw, and its Z axis stays upright. Pelvis roll, pitch and
vertical bounce do not rotate or lift the command frame. A horizontal wrist +X
direction in H0 is therefore horizontal in the world. Position/yaw motion of
the walking robot still moves the command through the world.

The trajectory is generated in [evaluation.py](../resgac/tasks/evaluation.py),
and the loop is in [evaluate_g16_residual.py](../scripts/evaluate_g16_residual.py).

## Control flow

```mermaid
flowchart TD
    V[Walking velocity command] --> L[Frozen G16 policy]
    H[Left and right wrist pose commands] --> G[Geometric admittance controller]
    S[Measured robot state and kinematics] --> L
    S --> G
    S --> A[Trained arm residual policy]
    H --> A
    G --> A
    G --> U[Nominal arm targets plus residual corrections]
    A --> U
    L --> J[Merge 29 joint targets]
    U --> J
    W[Default waist yaw] --> J
    J --> P[Motor PD and physics: 200 Hz]
    P --> S
```

**Lower body — G16.** The frozen network reads angular velocity, gravity
direction, the velocity command, controlled joint positions/velocities, previous
actions and gait-clock features. Five history samples form its 265-dimensional
input. It returns targets for twelve leg joints and waist roll/pitch. Its original
mapping is preserved: `q_lower = default_lower + 0.5 * raw_G16_output`, with the
export's target clamp. The history and 0.7-second gait clock advance once per
control tick. See [g16.py](../resgac/controllers/g16.py).

**Upper body — GAC.** Forward kinematics and Jacobians give the current wrist
poses and motion. GAC compares them with the requested poses in H0, applies
geometric position/orientation feedback and damping, and uses a damped arm
Jacobian solve to obtain joint velocities. A posture term acts in the null space.
Integrating from the measured arm joints for 20 ms produces fourteen nominal
arm joint targets. See [gac.py](../resgac/controllers/gac.py) and
[tracking_env.py](../resgac/envs/tracking_env.py).

**Upper body — learned correction.** The arm actor receives wrist commands,
tracking errors, GAC targets, relative wrist motion, robot joint state, body
orientation/angular velocity, action history and gait phase. Its saved
normalization is applied before inference. The deterministic network returns
fourteen bounded corrections:

```text
q_arm_target = q_GAC + 0.25 * arm_actor(observation)
arm_actor output is in [-1, 1]; each correction is at most ±0.25 rad.
```

FastSAC was the training algorithm. During recording, the actor only runs
forward inference; the critic, replay buffer and optimizer do not control the
robot. See [fast_sac.py](../resgac/learning/fast_sac.py),
[observations.py](../resgac/tasks/observations.py), and
[g16_residual.py](../resgac/tasks/g16_residual.py).

**Joint target merge and motor response.** The fourteen G16 targets, fourteen arm
targets and fixed default waist-yaw target form the 29-joint command. The arm
actor cannot directly overwrite leg or waist targets. Motor PD controllers turn
position errors and joint velocities into torque, subject to motor limits.
Physics runs four 5 ms steps per 20 ms policy step, producing contacts, base
motion and updated joint measurements. See
[g16_residual_env.py](../resgac/envs/g16_residual_env.py),
[base_env.py](../resgac/envs/base_env.py), and [g16.py](../resgac/assets/g16.py).

The branches remain physically coupled: moving an arm changes balance; G16
reacts through its measured body state, and the arms react to body motion through
wrist tracking feedback. There is no planner here that automatically changes
walking commands to make an unreachable wrist target reachable.

## Camera-like right-wrist demonstration

The first ten seconds smoothly raise and reorient the right wrist from rest.
The following motion blends in over four seconds:

| Command | Value |
| --- | --- |
| Right wrist center in H0 | x = 0.28 m, y = −0.23 m, z = 0.96 m |
| Height change | ±0.06 m, 18-second cycle |
| Pan about upright Z | ±0.30 rad (17.2°), 24-second cycle |
| Pointing-axis pitch | ±0.035 rad (2.0°), 31-second cycle |
| Small x/y movements | ±0.02 m, 29-/31-second cycles |
| Left wrist | Hold its initial H0 pose |
| Walking request | 0.3 m/s forward |

The **red wrist X axis is the pointing direction**; green is Y and blue is Z.
The colored axes mark commanded poses, while the rendered robot shows actual
motion. The axes have no collision or rigid-body properties. The following
viewing camera and its heading-following option only affect the recorded view.
No camera image enters either policy, and no physical camera payload is modeled.

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python
$PY scripts/evaluate_g16_residual.py --headless \
  --checkpoint outputs/g16/completion/selected.pt \
  --trajectory camera_sweep --mode residual --num-envs 1 \
  --command .3 0 0 --profile nominal --seed 1009 --seconds 120 \
  --draw-command-axes --axis-length .12 --camera-distance 2.6 \
  --camera-follow-heading --video-dir outputs/g16/camera_trajectory \
  --output outputs/g16/camera_trajectory/report.json
```

This pose sequence goes beyond the small wrist offsets used in arm training.
Its measured performance belongs to this new demonstration, separately from
the completed benchmark study.

## Recorded result

The [120-second video](../outputs/g16/camera_trajectory/camera_sweep_residual.mp4)
completed without a fall or reset. All 3,000 frames decoded at 25 fps. After the
initial ten-second lift, the measured right wrist had:

| Measurement over 10–120 seconds | Result |
| --- | ---: |
| Mean absolute pointing-axis elevation from horizontal | 1.40° |
| 95th percentile absolute elevation | 2.76° |
| Maximum absolute elevation | 3.72° |
| Actual height above the flat ground | 0.889–1.019 m |
| Mean right-wrist position tracking error | 9.48 mm |
| Mean right-wrist orientation tracking error | 1.74° |

The target height was 0.90–1.02 m, with smooth ±17.2° yaw panning. The
heading-following viewing camera keeps the right wrist in view as the robot
walks. Sampled frames at 15, 60 and 120 seconds were visually inspected. The
selected arm checkpoint SHA-256 remained unchanged; no training was performed.

The [evaluation report](../outputs/g16/camera_trajectory/report.json),
[video and transform audit](../outputs/g16/camera_trajectory/audit.json), and
[saved command](../outputs/g16/camera_trajectory/command.json) contain the run
details. The CPU test suite passed all 56 tests; changed Python sources passed
Ruff checks.

## Four directions, start/stop, orientation and wrist camera

`--command-sequence directions` replaces the constant base command with this
120-second sequence. Directions are relative to the robot's current body frame.
Each moving interval uses 1.5-second smooth acceleration and deceleration ramps.

| Time (s) | Requested base motion |
| --- | --- |
| 0–10 | Stand while raising the right wrist |
| 10–22 | Forward, peak +0.25 m/s |
| 22–28 | Stop |
| 28–40 | Backward, peak −0.25 m/s |
| 40–46 | Stop |
| 46–58 | Left, peak +0.25 m/s lateral |
| 58–64 | Stop |
| 64–76 | Right, peak −0.25 m/s lateral |
| 76–82 | Stop |
| 82–94 | Turn left, peak +0.25 rad/s |
| 94–100 | Stop |
| 100–112 | Turn right, peak −0.25 rad/s |
| 112–120 | Final stop |

The right wrist continues the level height/pan trajectory described above,
including wrist orientation changes. Body turns additionally rotate H0 and its
wrist commands through the world. A zero velocity command requests standing;
measured settling and any remaining drift are recorded rather than forcibly
freezing the robot.

`--wrist-camera` adds a second rendered camera and records both views from the
same simulation tick. Its pose follows the **actual right wrist** with a fixed
offset of 12 cm along wrist X and 3 cm along wrist Z, placing the viewpoint just
ahead of the hand. It looks along actual wrist +X with actual wrist +Z as up.
The USD camera convention is converted explicitly: camera −Z is wrist +X,
camera +Y is wrist +Z, and camera +X is wrist −Y. This view includes actual
tracking error, vibration and roll; no image stabilization is applied. There is
no physical camera payload and these images are not policy inputs.

The visual scene contains a half-metre floor grid and checkerboard landmarks
at x/y = ±6 m: +X red, −X blue, +Y green and −Y gold. These have no collision or
rigid-body properties and only make camera translation and rotation visible.
The command frame arrows likewise remain visualization only.

```bash
PY=/home/user/agile_ws/agile/.venv/bin/python
$PY scripts/evaluate_g16_residual.py --headless \
  --checkpoint outputs/g16/completion/selected.pt \
  --trajectory camera_sweep --mode residual --num-envs 1 \
  --command 0 0 0 --command-sequence directions \
  --profile nominal --seed 1009 --seconds 120 \
  --draw-command-axes --axis-length .12 --camera-distance 2.6 \
  --camera-follow-heading --wrist-camera \
  --video-dir outputs/g16/directional_wrist \
  --output outputs/g16/directional_wrist/report.json
```

This produces an external-view video, a separate wrist-view video and a
synchronized split-screen video. The pose trace includes the actual camera
transform, both wrist transforms and the time-varying velocity command.

The recorded run completed all 120 seconds without a fall or reset:

- [Synchronized external + wrist view](../outputs/g16/directional_wrist/camera_sweep_residual_combined.mp4)
- [Right-wrist camera only](../outputs/g16/directional_wrist/camera_sweep_residual_wrist.mp4)
- [External camera only](../outputs/g16/directional_wrist/camera_sweep_residual.mp4)
- [Per-phase measurements and video/camera audit](../outputs/g16/directional_wrist/audit.json)

Each video contains 3,000 fully decoded frames at 25 fps. All four translation
directions and both turn directions were confirmed from measured motion. Mean
body-frame velocities during the constant-command portions were +0.213 m/s
forward, −0.253 m/s backward, +0.229 m/s left and −0.175 m/s right. The two turns
changed heading by +148.4° and −142.9°, including their acceleration/deceleration
intervals. During the settled portions of each pause, the magnitude of the mean
planar velocity was below 0.7 mm/s. This does not imply zero instantaneous sway.

Tracking is imperfect: backward walking also produced +0.064 m/s mean lateral
velocity and approximately −23.7° net heading drift over that entire segment,
despite a zero yaw-rate request. These are measured policy behaviors retained
in the videos; no base-pose correction or teleportation is applied.

After the initial lift, the actual wrist's absolute pointing-axis elevation
averaged 1.41° and peaked at 3.95°. Its height ranged from 0.897 to 1.018 m, with
9.64 mm mean position error and 1.95° mean orientation error. Every recorded
camera transform matched the fixed offset from the actual wrist, and its
optical axis matched actual wrist +X. The checkpoint is unchanged. The existing
56 CPU tests and the modified-source Ruff checks passed.
