# Kinematics contract (step 2)

These components implement the relative kinematics in ResGAC Equations 8-12
and the reference-frame construction in Equations 23-25. The geometric
feedback term in Equation 14 is provided for invariance checks and reuse by
the next stage. There is no GAC velocity integration or residual policy yet.

## Usage

After creating and resetting `G1BaseEnv`:

```python
world = env.kinematics.capture()
relative = world.in_frame("H0")  # "P", "H", or "H0"

relative.eef_pose_r       # (N, 2, 4, 4)
relative.body_jacobian    # (N, 2, 6, 35)
relative.arm_jacobian     # (N, 2, 6, 7)
relative.body_twist       # (N, 2, 6), full simulation velocity
relative.actor_body_twist # (N, 2, 6), base linear velocity set to zero
```

Take one snapshot per control step and reuse it. The adapter does not cache a
snapshot across steps or resets. Arm axis 0 is left, axis 1 is right. The full
Jacobian includes the waist, base, and both arms; each arm-restricted Jacobian
contains only that arm's seven joints, ordered as in `assets/joints.py`.
The full Jacobian is used for velocity computation, not just its arm columns.

## Coordinates and units

- Transforms `g_AB` map coordinates in frame B into frame A.
- Quaternions use `(x, y, z, w)`.
- Six-vectors use `[linear_x, linear_y, linear_z, angular_x, angular_y, angular_z]`.
- Positions are meters; angles are radians.
- Six-dimensional rotations concatenate the first and second matrix columns.
- Pose error is `inverse(g_RD) @ g_RE`, expressed in the desired EEF frame.
- Generalized velocity is `[v_root_link_world, omega_root_world, joint_vel_native]`.
- Full Jacobian columns follow that same order: six base columns, then the
  simulator's native joint order. They are **not** in policy action order.

## The PhysX root COM distinction

In the installed PhysX backend, `body_link_jacobian_w` has link-origin rows,
but its six base columns still correspond to native root-COM generalized
velocity. Converting the row reference point does not change the column
coordinates. A direct probe of the G1 showed the root COM 0.07603 m below
the root link origin and a nonzero linear/angular cross block in its Jacobian.

The adapter explicitly converts columns using

```text
r = p_root_COM - p_root_link, in world axes
v_root_COM = v_root_link + omega x r
J_link_coordinates[:, angular_base] = J_native[:, angular_base]
                                         - J_native[:, linear_base] @ skew(r)
```

The resulting pelvis Jacobian is `[I_6 | 0]`, and the public generalized
velocity can safely use `root_link_vel_w`. This also defines precisely which
base linear velocity is omitted from the actor-side twist.

## Moving references

| Frame | Origin | Rotation |
|---|---|---|
| P | Pelvis link origin | Full pelvis rotation |
| H | Pelvis link origin | Yaw of the pelvis forward axis |
| H0 | Pelvis x/y and static ground height | Same yaw as H |

Heading derivatives include roll/pitch coupling from Equation 24. Substituting
the pelvis world-z angular velocity for heading rate is only generally correct
when the pelvis is level. The forward-axis vertical singularity raises an
explicit error rather than returning an arbitrary heading. H0 assumes a
stationary flat ground height, not a moving or sloped support surface.

Reference velocity is shifted from the reference origin to the EEF origin
before subtraction. Both linear and angular relative rows are then rotated
into the current EEF frame. Removing roll/pitch/heave from the *reference*
does not eliminate their physical effect on the hand.

The geometric feedback is invariant to a common left coordinate transform
applied to both poses. This is different from switching between P, H, and H0,
which deliberately changes the manipulation reference and its motion.

## Tool frames

The default EEF frames are `left_wrist_yaw_link` and `right_wrist_yaw_link`.
These are explicit simulation defaults; the paper's physical tool calibration
is not available in the repository.

To attach virtual tools, construct `IsaacLabKinematics(robot,
tool_transforms=tools)` where `tools` has shape `(2, 4, 4)` and maps tool
coordinates into each wrist frame. Both pose and Jacobian reference point
are shifted; tool rotation also affects body-frame quantities. The GPU
validation uses nonzero translations and rotations for both tools.

## Validation

Run CPU identities/edge cases and the simulation test:

```bash
/home/user/agile_ws/agile/.venv/bin/python -m pytest -q
/home/user/agile_ws/agile/.venv/bin/python scripts/validate_kinematics.py \
  --num-envs 8 --headless --output outputs/kinematics.json
```

The simulation test perturbs every base and joint coordinate in both
directions. It compares analytic Jacobians to central differences of simulated
EEF poses in each reference frame. Eight different robot poses include tilted
pelvis orientations and varied arm/waist configurations. It separately compares
Jacobian velocities against simulator-reported velocities after physics steps,
checks actor-side omission of base linear velocity, and checks left invariance.

The finite-difference epsilon is 0.002 m for base translations and 0.002 rad
for rotations/joints. The acceptance tolerance is 0.004 absolute plus 1% relative
per Jacobian entry. This accounts for finite differences of float32 PhysX
positions at 20 m environment spacing; it is not a hand-tracking error threshold.

The first successful eight-pose run on 2026-11-20 produced maximum linear
Jacobian discrepancies of 0.00164 (P) and 0.00175 (H/H0) m per coordinate unit,
and angular discrepancies below 0.000141 rad per coordinate unit. Measured
velocity discrepancies were below 1.8e-7. The JSON report includes the full
per-column errors, tolerances, runtime, and source hashes. Twenty-five CPU
tests passed, including zero/pi rotations, heading wrap/singularity, reference
Jacobians, dual-arm broadcasting, and feedback invariance.
