# Reproduction scope and decisions

The full simulation pipeline is implemented. This does not assert numerical
reproduction of hardware results. Validation checkpoints exercise the code;
training budgets and evaluation reports determine what performance can be claimed.

The [training stages guide](TRAINING_STAGES.md) explains stages A–F, where walking
is introduced, how the trainer advances, and why completing the current run did
not establish successful locomotion.

The [Stage C investigation](../outputs/stage_c_investigation/REPORT.md) records
controlled retries and a concrete foot-height measurement mismatch: the port
used the ankle-link origin while upstream G1 measures a contact point 37 mm
below it. New training runs use the corrected action range and foot point;
resumed runs inherit their checkpoint's contract. The completed paired retry
recovers forward/backward walking and turning; lateral speeds remain too low
to pass the full Stage C gate. Matching reward coefficients alone does not
establish matching measurements.

A separate [frozen G16 locomotion variant](G16_WALKER.md) imports the user-supplied
walking policy and evaluates it with held arms, nominal GAC, or a separately
trained 14-action arm residual. It preserves that policy's observation histories,
action mapping, and actuator configuration. Its dedicated trainer and paired
evaluations bypass learning locomotion, with the deviations and acceptance
checks documented in the linked guide.

## Implemented method

The floating-base, 29-joint G1 uses the installed NVIDIA asset and BeyondMimic
gains copied from AGILE. PhysX runs at 200 Hz with 50 Hz control, eight position
and four velocity solver iterations, self collision, and 1000-step episodes.
Robot contact materials are randomized and multiplied by the shared plane's unit
friction to realize separate friction values across environments.

GAC implements equations 14–18: M=diag(1.5 I3, 2.25 I3), Kp=KR=5000 I3,
Kd=2·2·sqrt(MK), lambda=.0025 (not squared), and null gain 50. Joint targets
integrate from measured arm positions every tick. The default is the printed
explicit update; `implicit_damping` is a labelled numerical ablation. The
deployable relative twist omits base linear velocity. Full relative velocity
remains available to critic/rewards. Jacobians include base and waist motion,
but the inverse solve acts only through each arm's seven columns.

Residual pre-scale 3 and action scale .25 give ±.75 rad arm corrections. The
nominal command is not offset or scaled twice. Targets are not silently clipped
to soft limits; physical joint limits remain active, and the reward penalizes
measured soft-limit violations.

Observations follow noise-before-scale, clipping to ±100, then running
normalization. Critic observations are noise free. Last-action inputs contain
physical non-arm targets and pre-scaled arm residuals; the second history input
is raw action two policy ticks back. Deterministic policy means have separate
history for acceleration penalties. Timeout replay uses the actual terminal
observation and bootstraps; failure replay does not. A simultaneous timeout and
failure is treated as failure for the learning target.

Rewards include centimeter-scaled height error, L2²+L1 EEF kernels in E/F,
trace-based rotation reward, gait-average drift state, peak-substep force
normalization by 400 N, and pre-touchdown gating. All weighted terms, including
termination, are multiplied by .02 as in Holosoma's RewardManager. Metrics use
geodesic angles, not the reward's rotation trace. Logs split grouped paper terms
(arm/non-arm acceleration and alive/failure) into individual entries.

FastSAC implements actor widths 512/256/128, twin distributional critic widths
768/384/192, LayerNorm+SiLU, 101 atoms on [-20,20], bounded log std [-5,0],
gamma .97, tau .125, AdamW 3e-4 with .001 weight decay, and alpha .001 with
autotuning. Each Q projects its own target distribution; the actor uses mean Q,
following inspected Holosoma source. Targets update after every critic update.
No gradient clipping is applied. CUDA training supports bf16 and compiled
network forward/backward graphs. C51 scatter projection stays eager because
upstream reports incorrect fused kernels in some configurations.

Replay stores 1024 transitions per environment. One sampler call draws all eight
updates with equal representation per environment. Each minibatch is mirrored,
doubled, then normalized. Symmetry uses deterministic-action MSE and expected-Q
MSE, with coefficients 5 and .5 (E2E critic 1). Polar/axial vector signs differ;
pose rotations transform as M R M, M=diag(1,-1,1). The transforms were checked
against actual mirrored G1 FK and arm Jacobians in P/H/H0.

The maximum stage budgets are 10k/10k/20k/50k/60k/60k. Stage D ramps follow the
supplement. Randomization includes link/base mass, COM, contact friction, PD
gains, torque RFI, initial joint scale, and scheduled planar velocity pushes.
Evaluation disables training randomization and observation noise.

## Unpublished details and explicit choices

| Topic | Implemented choice or limitation |
|---|---|
| Eq.15 `f_Gnm` | Undefined in PDF/supplement; interpreted as Eq.14 elastic wrench `f_G`. |
| Rotational damping | Uses stated K in `2*zeta*sqrt(MK)`. Eq.14 has local slope `2*KR`; the ambiguity is recorded rather than silently changing gains. |
| Controller source | Unreleased at the inspected project revision; this controller is implemented from equations. |
| Tools | Wrist-yaw origins for training/tracking. Hardware calibration was not supplied. Arbitrary tool transforms are supported/tested by the adapter. |
| Base velocity point | Root-link origin, consistently paired with converted Jacobian columns; PhysX native columns use root COM linear velocity. |
| Undefined terminal heading | A vertical pelvis forward axis is a tilt failure. Only those terminal rows hold their previous heading until reset; the geometry API rejects singular headings otherwise. |
| Arm data | New seeded FK samples in conservative joint ranges. No original-dataset or collision-free-path claim. |
| Workspace-bound weight | SE(3) interpolation from rest toward FK endpoints. Published numeric weights are used; original sampling semantics are unknown. |
| Trajectories | Quintic time blending, SO(3) exponential interpolation, durations U(3,6) s. Duration range was not published. |
| E/F expansion | Both use listed published settings; no undocumented extra F range is invented. |
| Gait timing | Holosoma defaults: 1 s period, opposite randomized training phases, a continuously advancing clock, and both standing phases set to pi. The ResGAC-specific timing configuration was not published. |
| Command probabilities | Disjoint standing/turn bins when resampling commands. Uniform turn rates may approach zero. |
| Friction sampling | 64 material buckets approximate the continuous published interval. |
| Early stopping | Mean of last 1000 completed training episodes checked each iteration, using published minimum/patience. Original evaluation cadence was unspecified. |
| Stage replay | Cleared between stages; learning state carries. Within D it spans gradual reward changes. |
| Normalizer cadence | Updated on each augmented minibatch, including current/next state; upstream batches these statistics across updates. |
| Resume | Network/optimizer/normalizer/entropy/RNG state restored. Simulator and replay restart; not bit-exact continuation. |
| Entropy target | Holosoma default ratio zero; supplement omits this setting. |
| Symmetry loss | Action-mean MSE and expected-Q MSE; exact unpublished loss implementation unavailable. |
| Randomized symmetry | Assumes symmetric parameter distributions, not invariance of each asymmetric mass/friction realization. |
| E2E stage D | Keeps separately tuned .005/.10 kernels; supplement only specifies final baseline settings. |
| Benchmark data | New procedural motions of the stated task types, distinct from random FK training commands; original recordings unavailable. |
| Setpoint trimming | Second second of each two-second interval; exact original trimming rule unspecified. |
| World wrapper | Simulated truth replaces external tracking. SE(2) gains 1.5/.3 and command limit .7 are explicit choices. |
| Reference compensation | Disabled unless fitted natural frequency/damping supplied. Causal numerical SE(3) approximation; evaluate against uncompensated reference. |
| Peg fixture | New 25 mm cylinder and 64-sided 35 mm bore, 30 mm thick. Original CAD/calibration unavailable. |
| Peg success | Tip depth ≥25 mm and clearance through both bore faces, sustained 10 ticks without falling. |
| Registration error | Independent U(-2,2) mm per world axis by default, configurable; not a fitted hardware distribution. |
| SONIC/hardware | No supplied weights or deployment integration; no corresponding comparison is asserted. |

## Evaluation protocol

The matrix trains ResGAC-P, E2E-P, and GAC+decoupled-P for standing tracking;
P policies also exercise the peg scene. Separately trained ResGAC-H0/E2E-H0
provide world tasks. Holding compares independently trained P/H0 policies.
An optional decoupled-H0 variant is also available. Evaluation uses a distinct
fixed seed and deterministic policy actions.

Tracking aggregates time and both arms, reporting mean/population SD. A trial
contributes only until its first failure; survival and duration are always
reported. Empty masks yield null scores. Auto-resets cannot masquerade as
recovery. Longer evaluation episode limits allow the full 50-second setpoint test.

Holding compares world roll/pitch/heave against the initial world target,
including for P, so reference-induced motion is counted. Temporal SD is computed
per trial before averaging transmission ratios; spatial clone offsets never
enter denominators. Only complete surviving trials contribute holding statistics.

Artifacts include checkpoint hashes/metadata and optional traces. Aggregation
preserves missing values and includes budget/survival beside tracking scores.
Short smoke runs must not be presented as trained baseline comparisons.

## Supplied G16 variant

The user's pretrained G16 provides a separate frozen locomotion branch with
14 learned arm residuals around GAC. It does not use the original A–F
whole-body action interface or establish the original method's locomotion
performance. The [G16 guide](G16_WALKER.md) records its action/history contract,
the supplied weights and pilot results. The [completion study](G16_COMPLETION.md)
defines its independent seeds, robustness ranges, held-out selection and tests.
That branch uses a ±0.25 rad arm residual bound and base feedback clipped to
±0.3 for world tasks; these are explicit variant-specific choices.
