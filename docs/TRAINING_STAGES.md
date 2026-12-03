# ResGAC training stages on Unitree G1

The curriculum has six stages, A through F. **Stage C introduces walking.**
Stages D–F continue training locomotion while adding moving hand targets and
tighter tracking requirements. There is no later stage reserved for learning
to walk after F.

For the current status, exact checkpoint paths, ancestry and effective training
settings, use the [stage-progress and checkpoint guide](STAGE_PROGRESS_AND_CHECKPOINTS.md).
The current corrected lineage begins fresh in C and has completed two D50k runs;
E/F have not started for that lineage. The following paragraphs describe the
historical experiments in sequence.

The initial ResGAC-H0 run completed all 210,000 scheduled iterations, but its
Stage C and final checkpoints did not step in the diagnostic trials. Finishing
a stage's iteration budget does not establish that its intended skill was learned.

The [current Stage C investigation](../outputs/stage_c_investigation/REPORT.md)
uses paired retraining and displacement/contact-based diagnostics. It found
that the old swing reward measured the ankle origin, approximately 36 mm above
the ground when planted, instead of upstream G1's foot-contact point. The
corrected 20,000-iteration checkpoint walks forward/backward at 0.222/0.180 m/s
and turns in both directions; sideways motion is still below the debugging
threshold. The paired control fails every moving-command check. Both retries
completed; at that point D–F had not been launched. This is separate from G16.

The [walking-quality audit](../outputs/walking_quality/REPORT.md) compares the
corrected Stage C checkpoint with G16 and identifies weak velocity incentives,
strong target-change costs and sparse pure-sidestep sampling as candidates for
the remaining tracking deficit.

The [reward experiment review](../outputs/stage_c_reward_ablations/review/EVALUATION.md)
compares four continuations to 30,000 iterations, including 25,000 checkpoints
and 60-second fixed-command trials. Tracking-only is the most promising variant;
its 25,000 checkpoint is the preferred balanced candidate. It passes the minimal
walking gate, but still undertracks turns and accumulates substantial unwanted
yaw during sidestepping. At that point Stage C was not considered complete,
and these runs had not advanced to D–F.

The [completed command-sampling continuation](../outputs/stage_c_command_ablations/review/EVALUATION.md)
started two branches from that same tracking-only 25,000 checkpoint and ran each
to 35,000. One preserved the original command distribution; the other assigned
20% each to standing, forward/backward, sidestepping, turning and mixed motion.
Rewards, command limits and durations remain matched. Checkpoints every 2,500
iterations received 60-second evaluations, including speed ratios and peak
uncommanded heading excursion. All 72 new trials survived, but neither branch
met the engineering targets. Balanced sampling improved final forward tracking
while turning regressed; control reduced final sideways heading drift while
sideways speed remained low. The 25,000 checkpoint remains the reference and
control 30,000 is an alternative with less heading drift but slower backward
motion. At the end of that comparison, Stage C remained incomplete and D–F
had not been launched.

The subsequently authorized [Stage D comparison](STAGE_D_COMPARISON.md) completed
two bounded 50,000-iteration continuations from control C35k: the original D
schedule and a gradual schedule preserving the tighter tracking kernels. Both
survive the final nominal fixed/moving-wrist trials; original D50k performs
better overall, while lateral heading and speed deficits remain. The completed
original D30k–45k comparison leaves D25k best for sidestep heading, with D40k
as a candidate heading/precision compromise. This is an
exploratory continuation despite the remaining C tracking deficits. Neither
branch advances automatically to E/F.

## Stage overview

These are the settings for this repository's ResGAC policy. The descriptive
names explain the tasks; A–F are the stage identifiers used in checkpoints.

| Stage | Intended skill | Hand commands | Maximum iterations | Cumulative maximum |
| --- | --- | --- | ---: | ---: |
| A | Balance while holding a fixed hand pose | Fixed | 10,000 | 10,000 |
| B | Move the hands while maintaining standing balance | Trajectories in a smaller workspace | 10,000 | 20,000 |
| C | Learn walking and turning while holding the hands steady | Fixed | 20,000 | 40,000 |
| D | Combine locomotion with moving hand targets | Trajectories in a larger workspace | 50,000 | 90,000 |
| E | Improve precision and smoothness during combined tasks | Trajectories with tighter position and orientation rewards | 60,000 | 150,000 |
| F | Continue training under the final task settings | Same implemented settings as E | 60,000 | 210,000 |

“Fixed” refers to the selected manipulation frame. In H0, the frame follows
the pelvis horizontally and follows its heading, while keeping a ground-level
origin and a vertical orientation. A fixed hand target in H0 can therefore move
through the world as the robot walks. It does not require the hands to remain
at one absolute world position. See [the frame definitions](KINEMATICS.md).

Each iteration is one control step across all parallel environments, followed
by learning updates. It is not an episode or a wall-clock second. This run used
4096 environments, a 50 Hz control rate, and eight learning updates per iteration
after the initial replay warmup.

## What each stage changes

**A establishes standing balance.** All locomotion commands are zero, the hand
target is fixed, and the commanded pelvis height is 0.73 m. The policy learns
balance and residual arm corrections around the geometric admittance controller
(GAC). Tracking rewards initially tolerate larger errors.

**B adds arm motion while standing.** Locomotion commands remain zero. The hands
follow generated trajectories, and commanded pelvis height varies between
0.68 and 0.78 m. The smaller workspace keeps these reaching tasks relatively
close to the fixed reference poses.

**C introduces locomotion.** Forward, lateral, and yaw commands become nonzero.
The hands return to fixed targets so the policy can first learn stepping,
balance, and hand stabilization under locomotion. Standing and turning commands
remain part of the command distribution. Successful walking should be verified
here before making the combined task harder.

**D combines walking and reaching.** Hand trajectories resume with a larger
workspace. Velocity ranges, pelvis-height variation, and initial joint-pose
variation increase. Over the stage, position, orientation, and linear-velocity
reward kernels become narrower, making tracking errors more costly. The arm
residual penalty is gradually reduced, allowing more corrective action.

**E emphasizes precision and smoothness.** The position reward gains an additional
absolute-error term, making it more sensitive to small hand-position errors.
Orientation tracking receives more weight, and penalties on arm velocity and
end-effector motion increase. Walking and hand trajectories continue together.

**F continues the final training regime.** E and F have identical command ranges,
reward settings, and randomization settings in this implementation. F supplies
another 60,000 iterations; it does not introduce a new locomotion mechanism or
guarantee recovery from a standing policy.

The numerical schedule is defined in [curriculum.py](../resgac/tasks/curriculum.py).
The paper's Table II and [additional training details](https://raw.githubusercontent.com/ResGAC/ResGAC-website/main/details.html)
describe the underlying curriculum; reproduction-specific choices are recorded
in [REPRODUCTION.md](REPRODUCTION.md).

## Command ranges and task variation

Linear limits below apply independently to forward and lateral commands in
the pelvis frame, in m/s. Yaw limits are in rad/s. A limit of 0.3 means sampling
within −0.3 to +0.3, rather than always commanding a forward speed of 0.3.

| Stage | Forward and lateral limits | Yaw limit | Pelvis height in m | Standing probability | Turn-in-place probability |
| --- | ---: | ---: | --- | ---: | ---: |
| A | 0 | 0 | 0.73 | 100% | 0% |
| B | 0 | 0 | 0.68–0.78 | 100% | 0% |
| C | ±0.3 each | ±0.5 | 0.68–0.78 | 30% | 5% |
| D | ±0.7 each | ±0.7 | 0.55–0.80 | 20% | 5% |
| E | ±0.7 each | ±0.7 | 0.55–0.80 | 20% | 10% |
| F | ±0.7 each | ±0.7 | 0.55–0.80 | 20% | 10% |

The remaining command samples allow translation and yaw together. These
probabilities apply when commands are sampled; they do not guarantee that the
robot physically stands, turns, or walks for those fractions of time.

Training randomization is active throughout A–F. Initial joint positions are
scaled by 0.9–1.1 in A, 0.85–1.15 in B/C, and 0.7–1.3 in D–F. Mass, friction,
center-of-mass offsets, actuator gains, torque disturbances, and pushes provide
additional variation. Evaluation disables training randomization and observation
noise.

## How stages advance

The same policy, critics, optimizers, and observation normalizers continue across
stages. The simulator environments reset and the replay buffer is recreated at
each transition. A checkpoint named `stage_A.pt`, `stage_B.pt`, and so on is saved
at the end of each stage.

A–C can finish early when the mean of the last 1000 completed training episodes
is at least 990 steps out of a maximum of 1000, sustained for the required
number of consecutive checks:

| Stage | Minimum iterations before early completion | Consecutive qualifying checks |
| --- | ---: | ---: |
| A | 5,000 | 1,000 |
| B | 5,000 | 2,000 |
| C | 10,000 | 2,000 |

The implementation checks this condition each training iteration. D–F use their
full budgets. If A–C reach their maximum budgets without satisfying the early
completion condition, the trainer still advances.

**The current trainer has no velocity-tracking or stepping requirement for
advancement.** Episode length measures survival; a robot standing still can
survive an entire episode. The transition logic is in
[train.py](../scripts/train.py).

## What happened in the completed run

The ResGAC-H0 policy with seed 42 used every stage's full budget and finished F
at iteration 210,000. Its final holding and world-frame evaluations each had
20 out of 20 trials survive for 20 seconds. Mean hand-position errors were
2.55 mm and 3.97 mm, respectively, but the holding trial's mean forward motion
was essentially zero under a 0.3 m/s command.

Further deterministic diagnostics tested both the Stage C and final checkpoints.
With a fixed hand target and a 0.3 m/s forward command, both feet remained in
contact throughout the measured period after the first-second warmup. The
command reached the actor and gait phases advanced, but a stepping gait did
not emerge. Later training had not recovered walking.

The final policy still earned about 3.89 out of 5 for foot-trajectory tracking
while both feet were planted. This supports a standing local optimum. Restricted
leg-action scaling is another suspected contributor; its causal role has not
been established by retraining. The reward and action-range investigation is
separate from the fact that the curriculum advanced without a walking check.

Evidence: [training status](../outputs/full_training/resgac_h0_seed42/status.json),
[evaluation audit](../outputs/full_training/progress_audit.json), and
[locomotion diagnosis](../outputs/locomotion_diagnosis/summary.json).

## Checks before another full run

Before advancing a revised policy from C to D, evaluate positive and negative
forward commands, lateral commands, turns, and standing commands. Check measured
velocity against the command, verify foot liftoff and alternating support during
walking, and measure survival and hand tracking together. Set explicit acceptance
tolerances before the experiment. These additional advancement checks are
proposed safeguards for this reproduction and are not yet enforced by the trainer.

First audit the non-arm action range and foot-height reward interpretation, then
test a controlled locomotion retraining run. Repeating D–F with unchanged settings
does not address the failure already visible at the end of C.

## Alternative: frozen G16 with learned arm residuals

The supplied G16 walker now provides a separate path that bypasses learning
locomotion in A–C. Its own network controls the legs and waist roll/pitch;
nominal GAC and a new 14-action residual actor control the arms. This branch
starts with walking and moving hand targets and uses its own bounded training
run, rather than resuming the failed whole-body checkpoint or advancing its
A–F stage counter.

The frozen-walker contract, training commands and paired walking/hand-tracking
acceptance checks are in [G16_WALKER.md](G16_WALKER.md#arm-residual-training).
Keep these results separate from the original joint-training reproduction.
The follow-on [completion study](G16_COMPLETION.md) trains three independent
arm policies under mild variation, selects against held-out walking/tracking
checks, and evaluates the remaining manipulation tasks.
