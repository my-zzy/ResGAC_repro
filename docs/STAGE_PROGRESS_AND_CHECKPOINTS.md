# Stage progress, checkpoint lineage, and training settings

Updated **2026-12-02, Asia/Shanghai**. Paths below are relative to the repository root `/home/user/agile_ws/ResGAC_repro`. Checkpoint files and their stored metadata were inspected; [the D-study inventory](../outputs/stage_d_comparison/checkpoint_inventory.json) records full SHA-256 hashes for 30 checkpoints, and [the fresh A–F audit](../outputs/paper_setting_retry/audit.json) records the new lineage's endpoints.

## Current status

**Fresh paper-setting retry completed 2026-12-02 at 01:29 Asia/Shanghai:** all A10k→B10k→C20k→D50k→E60k→F60k, **210k cumulative iterations**, in **6 h 47 min** including evaluation. It used 4,096 environments, batch 8,192, baseline rewards/sampling/curriculum, corrected foot point and action scaling, and upstream beta2 0.95. No A/B/C early stop triggered. Final `outputs/paper_setting_retry/training/stage_F.pt` survives **18/18** tests, with worst sidestep heading **119.41°**, held-wrist error **2.52 mm / 0.63°**, and moving-wrist error **8.55 mm / 1.28°**. It improves speed response but has worse heading/moving-wrist precision than existing adapted D25k, which remains selected. This is an independent fresh lineage. [Endpoint paths, settings and remaining paper differences](PAPER_SETTING_RETRY.md) · [final evaluation and videos](../outputs/paper_setting_retry/EVALUATION_REPORT.md).

**Stage E60k is complete**, including the full 50k continuation from E10k, all 40 new evaluation jobs, and the final trace/checkpoint audit. The supervisor finished on **2026-11-26 at approximately 16:45 Asia/Shanghai**, after about **2 h 15 min** including evaluation. All **360/360** continuation trials survived (432/432 across all E snapshots including the pilot), but none of the 24 E snapshots passed every diagnostic gate. **Original D25k remains selected.** E60k worst side heading is **156.35°**, held-wrist error **2.96 mm / 0.76°**, and moving-wrist error **11.76 mm / 1.50°**. The D25k reference is **24.79°**, **3.94 mm / 1.07°**, and **4.72 mm / 1.18°**, respectively. No repair or Stage F continuation of that adapted lineage was launched. A separate fresh A→F retry has since completed independently, as described above. [Full E history](../outputs/stage_e_60k/FULL_HISTORY.md) · [chart](../outputs/stage_e_60k/FULL_HISTORY.png).

The **10k Stage E pilot is complete and failed its promotion criteria**. All 72 fresh trials survived, but every E checkpoint regressed in heading/speed and later checkpoints also lost moving-wrist precision. **Original D25k remains the working policy after the completed E60k continuation.** The user superseded the pilot stop recommendation: resume E10k, add 50k unchanged iterations, and review the full history before repairs. See [the E60k protocol](STAGE_E_60K.md) and [final progress record](../outputs/stage_e_60k/REPORT.md). See [the E evaluation](../outputs/stage_e_pilot/EVALUATION_REPORT.md) and [regression diagnosis](../outputs/stage_e_pilot/DIAGNOSIS.md). Both original and adapted branches completed 50,000 new D iterations. Their final checkpoints survive all 18 nominal fixed/moving-wrist trials, but velocity tracking and lateral heading remain imperfect. Original D50k is the stronger of the two final policies. The requested original D30k–45k comparison is **complete: 72/72 new trials survived**. Across D25k–50k, original **D25k remains best for sidestep heading**; **D40k is the strongest of the four new candidates for the heading/precision tradeoff**. See the [full intermediate-checkpoint evaluation](../outputs/stage_d_comparison/intermediate_evaluation/REPORT.md).

The [frozen-D25k sampling experiment](STAGE_D_REFINEMENT.md) is also **complete**: two 10k continuations and 162/162 surviving nominal trials. **Original D25k is selected as the Stage E starting candidate.** No new checkpoint improves its worst sidestep heading or passes all regression limits. The exact selected copy is [selected_for_stage_e.pt](../outputs/stage_d_refinement/selected_for_stage_e.pt); the subsequent E pilot completed without qualifying to replace it. See the [audited selection report](../outputs/stage_d_refinement/SELECTION_REPORT.md).

There are four distinct experiments:

| Experiment | Progress | Interpretation |
|---|---|---|
| Fresh paper-setting retry | A→F complete, 210k iterations; all 14 evaluations audited | Walking learned; F60k survives 18/18, but heading/speed remain below targets; existing adapted D25k retained |
| Historical whole-body A→F run | All 210k scheduled iterations completed | Failed to learn walking; retain as historical evidence |
| Current corrected whole-body C→D→E lineage | C35k, D studies and E10k pilot complete; E10k→60k continuation complete; D25k retained | Walking learned; D refinements and E pilot did not improve the selected heading/speed tradeoff |
| Frozen G16 walker + separately learned arm residual | Separate completion study finished | Useful alternative pipeline; its checkpoints are not ancestors of the current C/D policy |

## Differences from the published setup (checked 2026-11-26)

This comparison concerns the completed whole-body E continuation, not the separate G16 walker branch. The architecture follows ResGAC: explicit GAC plus learned arm residuals and learned leg/waist actions on Unitree G1 in H0. Paper references are Table II and Section IV-A of [ResGAC.pdf](../ResGAC.pdf), with numerical implementation details in the [authors' supplement](https://resgac.github.io/ResGAC-website/details.html).

| Item | Published setup | Current lineage |
|---|---|---|
| Curriculum ancestry | A→B→C→D→E→F; A/B/C maxima 10k/10k/20k, D50k | Fresh C35k→original D25k→E; no A/B pretraining in this lineage |
| E starting checkpoint | After the scheduled D50k stage | Selected original D25k; both D50k branches exist but are not its ancestors |
| C reward history | Linear/yaw tracking denominators 0.25/0.25 | C20k→35k used tracking-only 0.10/0.10; D and current E returned to their published stage settings |
| Parallel environments | 4,096 | 1,024; one quarter of transitions per iteration |
| Batch before/after mirroring | 8,192 / 16,384 | 2,048 / 4,096; still eight updates per control step |
| Replay capacity | 1,024 steps per environment, 4,194,304 total transitions | Same per-environment horizon, 1,048,576 total transitions |
| E60k data volume | 245.76 million environment transitions | 61.44 million environment transitions; same counter is not the same data budget |
| Implementation | Holosoma/FastSAC in Isaac Sim | Standalone FastSAC port and Isaac Lab task; not the authors' exact source/configuration |
| Motion generation | Task-space trajectories from feasible arm configurations | New FK bank, conservative joint radii, quintic/SO(3) interpolation and chosen 3–6 s duration; exact original sampling unavailable |
| Evaluation/selection | Published tracking and hardware benchmarks | Nine-command held/moving-wrist 60 s diagnostics and relative D25k selection gates; one current training seed |

The current E target is the published 60k, and its listed reward coefficients, command limits/probabilities, 198/219 observation dimensions, 29 action roles, physics/control rates and main SAC settings follow the paper/supplement. Smaller batch/environment counts remain. The historical balanced sampler, smoothing-reward branches, gradual-D branch, frozen-D refinements and G16 walker are not the selected E ancestry.

Other implementation choices remain unverified against the authors' exact runtime: robot asset/tool calibration, workspace-bound interpretation, gait timing, optimizer beta2 (ours 0.999; not stated in the supplement), entropy target, and replay/normalizer behavior across stage/resume boundaries. Our normalizer updates each augmented minibatch, whereas the inspected upstream implementation batches statistics across updates. Process resumes restore learning state but recreate replay and simulator state. These are provenance/implementation limitations, not demonstrated causes of the remaining tracking deficit.

**Correction to the earlier gait-average explanation:** Supplement §1.5 explicitly specifies a running mean within the current gait cycle and use of the previous cycle mean for the first five samples. That matches `Commands.penalty_average`. Although the PDF's Eq.29 describes complete-cycle averaging, our partial-cycle implementation is not a confirmed mismatch with the authors' documented implementation. Its poor correlation with accumulated heading in an observed trial remains a valid measurement, but it does not establish an incorrect port. Changing the averaging or adding heading feedback would be an adaptation requiring a separate experiment.

The earlier missing non-arm action scaling and ankle-origin foot-height measurement have already been corrected in the current lineage. The contact-point correction follows upstream Holosoma G1; exact authors' asset equivalence remains unverified. The initial failed A–F run therefore was not a clean test that the paper's exact setup fails. Full-budget E results are now available in [FULL_HISTORY.md](../outputs/stage_e_60k/FULL_HISTORY.md).

## Actual lineage of the current policy

**The current lineage starts from a fresh network directly in Stage C. It does not resume the historical Stage B checkpoint.** The saved [fresh-C config](../outputs/stage_c_investigation/fresh_joint_range/config.json) records `start_stage=C`, `resume=null`.

```text
Fresh Stage C network, seed 42
  └─ C6k: wider non-arm action bounds; old ankle-origin foot measurement
      └─ Correct foot-contact point; continue C6k → C20k
          └─ Tracking reward branch; continue C20k → C25k
              └─ Original command sampling; continue C25k → control C35k
                  ├─ Original D schedule: D0 → D25k → D30k → ... → D50k
                  │                         ├─ Frozen-D25k control: D25k → D35k
                  │                         ├─ Frozen-D25k targeted: D25k → D35k
                  │                         └─ Baseline E pilot: E0 → E10k; then unchanged E10k → E60k (complete; not promoted)
                  └─ Adapted D schedule:  D0 → D25k → D30k → ... → D50k
```

Both D branches load exactly the same C35k weights, optimizers, normalization and RNG state. Each D run proceeds continuously through its D25k snapshot to D50k. D25k is a midpoint checkpoint, not a separate initialization. Simulator state and replay restart when launching a resumed run; they do not restart merely because a periodic checkpoint is saved.

## How to read iteration numbers

- **C35k** means 35,000 total C iterations in the current fresh-C lineage. C20k→C25k adds 5,000 iterations; C25k→C35k adds 10,000.
- **D25k/D50k** mean 25,000/50,000 additional iterations inside D. Their stored cumulative counters are 60,000/85,000 because they inherit C35k.
- One training iteration is one control step across all parallel environments, followed by SAC updates. At 1,024 environments, each D50k run adds 51,200,000 collected transitions.
- A filename such as `stage_C.pt` is only meaningful with its directory. Historical and corrected runs contain different files with that same name. Prefer the numbered checkpoints and full paths below.

## Adapted and historical stage progress

The fresh paper-setting A→F run is separate; its six completed endpoints are listed in [PAPER_SETTING_RETRY.md](PAPER_SETTING_RETRY.md). The table below describes the older adapted and historical lineages.

| Stage | Intended task | Adapted C→D→E lineage | Historical A→F run |
|---|---|---|---|
| A | Stand with fixed wrist targets | Not run in this lineage | Completed 10k |
| B | Stand while following wrist trajectories | Not run in this lineage | Completed 10k; cumulative 20k |
| C | Walk/turn while holding wrists in H0 | Corrected training and continuations reach C35k; speed/heading targets not fully met | Completed 20k; cumulative 40k; no useful walking |
| D | Combine locomotion and wrist trajectories | Original and adapted each complete D50k; original D25k–50k selection comparison complete | Completed 50k; cumulative 90k; walking was not recovered |
| E | Tighten combined-task precision/smoothness | **E60k complete; 432/432 E trials survived; no checkpoint passes all diagnostic gates** | Completed 60k; cumulative 150k |
| F | Continue the final task regime | **Not started** | Completed 60k; cumulative 210k |

The original maximum budgets are A/B/C/D/E/F = 10k/10k/20k/50k/60k/60k. Diagnostic C continuations intentionally extend C beyond its original 20k budget. Completing an iteration budget does not certify the stage's intended skill. See [stage definitions and advancement rules](TRAINING_STAGES.md).

## Current checkpoint names

| Name used in discussion | Exact checkpoint | Role |
|---|---|---|
| Fresh C6k | [outputs/stage_c_investigation/fresh_joint_range/checkpoint_6000.pt](../outputs/stage_c_investigation/fresh_joint_range/checkpoint_6000.pt) | Shared ancestor of the foot-point investigation |
| Corrected C20k | [outputs/stage_c_investigation/joint_range_contact_point/stage_C.pt](../outputs/stage_c_investigation/joint_range_contact_point/stage_C.pt) | Recovered stepping after the foot-point correction |
| Tracking C25k | [outputs/stage_c_reward_ablations/tracking/checkpoint_C_25000.pt](../outputs/stage_c_reward_ablations/tracking/checkpoint_C_25000.pt) | Selected reward branch; start of command-sampling study |
| Control C35k | [outputs/stage_c_command_ablations/control/checkpoint_C_35000.pt](../outputs/stage_c_command_ablations/control/checkpoint_C_35000.pt) | Common starting point for both D runs |
| Immutable D starting copy | [outputs/stage_d_comparison/initial.pt](../outputs/stage_d_comparison/initial.pt) | Byte-identical copy of control C35k |

The common D-start SHA-256 is `60015f4971342c666c5c2ab91b6228d1b84b2c112c883f3b69728120d272038f`.

| Stage-D counter | Stored cumulative counter | Original checkpoint | Adapted checkpoint |
|---:|---:|---|---|
| 25,000 | 60,000 | [original/checkpoint_D_25000.pt](../outputs/stage_d_comparison/original/checkpoint_D_25000.pt) | [adapted/checkpoint_D_25000.pt](../outputs/stage_d_comparison/adapted/checkpoint_D_25000.pt) |
| 30,000 | 65,000 | [original/checkpoint_D_30000.pt](../outputs/stage_d_comparison/original/checkpoint_D_30000.pt) | [adapted/checkpoint_D_30000.pt](../outputs/stage_d_comparison/adapted/checkpoint_D_30000.pt) |
| 35,000 | 70,000 | [original/checkpoint_D_35000.pt](../outputs/stage_d_comparison/original/checkpoint_D_35000.pt) | [adapted/checkpoint_D_35000.pt](../outputs/stage_d_comparison/adapted/checkpoint_D_35000.pt) |
| 40,000 | 75,000 | [original/checkpoint_D_40000.pt](../outputs/stage_d_comparison/original/checkpoint_D_40000.pt) | [adapted/checkpoint_D_40000.pt](../outputs/stage_d_comparison/adapted/checkpoint_D_40000.pt) |
| 45,000 | 80,000 | [original/checkpoint_D_45000.pt](../outputs/stage_d_comparison/original/checkpoint_D_45000.pt) | [adapted/checkpoint_D_45000.pt](../outputs/stage_d_comparison/adapted/checkpoint_D_45000.pt) |
| 50,000 | 85,000 | [original/checkpoint_D_50000.pt](../outputs/stage_d_comparison/original/checkpoint_D_50000.pt) | [adapted/checkpoint_D_50000.pt](../outputs/stage_d_comparison/adapted/checkpoint_D_50000.pt) |

These paths are inside `outputs/stage_d_comparison/`. Both directories also retain D5k, D10k, D15k and D20k checkpoints. All D snapshots were saved every 5,000 iterations. Intermediate snapshots belong to the same continuous branch; they are not independently trained seeds.

Historical checkpoints are [stage_A.pt](../outputs/full_training/resgac_h0_seed42/stage_A.pt), [stage_B.pt](../outputs/full_training/resgac_h0_seed42/stage_B.pt), [stage_C.pt](../outputs/full_training/resgac_h0_seed42/stage_C.pt), [stage_D.pt](../outputs/full_training/resgac_h0_seed42/stage_D.pt), [stage_E.pt](../outputs/full_training/resgac_h0_seed42/stage_E.pt), and [stage_F.pt](../outputs/full_training/resgac_h0_seed42/stage_F.pt), all under `outputs/full_training/resgac_h0_seed42/`. They use the earlier action/foot-measurement contract and should not be substituted for the current corrected checkpoints.

The separate G16 branch's selected arm checkpoint is [outputs/g16/completion/selected.pt](../outputs/g16/completion/selected.pt), copied from seed 42 at 20,000 arm-training iterations. It requires the frozen G16 walker and GAC adapters; it is not a standalone 29-action whole-body policy. See [its settings and results](G16_COMPLETION.md).

## Completed D25k refinement and Stage E selection

Both continuations resume original D25k and add 10,000 iterations with `frozen_d25k` curriculum and baseline rewards. Control uses `baseline` command sampling (20% stand / 5% turn / 75% mixed); targeted uses `targeted_d` (20% stand / 20% longitudinal / 30% lateral / 5% turn / 25% mixed). All effective D25k task/reward parameters, including wrist ramps, are held constant. Shared batch/environment/optimizer settings remain the same. See [the full protocol](STAGE_D_REFINEMENT.md).

| D counter | New iterations | Cumulative counter | Control checkpoint | Targeted checkpoint |
|---:|---:|---:|---|---|
| 27,500 | 2,500 | 62,500 | [control D27500](../outputs/stage_d_refinement/control/checkpoint_D_27500.pt) | [targeted D27500](../outputs/stage_d_refinement/targeted/checkpoint_D_27500.pt) |
| 30,000 | 5,000 | 65,000 | [control D30000](../outputs/stage_d_refinement/control/checkpoint_D_30000.pt) | [targeted D30000](../outputs/stage_d_refinement/targeted/checkpoint_D_30000.pt) |
| 32,500 | 7,500 | 67,500 | [control D32500](../outputs/stage_d_refinement/control/checkpoint_D_32500.pt) | [targeted D32500](../outputs/stage_d_refinement/targeted/checkpoint_D_32500.pt) |
| 35,000 | 10,000 | 70,000 | [control D35000](../outputs/stage_d_refinement/control/checkpoint_D_35000.pt) | [targeted D35000](../outputs/stage_d_refinement/targeted/checkpoint_D_35000.pt) |

These files belong to `outputs/stage_d_refinement/`, separate from earlier original/adapted D checkpoints with the same counters. All eight new checkpoints survive 18/18 held/moving-wrist trials, but none passes every prespecified speed/wrist/longitudinal-heading regression limit. The starting checkpoint is the only eligible candidate and also has the lowest worst sidestep heading.

| Candidate with lowest worst sidestep heading in each group | Worst heading across both wrist conditions | Moving-wrist error | Selected? |
|---|---:|---:|---|
| Unchanged original D25k | **24.79°** | 4.72 mm / 1.18° | **Yes** |
| Frozen control D30k | 101.44° | 4.78 mm / 1.28° | No |
| Targeted D27.5k | 39.75° | 4.51 mm / 1.32° | No |

Targeted sampling improves heading relative to the matched frozen control at every sampled checkpoint, but it does not improve on the starting D25k. More iterations improve some wrist metrics while heading deteriorates. This supports retaining the old checkpoint; it does not establish a general causal result from one seed.

**Selected checkpoint:** [outputs/stage_d_refinement/selected_for_stage_e.pt](../outputs/stage_d_refinement/selected_for_stage_e.pt), byte-identical to [original D25k](../outputs/stage_d_comparison/original/checkpoint_D_25000.pt). SHA-256: `562ca85527dbf92a07598801c7fff440dd713cd6775fb31a0cfc6ab23caa2f63`. Its counters remain D25,000 / cumulative60,000; it is not a D35k policy. The Stage E pilot completed without passing its promotion gates. [The prior handoff](../outputs/stage_d_refinement/stage_e_handoff.json) records the explicit E stage/profile arguments used for the pilot.

All 162 trials in this experiment survive, including the reevaluated reference. This does not mean all velocity/heading targets pass: selected D25k passes only standing under the strict seven-command engineering checks. Single-seed nominal tests do not establish randomized robustness or predict Stage E success. [Full selection report](../outputs/stage_d_refinement/SELECTION_REPORT.md), [hashes and rejection reasons](../outputs/stage_d_refinement/selection.json), and [comparison chart](../outputs/stage_d_refinement/comparison.png).

## Stage E pilot checkpoints and outcome

One baseline-E run resumed original D25k, with explicit `--start-stage E --end-stage E`, and trained 10,000 new iterations. Baseline E tightens wrist/linear tracking rewards, adds the wrist position L1 component, strengthens arm-velocity/twist penalties, and samples 20% standing / 10% pure turning / 70% mixed. Environment and optimizer settings remain unchanged. [The protocol](STAGE_E_PILOT.md) records exact values and the gates agreed before training.

| E counter | Cumulative counter | Exact checkpoint | Worst side heading | Moving-wrist position / orientation | Promotion |
|---:|---:|---|---:|---:|---|
| 2,500 | 62,500 | [checkpoint_E_2500.pt](../outputs/stage_e_pilot/training/checkpoint_E_2500.pt) | 138.36° | 3.51 mm / 1.34° | Fail |
| 5,000 | 65,000 | [checkpoint_E_5000.pt](../outputs/stage_e_pilot/training/checkpoint_E_5000.pt) | 239.70° | 2.98 mm / 1.41° | Fail |
| 7,500 | 67,500 | [checkpoint_E_7500.pt](../outputs/stage_e_pilot/training/checkpoint_E_7500.pt) | 132.14° | 10.33 mm / 1.91° | Fail |
| 10,000 | 70,000 | [checkpoint_E_10000.pt](../outputs/stage_e_pilot/training/checkpoint_E_10000.pt) | 51.38° | 10.21 mm / 1.60° | Fail |

All 72 fresh E trials survived; the 18 verified D25k reference trials were reused and audited, not rerun. E5k improves mean moving-wrist position error to 2.98 mm but has 239.70° worst sidestep heading. E10k reduces that heading to 51.38°, still exceeding the 27.27° promotion limit, and moving-wrist error increases to 10.21 mm / 1.60°. Each E checkpoint also loses more than 10% of at least one required baseline speed/turn response.

**Retained policy:** [outputs/stage_e_pilot/selected.pt](../outputs/stage_e_pilot/selected.pt), byte-identical to original D25k, SHA-256 `562ca85527dbf92a07598801c7fff440dd713cd6775fb31a0cfc6ab23caa2f63`. Its metadata remains D25k / cumulative60k. E10k was not promoted after the pilot. It was the resume point for the completed unchanged E60k continuation (50k additional iterations). Stage F has not started.

The [diagnosis](../outputs/stage_e_pilot/DIAGNOSIS.md) confirms sustained yaw bias and a mismatch between the yaw-rate penalty and long-duration accumulated heading. Moving-wrist regression at E7.5k/E10k affects all commands, including standing. These observations do not isolate the causal contribution of the multiple E setting changes. [Audited evaluation](../outputs/stage_e_pilot/EVALUATION_REPORT.md), [decision and hashes](../outputs/stage_e_pilot/decision.json), [comparison chart](../outputs/stage_e_pilot/comparison.png).

## Stage E60k continuation

**Completed and audited.** Final [checkpoint_E_60000.pt](../outputs/stage_e_60k/training/checkpoint_E_60000.pt) stores E60,000 / cumulative120,000; its hash matches the audit. [selected.pt](../outputs/stage_e_60k/selected.pt) remains a byte-identical D25k copy with its original metadata. All 20 new checkpoints and the original four E pilot snapshots are preserved. Worst heading continued to fluctuate: the best post-pilot value was E50k at **83.16°**, still worse than both E10k (**51.38°**) and D25k (**24.79°**). [Final report](../outputs/stage_e_60k/FULL_HISTORY.md).

The following records the authorized protocol:

The latest user instruction sets **E60k total**, not 90k or 60k additional iterations. Resume [E10k](../outputs/stage_e_pilot/training/checkpoint_E_10000.pt) at cumulative70k and finish E60k at cumulative120k. Same baseline E rewards, sampling, controller and observations; no repairs. Save/evaluate E12.5k through E60k every 2.5k. Failed interim diagnostics do not stop training. [Protocol and settings](STAGE_E_60K.md) · [final counters and results](../outputs/stage_e_60k/REPORT.md).

## Shared settings for the corrected C/D work

| Setting | Value |
|---|---|
| Python | `/home/user/agile_ws/agile/.venv/bin/python` |
| Recorded runtime | Isaac Lab 3.0.0b2; Isaac Sim 6.0.0.1; PyTorch 2.11.0+cu128; Python 3.12.13 |
| Robot / controller | Floating-base Unitree G1, 29 actions; whole-body ResGAC + explicit GAC, H0 frame |
| Actions | 15 leg/waist actions using joint-range scaling; 14 arm residual actions around GAC, ±0.75 rad physical residual bound |
| Foot measurement from the corrected C6k continuation onward | Rotated local foot point `(0, 0, −0.037 m)` from the ankle link |
| Physics / control / training episode | 200 Hz / 50 Hz / 20 seconds (1,000 control steps) |
| Parallel environments / batch | 1,024 / 2,048 before symmetry augmentation |
| Replay | 1,024 transitions per environment; recreated on stage transition or process resume |
| Updates | Eight SAC updates per environment step; actor policy delay 4 |
| Seed | 42 for each training branch |
| Optimizer | AdamW; learning rate 0.0003; weight decay 0.001; beta2 0.999 |
| Discount / target update | Gamma 0.97; tau 0.125 |
| Network | Actor 512/256/128; twin distributional critics 768/384/192; LayerNorm + SiLU; 101 value atoms on [−20, 20] |
| Entropy / symmetry | Initial alpha 0.001 with autotuning; target entropy ratio 0; actor/critic symmetry weights 5/0.5 |
| Compute | AMP and compilation enabled during training |
| Randomization / observation noise | Both enabled during training |
| Checkpoint resume | Networks, optimizers, normalizers, entropy and RNG restored; simulator/replay restart |
| Early stopping | Disabled for these diagnostic C continuations and both D runs; each completes its specified target counter |

The historical A→F run used 4,096 environments and batch 8,192. The corrected C/D trials have a smaller per-iteration sample budget. The G16 completion study used 1,024 environments, batch 2,048, replay 512, four updates per step, three seeds, and its own arm-residual controller; those settings are separate.

Training variation includes selected-link mass scale 0.9–1.1, added pelvis mass −0.5 to +1.5 kg, friction 0.5–1.25, pelvis COM offsets up to ±0.05 m per axis, actuator gain scale 0.9–1.1, stage-dependent initial joint scaling, torque perturbations and periodic velocity pushes. The exact implementation is in [tracking_env_cfg.py](../resgac/envs/tracking_env_cfg.py) and [tracking_env.py](../resgac/envs/tracking_env.py); evaluation disables these disturbances and observation noise.

## Reward and task settings by continuation

| Continuation | Initial checkpoint → end | Change |
|---|---|---|
| Foot correction | Fresh joint-range C6k → corrected C20k | Correct foot-point height/velocity; retain beta2 0.999 and baseline reward coefficients |
| Tracking reward branch | Corrected C20k → C30k; C25k selected | Linear/yaw reward denominators 0.25→0.10; smoothing weights remain −1/−0.1 |
| Control command branch | Tracking C25k → control C35k | Retain tracking rewards and original 30% standing / 5% pure turn / 65% mixed sampling |
| Balanced command comparison | Same tracking C25k → balanced C35k | 20% each standing, longitudinal, lateral, turning, mixed; not selected as the D ancestor |
| Original D | Control C35k → original D50k | Original D schedule, full task ranges immediately |
| Adapted D | Identical control C35k → adapted D50k | Gradual task-range expansion plus tighter linear/yaw kernels |

The Stage C reward study also tested baseline, smoothing-only, and combined changes. Smoothing-only changes the non-arm rate/acceleration weights from −1/−0.1 to −0.25/−0.025; combined applies both smoothing and tracking changes. The D ancestor is the **tracking-only** branch, not the combined branch.

For tracking C25k and control C35k, wrist targets are held in H0; forward/lateral commands are sampled independently within ±0.3 m/s and yaw within ±0.5 rad/s, with 3–6 s durations. Pelvis height is 0.68–0.78 m and initial joint multipliers are 0.85–1.15. Wrist position/rotation reward denominators are 0.02/0.10; linear/yaw denominators are 0.10/0.10. Non-arm smoothing is −1/−0.1, arm-residual weight −0.10, pose weight −0.5, arm-velocity weight −0.0125, and end-effector-twist weight 0. A 0.3 m/s command in the evaluation is a fixed test case, not the only velocity used in training.

### Original versus adapted D

| Setting | Original D | Adapted D |
|---|---|---|
| CLI reward profile | `baseline` | `baseline` |
| CLI curriculum profile | `baseline` | `gradual_d` |
| Linear reward denominator | 0.25 initially; linear ramp to 0.10 over D10k–40k | 0.10 throughout |
| Yaw reward denominator | 0.25 throughout | 0.10 throughout |
| Forward/lateral command limits | ±0.7 m/s each from D0 | ±0.3 initially → ±0.7 |
| Yaw command limit | ±0.7 rad/s from D0 | ±0.5 initially → ±0.7 |
| Pelvis-height range | 0.55–0.80 m from D0 | 0.68–0.78 initially → 0.55–0.80 |
| Initial joint-position multiplier | 0.7–1.3 from D0 | 0.85–1.15 initially → 0.7–1.3 |
| Wrist workspace interpolation fraction | 0.70 from D0 | 0.10 initially → 0.70 |
| Expansion timing | Full task ranges throughout | Hold initial ranges D0–5k; linear expansion D5k–25k; full ranges thereafter |
| Command sampling, both | 20% standing / 5% pure turn / 75% mixed | Same |
| Command/trajectory duration, both | Uniform 3–6 seconds | Same |

The adapted overrides are supplied by `gradual_d`, so its generic `reward_profile=baseline` metadata does **not** mean identical effective rewards. The schedule is prespecified, with no performance-triggered advancement. Workspace fraction interpolates from rest toward feasible FK endpoint poses; it is not a distance in meters.

Both use velocity reward rates `2 exp(−‖v_cmd−v_xy‖² / denominator)` and `1.5 exp(−(yaw_cmd−yaw_rate)² / denominator)`. Both retain non-arm action-rate/mean-acceleration weights −1/−0.1. All weighted reward rates, including termination, are multiplied by the 0.02 s control interval.

Both D branches share these additional ramps: wrist position denominator 0.005→0.001 over D10k–35k; wrist rotation denominator 0.10→0.02 over D10k–35k; arm-residual penalty −0.10→−0.05 over D0–25k. They share position/orientation reward maxima 4/2.5, pose weight −1, arm-velocity weight −0.02 and end-effector-twist weight −0.02. These denominator values are reward parameters, not millimeter/degree acceptance tolerances. Full formulas: [rewards.py](../resgac/tasks/rewards.py); schedule: [curriculum.py](../resgac/tasks/curriculum.py) and [curriculum_profiles.py](../resgac/tasks/curriculum_profiles.py).

Stored parameters correspond to the last zero-based training iteration (`parameter_iteration = checkpoint counter − 1`). For example, original D35k records position/rotation/linear denominators 0.00100016 / 0.0200032 / 0.125005. Evaluators restore these recorded values instead of reverting to D0 settings.

### E/F settings and completed E pilot

The existing E/F schedule keeps moving wrists, ±0.7 velocity limits, 0.55–0.80 m height, 0.7–1.3 joint multipliers and workspace fraction 0.70. Sampling becomes 20% standing / 10% pure turning / 70% mixed. Position/rotation/linear reward denominators are 0.001/0.02/0.10; the baseline yaw denominator is 0.25. It adds position L1 parameter 0.01, raises orientation weight to 3, and sets arm-velocity/end-effector-twist weights to −0.05/−0.05. E and F each have a 60k budget and are identical in this implementation. The user approved a 10k baseline-E pilot on 2026-11-26, with evaluations every 2.5k and an extension toward E60k only if precision improves without the agreed locomotion regressions. The pilot completed E0→E10k, advancing cumulative counters from 60k→70k. No pilot checkpoint passed the gates. The user subsequently overrode the stopping recommendation and requested the full E60k budget; that continuation is now complete, without a qualifying E checkpoint. See [the exact protocol and promotion limits](STAGE_E_PILOT.md). Stage F has not started.

## Evaluation protocol and checkpoint selection

Every checkpoint comparison uses nine fixed locomotion commands for 60 seconds each: standing; forward 0.15/0.3/0.5 m/s; backward 0.3 m/s; left/right sidestep 0.3 m/s; and left/right yaw 0.3 rad/s. The entire set runs once with held wrists and once with a smooth wrist sweep, for **18 trials per checkpoint**. Seed 104729, deterministic actions, nominal physics, no noise, and a 0.73 m pelvis-height command are shared.

The sweep adds 6 cm X and 4 cm Z sinusoidal offsets plus 0.15 rad local pitch, in H0. H0 follows pelvis XY and yaw but keeps its vertical axis upright. These are body-relative locomotion commands; a high along-command speed does not guarantee a straight world path if heading drifts.

Survival covers all 60 seconds. Metrics omit the first second and all samples after a first failure. Engineering checks require alternating steps, at least 80% of commanded speed, and at most 10° peak unwrapped heading excursion during translation; they are not paper benchmarks. A failure can be low pelvis height, excessive tilt, or a physical joint-limit violation—not necessarily a visible fall.

The initial D study evaluated both branches at D5k/D10k/D25k/D50k. The requested follow-up adds original D30k/D35k/D40k/D45k, **72 new trials**. Selection prioritizes worst sidestep heading over both wrist conditions among full-survival checkpoints; speed and wrist accuracy remain explicit tradeoffs. That intermediate-checkpoint evaluation performed no new training. The subsequent E pilot and its failed promotion decision are documented above; F remains unstarted.

### Completed original D25k–50k comparison

All six compared checkpoints survive 18/18 trials. The worst heading column is the maximum of left/right sidesteps over **both** wrist conditions; it differs from a moving-wrist-only number.

| Checkpoint | Worst sidestep heading across both conditions | Moving-wrist position / orientation error | Interpretation |
|---|---:|---:|---|
| Original D25k | **24.8°** | 4.72 mm / 1.18° | Preferred candidate when straight sidestepping is the priority |
| Original D30k | 64.3° | 3.93 mm / 0.80° | Worse heading than D25k |
| Original D35k | 141.0° | 3.14 mm / 1.01° | Severe heading drift |
| Original D40k | **41.4°** | **2.54 mm / 0.86°** | Strongest new intermediate for a heading/precision compromise |
| Original D45k | 130.2° | 2.49 mm / 0.95° | Smallest wrist position error, but severe heading drift |
| Original D50k | 43.1° | 2.57 mm / 0.81° | Stronger final branch than adapted D50k; good backward tracking |

No checkpoint meets all speed/heading targets. D25k's sidestep speeds are only about 0.145/0.143 m/s under 0.3 m/s commands; D40k reaches about 0.152/0.158 m/s. D40k has moving-wrist forward speed 0.244 m/s and turn rates 0.147/0.145 rad/s; D50k tracks backward speed better at 0.283 m/s. These are tradeoffs from one seed, not a universal ranking or proof of robustness. See the [comparison chart](../outputs/stage_d_comparison/intermediate_evaluation/comparison.png) and [full per-condition results](../outputs/stage_d_comparison/intermediate_evaluation/REPORT.md).

Reproducibility records: [original D launch settings](../outputs/stage_d_comparison/original/resume_config.json), [adapted D launch settings](../outputs/stage_d_comparison/adapted/resume_config.json), [full checkpoint inventory](../outputs/stage_d_comparison/checkpoint_inventory.json), [final-branch evaluation](../outputs/stage_d_comparison/review/REPORT.md), and [intermediate-evaluation status](../outputs/stage_d_comparison/intermediate_evaluation/STATUS.md).
