# Which Optimizer, and When? Optimizer Switching Across the Phases of Reinforcement Learning

CMU 11-785 Introduction to Deep Learning, Fall 2026, Group 53. Mentor: Boniface.

**Status:** research complete. Final results are on `main` at commit `5d1bff1`.

## Contents

1. [Summary](#summary)
2. [Research questions](#research-questions)
3. [Setup](#setup)
4. [Stages 0-2: baseline and fixed optimizers](#stages-0-2-baseline-and-fixed-optimizers)
5. [Oracle switching design](#oracle-switching-design)
6. [Results: screening (Blocks A and C)](#results-screening-blocks-a-and-c)
7. [Results: preregistered held-out test (Block B)](#results-preregistered-held-out-test-block-b)
8. [Results: RQ2 switching rule](#results-rq2-switching-rule)
9. [What we can and cannot claim](#what-we-can-and-cannot-claim)
10. [Failure cases and sensitivity](#failure-cases-and-sensitivity)
11. [Limitations and future work](#limitations-and-future-work)
12. [Repository layout](#repository-layout)
13. [Reproducing](#reproducing)
14. [Preregistration and key commits](#preregistration-and-key-commits)
15. [References](#references)

## Summary

RL agents are usually trained with one optimizer, often Adam, from start to finish. Yet the data an agent learns from change as its policy improves. We tested whether switching optimizer partway through PPO training helps, whether the timing matters, and whether a cheap training signal can choose the switch point.

We reproduced CleanRL's PPO and extended it with exact checkpointing and optimizer switching. On two MuJoCo tasks, HalfCheetah-v4 and Hopper-v4, we checkpointed Adam runs at 10, 30, 50 and 70% of training. From each checkpoint we continued with SGD, RMSProp, Lion or Muon, plus two Adam controls. We then tested the most promising switch and a frozen signal-based rule on held-out seeds.

Main findings:

- **Screening (3 development seeds):** on HalfCheetah, switching to Muon at 10% did worse than switching later, on every seed. Hopper was much noisier and task-specific.
- **Preregistered (5 held-out seeds):** Muon at 50% improved 4 of 5 seeds (mean +149.3). The criterion required 5 of 5, so the result is not confirmed.
- **Exploratory:** Lion at 50% improved 5 of 5 held-out seeds (mean +107.2). This result would not survive a correction for testing two targets.
- **RQ2 (preregistered):** the signal-based rule switched at 30% on every held-out seed and behaved like a fixed schedule. We found no evidence that the signal adds information beyond elapsed training time.

We keep three levels of evidence separate throughout: screening results (Blocks A and C, 3 seeds), preregistered tests (Block B Muon; RQ2 primary and secondary), and exploratory findings (Block B Lion). A result that is not confirmed is not evidence of no effect, and it is not evidence of equivalence.

## Research questions

- **RQ1.** Does switching optimizer partway through PPO training help, and does it depend on when the switch happens?
- **RQ2.** Can one cheap training signal, checked only at checkpoints, decide when to switch better than elapsed time?

## Setup

### Algorithm and training

- PPO from CleanRL's `ppo_continuous_action.py`, with the script's default hyperparameters for every optimizer and task.
- One environment, rollout length 2,048 steps, 10 update epochs of 32 minibatches (minibatch size 64).
- Discount 0.99, GAE λ 0.95, clip coefficient 0.2, value-loss coefficient 0.5, entropy coefficient 0, gradient clipping at 0.5.
- Observation and reward normalization with clipping (CleanRL defaults).
- Learning rate decays linearly to 0. Each run has 488 iterations, which is 999,424 environment steps.
- Gymnasium 0.29.1, MuJoCo v4 environments, CPU only.

### Score

The score R of a run is the mean episodic return of episodes ending in the final 10% of training. It was fixed before any run. Because the final 10% comes after every switch point, R measures behavior after the switch.

### Network

Separate actor and critic MLPs, each with two hidden layers of 64 tanh units. The policy is a Gaussian with a learned, state-independent log standard deviation.

| task | observation | action | actor | critic | total | Muon-managed | AdamW-managed (Muon runs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| HalfCheetah-v4 | 17 | 6 | 5,708 | 5,377 | 11,085 | 8,192 | 2,893 |
| Hopper-v4 | 11 | 3 | 5,126 | 4,993 | 10,119 | 8,192 | 1,927 |

In Muon runs, Muon (`torch.optim.Muon`) updates the two 64×64 hidden weight matrices (`critic.2.weight`, `actor_mean.2.weight`). AdamW updates all other parameters.

### Optimizers and learning rates

Chosen in a stage-1 learning-rate search on HalfCheetah seed 1 (see below).

| optimizer | learning rate | other settings |
|---|---|---|
| Adam (reference) | 3e-4 | eps 1e-5 |
| SGD | 1e-2 | momentum 0.9 |
| RMSProp | 3e-4 | alpha 0.99, eps 1e-5 |
| Lion | 1e-4 | betas 0.9 / 0.99, weight decay 0 |
| Muon | 5e-3 | AdamW 3e-4 on the remaining parameters |

## Stages 0-2: baseline and fixed optimizers

Stages 0 to 2 used 53 full-length runs: the baseline (stage 0), a learning-rate search (stage 1) and a fixed-optimizer comparison on 3 seeds (stage 2).

**Baseline reproduction.** Our Adam runs are comparable to CleanRL's documented results. CleanRL's documentation does not state exactly how its figure is aggregated, so the match is approximate.

| task | ours (3 seeds, mean ± sd) | CleanRL documented |
|---|---|---|
| HalfCheetah-v4 | 1516.4 ± 76.3 | 1442.64 ± 46.03 |
| Hopper-v4 | 2340.0 ± 190.6 | 2382.86 ± 271.74 |

Figures: `plots/baseline_HalfCheetah-v4.png`, `plots/baseline_Hopper-v4.png`.

**Fixed optimizers (stage 2), score R, mean ± sd over seeds 1-3:**

| optimizer | learning rate | HalfCheetah | Hopper |
|---|---|---|---|
| Adam (reference) | 3e-4 | 1516.4 ± 76.3 | 2340.0 ± 190.6 |
| Adam (rule choice) | 1e-4 | 1631.2 ± 972.2 | 2174.6 ± 325.2 |
| SGD | 1e-2 | 1476.7 ± 116.0 | 1293.7 ± 412.0 |
| RMSProp | 3e-4 | 2407.4 ± 892.2 | 2010.7 ± 373.4 |
| Lion | 1e-4 | 1940.0 ± 737.1 | 2459.2 ± 642.3 |
| Muon | 5e-3 | 1390.1 ± 152.3 | 1674.8 ± 1234.4 |

- No fixed optimizer reliably beats default Adam with 3 seeds. Higher means come with much wider seed spread.
- Rankings differ between tasks. This is task dependence of fixed choices, separate from the question of training phases.
- Learning rates chosen on a single seed misled us twice (Adam 1e-4 and RMSProp).

Figures: `plots/optimizer_comparison.png`, `plots/lr_search_HalfCheetah-v4.png`.

## Oracle switching design

### Arms

For each seed we train one Adam source run and save checkpoints after iterations 48, 146, 244 and 341 (10, 30, 50 and 70% of training). From each checkpoint we continue to iteration 488 with six arms:

- **SGD, RMSProp, Lion, Muon:** fresh optimizer state.
- **Adam reset:** Adam with fresh state. This control separates the effect of changing the optimizer from the effect of discarding Adam's moment estimates.
- **Adam carry:** Adam with its saved state. It must reproduce the source run exactly, which checks the resume machinery.

### What changes at a switch

A switch at iteration K changes three things: the optimizer, its state (fresh for every arm except Adam carry), and its learning rate, which becomes the target's own rate η. The relative decay is kept, so the new learning rate at iteration k is η(1 − (k − 1)/488) and the first post-switch rate is η(1 − K/488). Network weights, normalization statistics and simulator state carry over unchanged.

### Exact resume

A checkpoint stores the network weights, optimizer state, observation and reward normalizer statistics, the full MuJoCo state, the environment RNG, the episode step counter, the last observation and all RNG states. On every machine, resumed Adam had to match uninterrupted Adam on every logged training quantity and every rollout before any oracle run.

### Effect and decision rules

The paired effect of target o at switch point p on seed s is Δ(o, p, s) = R(o, p, s) − R(Adam source, s). We also report effects relative to Adam reset.

- **Screening labels (Blocks A and C):** promising if Δ > 0 on all 3 seeds and mean Δ ≥ +150; harmful if Δ < 0 on all 3 seeds and mean Δ ≤ −150; otherwise inconclusive. 150 is about twice Adam's seed standard deviation on HalfCheetah (76.3).
- **Phase rule (Blocks A and C):** "o is better at p1 than at p2" requires the paired difference to have the same sign on all 3 seeds and |mean| ≥ 150. There are 6 comparisons per target and 30 per task. This is a screening rule, not a significance test.
- **Block B confirmation:** Δ > 0 on all 5 held-out seeds (one-sided exact sign test, p = 1/32 = 0.031), reported with a 95% percentile bootstrap CI of the mean (10,000 resamples, seed 0).

### Validity checks

Before any score was viewed, every block passed four checks:

1. Every run has the expected number of iterations, with finite values and all signals present.
2. All arms share an identical first rollout after the switch.
3. Adam carry is identical to its source on every logged training quantity (timing logs excluded) and every rollout.
4. Any failing seed is investigated and rerun, never analyzed as is.

All checks were also re-run independently from the raw run files.

### Blocks

| block | task | seeds | design | machine |
|---|---|---|---|---|
| A | HalfCheetah-v4 | 1-3 | 4 points × 6 arms, 72 continuations | Windows laptop, 16 threads, MuJoCo 3.16.0 |
| C | Hopper-v4 | 1-3 | 4 points × 6 arms, 72 continuations | Apple-silicon Mac, 4 threads, MuJoCo 3.17.0 |
| B | HalfCheetah-v4 | 6-10 (held out) | 50% only: Muon (primary), Lion (secondary), Adam reset; Adam carry on seed 6; 16 continuations | Windows desktop, 16 threads |
| RQ2 | HalfCheetah-v4 | 6-10 (held out) | 5 Muon runs at the rule's switch point (30%) | Windows desktop, 16 threads |

Each block ran on one machine with one code version. Comparisons are paired within a seed, so machine differences do not enter the deltas, but they do differ between blocks and tasks.

## Results: screening (Blocks A and C)

Figure: `plots/oracle/oracle_delta.pdf` (Figure 1). Effects relative to Adam reset: `plots/oracle/oracle_delta_vs_reset.pdf`.

![Figure 1](plots/oracle/oracle_delta.png)

### Block A (HalfCheetah, seeds 1-3)

Mean Δ vs the Adam source (sd in brackets). No cell reached a screening label.

| target | 10% | 30% | 50% | 70% |
|---|---|---|---|---|
| SGD | −52.8 (114.1) | −5.8 (66.9) | +20.8 (10.3) | −31.6 (30.1) |
| RMSProp | −73.1 (64.6) | −48.0 (33.9) | −14.0 (21.9) | +1.2 (5.5) |
| Lion | +112.9 (31.3) | +93.3 (47.4) | +81.9 (11.7) | +17.0 (34.6) |
| Muon | −97.0 (33.2) | +79.2 (59.9) | +114.5 (11.1) | +77.5 (11.1) |
| Adam reset | +3.1 (37.2) | +2.4 (12.5) | −31.2 (32.1) | −35.5 (66.6) |

- The phase rule passed 3 times, all for Muon: switching at 10% was worse than switching at 30, 50 or 70% on every seed (paired mean differences −176.2, −211.5, −174.5).
- Relative to Adam reset, Muon at 50% and 70% was +145.7 and +113.0.
- The Block A Adam sources reproduce the stage-0 baseline scores exactly.

### Block C (Hopper, seeds 1-3)

Adam source scores: 2842.9, 2079.0, 2126.2.

- **Promising:** RMSProp at 30% (mean +481.2).
- **Harmful vs Adam:** SGD at 50% (−528.0) and 70% (−445.0); RMSProp at 50% (−456.4) and 70% (−549.2).
- Relative to Adam reset, the 70% labels are not clearly worse (SGD +22.0, RMSProp −82.2), while the 50% cases stay worse (−404.7, −333.2).
- Muon was negative at every point (−441.5, −299.0, −212.3, −165.8).
- The phase rule passed 9 times: SGD 10% > 50%, 30% > 50%, 30% > 70%; RMSProp 30% > 10%, 10% > 50%, 10% > 70%, 30% > 50%, 30% > 70%; Muon 70% > 10%.
- Hopper is far noisier. Adam reset alone ranged from −1041.7 to +442.9, and seed standard deviations ranged from 123.9 to 662.8.

### Across tasks

Only "Muon is worse at 10% than at 70%" holds in direction on both tasks. The late Muon gain on HalfCheetah does not carry over to Hopper. For SGD and RMSProp, Hopper favors early switches, while HalfCheetah has no phase pass. The two tasks also differ in machine, thread count and MuJoCo version.

## Results: preregistered held-out test (Block B)

HalfCheetah, held-out seeds 6-10, switch at 50%. Adam source scores: 1454.8, 3453.4, 1473.6, 1355.9, 1305.5.

| target | Δ for seeds 6, 7, 8, 9, 10 | Δ > 0 | mean | 95% CI | vs Adam reset | result |
|---|---|---|---|---|---|---|
| Muon (primary) | +158.3, +466.6, +109.3, −111.8, +124.0 | 4/5 | +149.3 | [−10.6, 329.6] | +147.0 | not confirmed |
| Lion (secondary, exploratory) | +26.0, +219.9, +93.7, +78.5, +117.8 | 5/5 | +107.2 | [57.5, 166.4] | +104.9 | criterion met (exploratory) |
| Adam reset (control) | +8.1, +30.4, −12.2, −15.2, +0.1 | 3/5 | +2.3 | [−10.9, 17.4] | 0.0 | control |

- Muon did not meet the preregistered criterion.
- Lion met it, but its p = 0.031 would not survive a Bonferroni correction for two targets (0.0625), so we treat it as exploratory.
- Adam reset stayed near zero on average, which suggests that resetting optimizer state alone does not explain the mean gains.
- The seed 7 source is in a much higher-return regime and drives the largest deltas. Medians: Muon +124.0, Lion +93.7.
- Block B tested 50% only, so the phase comparison from Block A was not tested on held-out seeds.

![Figure 2](plots/oracle/blockB_rq2.png)

Figure: `plots/oracle/blockB_rq2.pdf` (Figure 2: (a) held-out deltas, (b) RQ2 signal vs threshold). Error bars in panel (a) are ±1 sd across seeds; the confidence intervals are in the table above.

## Results: RQ2 switching rule

### Rule (frozen in commit `4936242`)

- One logged signal, one threshold, checked only at the four checkpoints.
- The signal at checkpoint k is the mean of that signal over iterations k − 9 to k of the Adam source, so it uses no future data.
- Switch Adam → Muon (same settings as the oracle Muon arm) at the first checkpoint where the signal crosses the threshold. If it never crosses by 70%, stay on Adam.

### Selection (Block A, seeds 1-3 only)

The selection target was to separate the 10% checkpoint (Muon below Adam on all 3 seeds) from the 30% checkpoint (the earliest point with Muon above Adam on all 3). Score = gap between the closest 10% and 30% values divided by the pooled within-group sd. Threshold = midpoint of the closest values.

| candidate signal | separated | score | Spearman with checkpoint |
|---|---|---:|---:|
| explained variance | yes | 1.615 | −0.864 |
| policy entropy | yes | 11.552 | −0.928 |
| approximate KL | yes | 7.274 | +0.281 |
| gradient norm | yes | 15.660 | +0.928 |
| **update norm** | yes | **16.111** | **−0.972** |

Selected: `signals/update_norm`, switch when below 0.520433884859085. The update norm is the L2 norm of the total change in all network parameters over one PPO update phase. The selection was reproduced independently on a second machine with an identical result. The freeze deadline was moved from 28 to 30 November before any held-out result was seen; this is recorded as a deviation in the preregistration.

### Held-out results (seeds 6-10)

The update norm was 0.62 to 0.68 at 10% and 0.39 to 0.45 at 30% on every held-out seed, so the rule switched at 30% on all five. It also chose 30% on all three development seeds, as selected.

| seed | rule Δ (Muon at 30%) | fixed Δ (Muon at 50%) | rule − fixed |
|---|---:|---:|---:|
| 6 | +135.4 | +158.3 | −22.9 |
| 7 | −29.2 | +466.6 | −495.9 |
| 8 | +77.7 | +109.3 | −31.6 |
| 9 | +78.0 | −111.8 | +189.8 |
| 10 | +145.4 | +124.0 | +21.5 |

- **Primary** (rule beats no-switch Adam on all 5): 4/5, mean +81.5, median +78.0. Not confirmed.
- **Secondary, descriptive** (rule vs fixed Muon at 50%): 2/5, mean −67.8, median −22.9. Not distinguishable. This design cannot test equivalence.
- No interval was preregistered for RQ2, so none is reported.

The selection target was defined by time (10% vs 30%), so any signal that changes steadily with training could qualify. The update norm was the most time-like candidate. A plausible but untested explanation is that update size follows the decaying learning rate. The rule therefore behaved like a fixed 30% schedule.

## What we can and cannot claim

We can say:

- The baseline was reproduced, and the fixed-optimizer comparison shows that single-seed learning-rate choices can mislead.
- The checkpoint, resume and switching protocol was verified to be exact, and the held-out design was preregistered.
- In screening, switching to Muon at 10% on HalfCheetah was worse than switching later, and Lion and later Muon switches tended to sit above Adam. On Hopper, effects were task-specific and noisy.
- On held-out seeds, Muon at 50% was positive on 4 of 5 (not confirmed) and Lion at 50% on 5 of 5 (exploratory). Adam reset stayed near zero.
- For RQ2, the rule reduced to a fixed 30% schedule, and 30% vs 50% was not distinguishable with 5 seeds.

We do not claim that any switch significantly improves PPO, that Muon or Lion is confirmed to help, that the rule senses training phases, that the results generalize beyond these two tasks, or that task differences are purely task effects.

## Failure cases and sensitivity

**Failure cases**

- Switching to Muon early (10%) hurt relative to later switches on HalfCheetah.
- On Hopper, late SGD and RMSProp switches were harmful relative to Adam, though the 70% cases were not clearly worse than Adam reset.
- One held-out seed (seed 7) is in a high-return regime and dominates the means.
- The RQ2 rule collapsed to a clock.
- Single-seed learning-rate choices misled us twice.
- Engineering: one interrupted source run was recovered (its first 50 iterations were identical), and a Muon naming bug in stage 1 was fixed.

**Sensitivity and ablations**

- State reset: Adam reset separates the optimizer change from discarding optimizer state (`plots/oracle/oracle_delta_vs_reset.pdf`).
- Switch point: four switch points per target.
- Learning rate: stage-1 search (`plots/lr_search_HalfCheetah-v4.png`).
- Task: HalfCheetah vs Hopper.
- Seed: medians and the seed 7 regime.
- Exactness: Adam carry.

## Limitations and future work

**Limitations**

- Two MuJoCo tasks, 3 screening seeds and 5 held-out seeds.
- Four coarse switch points.
- Default CleanRL hyperparameters; learning rates tuned on HalfCheetah and reused on Hopper.
- The tasks ran on different machines, thread counts and MuJoCo versions.
- A switch changes the optimizer, its state and its learning rate together. We did not run a control that stays on Adam with a different learning rate after the switch, so the optimizer and the step-size change cannot be fully separated.
- The actor and critic were always switched together.

**Future work**

- More held-out seeds (10 or more) with robust statistics such as IQM and bootstrap intervals, including a preregistered Lion test.
- A finer grid of switch points between 10% and 30%.
- Test signals where phase timing varies (other learning-rate schedules and tasks) to separate training phase from elapsed time.
- An Adam control with a changed learning rate at the switch, and switching the actor and critic separately.
- Warm starts that carry compatible optimizer state, gradual interpolation between optimizers, more tasks (Walker2d, Ant), and LLM RL (GRPO).

## Repository layout

```
src/optswitch/ppo.py          PPO training with optimizer choice, signal logging, checkpoints and resume
src/optswitch/optimizers.py   optimizer construction (hybrid Muon + AdamW)
src/optswitch/ckpt_utils.py   exact save and restore of environment and RNG state
analysis/run_oracle_block.py  runs oracle continuations for complete seed blocks
analysis/check_run.py, check_rollouts.py, compare_runs.py, compare_checkpoints.py   validity checks
analysis/oracle_summary.py    preregistered summaries for Blocks A, B and C
analysis/rq2_rule.py          RQ2 signal selection and application
analysis/rq2_analysis.py      RQ2 held-out analysis
analysis/plot_oracle.py, plot_blockB_rq2.py, summarize_runs.py   figures and stage 0-2 summaries
results/                      result tables and summaries used in the report
plots/                        all figures
docs/                         setup guide, machine validation and the three preregistrations
```

## Reproducing

Setup instructions are in `docs/SETUP.md`: Python 3.10, PyTorch 2.9 or newer (for `torch.optim.Muon`), Gymnasium 0.29.1 with MuJoCo, NumPy below 2.

A single training run:

```
python src/optswitch/ppo.py --env-id HalfCheetah-v4 --seed 1 --optimizer adam
```

Oracle blocks, summaries and figures (see the header of each script for all options):

```
python analysis/run_oracle_block.py --env HalfCheetah-v4 --points 50 --seeds 1 2 3 --make-sources
python analysis/oracle_summary.py runs_oracle --block A
python analysis/plot_oracle.py
python analysis/rq2_rule.py select --root runs_oracle --out results/rq2_selection.json
python analysis/rq2_analysis.py runs_oracle --selection results/rq2_selection.json --freeze-commit 4936242
python analysis/plot_blockB_rq2.py
```

`run_oracle_block.py` is a dry run unless you add `--run-after-approval`. A full 1M-step run takes about 40 to 60 minutes on a laptop CPU (Muon about 2.5 times longer). Run folders (`runs/`, `runs_oracle/`) are too large for GitHub and are kept outside the repository.

## Preregistration and key commits

The analysis rules were written and committed before the corresponding scores existed:

- `docs/pilot_preregistration.md`: the 50% pilot
- `docs/oracle_preregistration.md`: the oracle design, screening labels, phase rule and Block B confirmation criterion
- `docs/rq2_preregistration.md`: the RQ2 rule, frozen in commit `4936242`

| commit | content |
|---|---|
| `e0afa65` | Block A results |
| `05c910a` | Block C results |
| `861099b` | Figures for Blocks A and C |
| `4936242` | RQ2 freeze |
| `69fc861` | Block B results |
| `1fb74fe` | RQ2 held-out analysis |
| `5d1bff1` | Block B and RQ2 figure (final) |

## Acknowledgments

The training code builds on CleanRL's `ppo_continuous_action.py` (Huang et al., 2022).

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
2. S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, and J. G. M. Araújo, "CleanRL: High-quality single-file implementations of deep reinforcement learning algorithms," JMLR, vol. 23, no. 274, pp. 1-18, 2022.
3. B. Ellis, M. T. Jackson, A. Lupu, A. D. Goldie, M. Fellows, S. Whiteson, and J. Foerster, "Adam on local time: Addressing nonstationarity in RL with relative Adam timesteps," NeurIPS, 2024.
4. N. S. Keskar and R. Socher, "Improving generalization performance by switching from Adam to SGD," arXiv:1712.07628, 2017.
5. A. K. Pandey, U. Chaturvedi, A. Rana, and G. K. Nedanuri, "AOS: Adaptive optimizer switching via training-state signals for faster convergence and better generalization," arXiv:2608.01997, 2026.
6. C. Fan, G. Liu, M. Hong, R. R. Kompella, and S. Liu, "Rethinking Muon beyond pretraining: Spectral failures and high-pass remedies for VLA and RLVR," arXiv:2605.19282, 2026.
7. K. Jordan, Y. Jin, V. Boza, J. You, F. Cesista, L. Newhouse, and J. Bernstein, "Muon: An optimizer for hidden layers in neural networks," 2024.
8. X. Chen et al., "Symbolic discovery of optimization algorithms," NeurIPS, 2023.
9. E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," IROS, 2012.
10. M. Towers et al., "Gymnasium: A standard interface for reinforcement learning environments," NeurIPS Datasets and Benchmarks Track, 2025.
11. R. Agarwal, M. Schwarzer, P. S. Castro, A. C. Courville, and M. G. Bellemare, "Deep reinforcement learning at the edge of the statistical precipice," NeurIPS, 2021.
