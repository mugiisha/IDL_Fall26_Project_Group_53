# RQ2 preregistration: checkpoint-gated Adam -> Muon switch (HalfCheetah)

Status: frozen. Binding from the commit that adds this file together with
`analysis/rq2_rule.py`, `analysis/rq2_analysis.py` and the block A output
(`results/rq2_selection.json`, `.txt`). Written 27 Nov 2026 from the proposal of 24 Nov and
revised the same day after comments from Razan's review. Frozen by Razan on 30 Nov 2026.
Team review of this preregistration is pending; no team approval has been recorded.
Before the freeze: block B (seeds 6-10, 50%) was validated by Claude on 27 Nov with no returns
or signals viewed. The block A selection was run by Claude and reproduced independently on
Razan's laptop with the same script (sha256 d696da43...bd30); the two selection JSON files were
identical. No block B return or signal had been looked at.

## Question
Can one causal training signal, checked only at the existing checkpoints, decide when to
switch PPO from Adam to Muon on HalfCheetah-v4, and does the rule avoid the harmful early
switch on held-out seeds?

## Order of operations
1. Nobody views block B returns or signals until the freeze commit exists.
2. `rq2_rule.py select` runs on block A sources only (seeds 1-3). The script opens no other seed.
3. Freeze commit: this file, `rq2_rule.py`, `rq2_analysis.py` and the selection output, in one
   commit. Its hash is recorded (handoff and team chat) and is the rule's identity.
4. Then the preregistered block B oracle summary, and
   `rq2_rule.py apply --freeze-commit HASH` on seeds 6-10. The script refuses to run unless:
   it is run from the repo root; HASH exists and is an ancestor of HEAD; the selection file,
   the script and this file are all in HASH and identical to HASH both in HEAD and in the
   working tree (compared by git, so Windows line endings do not matter); and the selection
   records the hash of this same script (line endings normalised).
   The held-out analysis is `rq2_analysis.py ROOT --selection results/rq2_selection.json
   --freeze-commit HASH`. It recomputes the rule's point per seed with the same code, refuses to
   run unless the same checks pass and it is itself unchanged since HASH, and refuses if a run
   the rule needs is missing. It is run only after any extra Muon runs have passed the runner's
   validity checks.
5. If step 3 is not done by the end of 28 Nov 2026, RQ2 is dropped as a held-out test and
   only step 4's oracle summary runs. (Extended to 30 Nov 2026; see Deviations.)

## Rule
- Decision points: checkpoints at 10/30/50/70% (iterations 48/146/244/341 of 488).
- Signal s at a checkpoint k: mean of one logged tag over iterations k-9..k of the Adam source
  (all logged before the checkpoint, so no future data).
- Switch to Muon (muon-lr 5e-3, AdamW 3e-4 elsewhere, fresh state, as the oracle muon arm) at
  the first checkpoint where s crosses the threshold strictly (s > t for "up", s < t for
  "down"). No crossing by 70%: no switch (Adam to the end).

## Selection (block A seeds 1-3 only)
- Candidates in this order: losses/explained_variance, signals/entropy_mean,
  signals/approx_kl_mean, signals/grad_norm_mean, signals/update_norm.
- A candidate qualifies only if its 10% values and 30% values are perfectly separated across
  the 3 seeds (all 30% values above all 10% values, or all below). 30% is the earliest point
  where Muon was positive on all 3 block A seeds; 10% is where it was negative on all 3.
- Score = gap between the closest 10% and 30% values / pooled within-group sd
  (sqrt of the mean of the two ddof-1 variances).
- Zero pooled sd: if both groups are constant and the gap is positive, the separation is
  perfect and the score is infinite (recorded as "inf" in the JSON, flag `zero_sd`). If the gap
  is zero the candidate does not separate (strict inequality). Undefined Spearman (a constant
  signal) is recorded as null.
- Highest score wins. Scores equal to 1 part in 10^6 (event files are float32), including two
  infinite scores, go to the earlier candidate.
- Threshold = midpoint of the closest 10% and 30% values; direction from the data.
- Recorded: all 12 values per candidate (4 points x 3 seeds), scores, thresholds, and
  Spearman correlation of each candidate with the switch point (time-proxy diagnostic).
- No qualifying candidate: RQ2 stops and is reported as a negative result. Criteria are not
  changed.

## Held-out evaluation (block B seeds 6-10, Amir's machine)
- The rule picks a point per seed from that seed's Adam source (chosen tag only).
- Fixed-schedule baseline: Muon at 50% (best block A mean; already run in block B).
- Extra runs: Muon at the rule's point where it is not 50% (at most 5, existing runner
  `--arms muon`, same machine, 16 threads, same validity checks). None if the rule picks 50%
  or no switch (no-switch seeds use the Adam source itself: delta 0).
- The optional Muon-at-10% replication arm is excluded (decided 27 Nov, workload).

## Analysis
- Primary: the rule is confirmed only if its delta vs the Adam source is strictly > 0 on all
  5 seeds (one-sided exact sign test, p = 1/32). A delta of exactly 0 (for example a seed where
  the rule does not switch) counts as a failure, not a success.
- Secondary, descriptive: rule minus fixed 50%, paired by seed (mean, per seed). A claim that
  the rule beats the fixed schedule needs strictly > 0 on all 5 seeds; zeros (seeds where the
  rule picks 50%, so both arms are the same run) count against it.
- Failing either test is reported as "not confirmed". It is never read as evidence that the
  rule and the comparison are equivalent; this design cannot test equivalence.
- Reported: how many seeds chose each point. If every seed picks the same point, the rule is
  described as behaving like a fixed schedule.

## What it can and cannot show
Can show: a causal, preregistered one-signal rule is feasible, and whether it avoids the early
switch and keeps the Muon gain on unseen seeds. Cannot show: that it beats a good fixed
schedule; transfer to Hopper or other tasks.

Time-proxy limitation. The selection target is itself defined by time (10% vs 30% of
training). Any signal that rises or falls steadily with training progress will separate these
points and qualify, whether or not it measures a training phase. A held-out success therefore
does not show that the rule senses a phase: it may be a noisy clock. The Spearman correlation
with the switch point is reported as a diagnostic only (it is not a selection criterion); a
value near +-1 means the chosen signal is close to monotone in time. If the rule picks the same
point on every held-out seed, it is described as equivalent in behaviour to a fixed time
schedule. Distinguishing phase from time would need runs whose phase timing differs (for
example other learning rates or tasks), which are out of scope.

## Limitations
3 selection seeds; 4 coarse decision points; one task; one target optimiser; the rule and the
fixed baseline are both chosen on seeds 1-3; the threshold sits between only 6 values.

## Stopping
1. No qualifying candidate: stop, negative result.
2. No freeze commit by the end of 28 Nov 2026: stop RQ2; run the block B oracle summary alone.
   (Internal deadline extended to 30 Nov 2026; see Deviations.)
3. The rule is never edited after the freeze commit; seeds 6-10 are never used to choose or
   tune it. Any deviation is logged below with a date.
4. Extra runs failing validation: rerun once under the recovery rules; if still failing, report.

## Data handling
`rq2_rule.py` reads event files record by record and keeps only the requested tags. Every
other record, episodic returns included, is parsed only to read its tag and is dropped at once:
it is never stored, written or printed. (The file has to be read in full because records of all
tags are interleaved.) `select` opens only the seed 1-3 sources; `apply` reads only the chosen
tag of the seed 6-10 sources. Tested 27 Nov on synthetic runs and on non-held-out runs from
Amir's machine validation (seeds 91/92): values identical to TensorBoard's EventAccumulator.

## Deviations
1. 30 Nov 2026, freeze deadline. The internal deadline for the freeze commit (end of 28 Nov) was
   missed. Razan decided on 30 Nov to continue RQ2 rather than drop it. At that time all
   technical preparation and the independent reproduction of the selection were complete, and,
   to the best of the team's knowledge, no block B return or signal had been viewed by anyone.
   The deadline was internal and had no scientific role: it limited time spent, not data seen.
   Nothing else changed: the selected rule (signals/update_norm, 10-iteration mean
   < 0.520433884859085), the selection seeds 1-3, the held-out seeds 6-10, the fixed Muon 50%
   baseline, the excluded 10% arm and every statistical criterion are as above.
2. 30 Nov 2026, analysis script. `analysis/rq2_analysis.py` was added to the freeze package so
   the analysis is frozen as well as the rule. It implements the Analysis section exactly
   (zero deltas count as failures). It was tested on synthetic runs only.
