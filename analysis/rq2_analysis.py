# rq2 held-out analysis, exactly as in docs/rq2_preregistration.md
#   python analysis/rq2_analysis.py runs_oracle --selection results/rq2_selection.json --freeze-commit HASH
# run only after the rule's extra muon runs (if any) have passed the runner's validity checks.
# reads the chosen signal and the episodic returns of block B (seeds 6-10).
import argparse
import os
import sys

import numpy as np

import rq2_rule as rule
from compare_runs import find_run, load


def score(run):
    # same rule as oracle_summary.py: episodes at or after 90% of the last step
    vals = load(run).get('charts/episodic_return', [])
    if not vals:
        sys.exit(f'no episodic returns in {run}')
    steps = np.array([s for s, _ in vals])
    v = np.array([x for _, x in vals])
    return float(np.nanmean(v[steps >= steps.max() * 0.9]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--selection', required=True)
    ap.add_argument('--freeze-commit', help='hash of the freeze commit (required unless --test)')
    ap.add_argument('--test', action='store_true', help='testing only: skip the freeze check')
    ap.add_argument('--test-iters', type=int, default=rule.N_ITER)
    a = ap.parse_args()

    if not a.test:
        if not a.freeze_commit:
            sys.exit('give --freeze-commit')
        head = rule.check_freeze(a.freeze_commit, a.selection)
        # this script must be frozen too
        me = os.path.relpath(os.path.abspath(__file__)).replace(os.sep, '/')
        if rule.git('cat-file', '-e', f'{head}:{me}')[0] != 0 or rule.git('diff', '--quiet', head, '--', me)[0] != 0 \
                or rule.git('diff', '--quiet', head, 'HEAD', '--', me)[0] != 0:
            sys.exit(f'{me} is not in the freeze commit or has changed since')
    else:
        head = 'TEST'
    sel = rule.json.load(open(a.selection, encoding='utf-8'))
    c = sel['chosen']
    if c is None:
        sys.exit('no rule was selected (negative result); nothing to analyse')
    iters = {p: rule.ckpt_iter(p, a.test_iters) for p in rule.POINTS}

    print(f"rq2 held-out analysis ({'TEST' if a.test else 'frozen'}), rule from commit {head[:7]}: {c['tag']} "
          f"{'>' if c['direction'] == 'up' else '<'} {c['threshold']:.6g}")
    print(f"  {'seed':>4} {'rule':>9} {'source':>9} {'rule run':>9} {'delta':>8} {'fixed 50%':>9} {'delta50':>8} {'rule-50':>8}")
    d_rule, d_diff, chosen = [], [], []
    for seed in rule.HELDOUT_SEEDS:
        base = os.path.join(a.root, f'HalfCheetah_s{seed}')
        src = rule.source_run(a.root, seed)
        if not a.test:
            rule.check_source(src, seed)
        series = rule.load_tags(src, [c['tag']])[0][c['tag']]
        pt = rule.rule_point({p: rule.signal(series, iters[p], c['window']) for p in rule.POINTS}, c['direction'], c['threshold'])
        s_src = score(src)
        if pt is None:
            s_rule = s_src  # no switch: the adam source is the rule's run
        else:
            path = os.path.join(base, f'at{pt}_muon', 'runs')
            if not os.path.isdir(path):
                sys.exit(f'seed {seed}: rule picks {pt}% but {path} is missing; run and validate it first')
            s_rule = score(find_run(path))
        s50 = score(find_run(os.path.join(base, 'at50_muon', 'runs')))
        d_rule.append(s_rule - s_src)
        d_diff.append(s_rule - s50)
        chosen.append(pt)
        print(f"  {seed:>4} {str(pt) + '%' if pt else 'no switch':>9} {s_src:9.1f} {s_rule:9.1f} {s_rule - s_src:+8.1f} "
              f"{s50:9.1f} {s50 - s_src:+8.1f} {s_rule - s50:+8.1f}")

    d_rule, d_diff = np.array(d_rule), np.array(d_diff)
    n = len(d_rule)
    pos = int((d_rule > 0).sum())  # zero counts as a failure
    better = int((d_diff > 0).sum())
    print(f"\nchosen points: " + ', '.join(f"{p}%: {chosen.count(p)}" if p else f"no switch: {chosen.count(p)}"
                                         for p in sorted(set(chosen), key=lambda x: (x is None, x))))
    if len(set(chosen)) == 1:
        print('  the rule picked the same point on every seed: it behaves like a fixed schedule')
    print(f"primary: rule delta vs adam > 0 on {pos}/{n} seeds, mean {d_rule.mean():+.1f} -> "
          + ('confirmed (one-sided exact sign test p = 1/32)' if pos == n == 5 else 'not confirmed'))
    print(f"secondary: rule minus fixed 50% > 0 on {better}/{n} seeds, mean {d_diff.mean():+.1f} -> "
          + ('rule better than fixed 50%' if better == n == 5 else 'not distinguishable'))
    if pos < 5 or better < 5:
        print('not confirmed is not evidence of equivalence; this design cannot test equivalence.')


if __name__ == '__main__':
    main()
