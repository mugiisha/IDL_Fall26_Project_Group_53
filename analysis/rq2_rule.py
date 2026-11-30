# RQ2: one signal, one threshold, checkpoint-gated adam -> muon switch (see docs/rq2_preregistration.md)
#
# select: pick signal + threshold from block A sources, seeds 1-3 only
#   python analysis/rq2_rule.py select --root runs_oracle --out results/rq2_selection.json
# apply: use the frozen selection on the block B sources (seeds 6-10); refuses unless the freeze checks pass
#   python analysis/rq2_rule.py apply --root runs_oracle --selection results/rq2_selection.json --freeze-commit HASH
#
# event files are read record by record and only the requested tags are kept.
# other records, returns included, are dropped as soon as their tag is read; never stored or printed.
import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

NUM_STEPS = 2048
N_ITER = 488
POINTS = [10, 30, 50, 70]
WINDOW = 10
CANDIDATES = ['losses/explained_variance', 'signals/entropy_mean', 'signals/approx_kl_mean',
              'signals/grad_norm_mean', 'signals/update_norm']
SELECT_SEEDS = [1, 2, 3]
HELDOUT_SEEDS = [6, 7, 8, 9, 10]
ENV = 'HalfCheetah-v4'


def ckpt_iter(point, n_iter):
    # same rounding as ppo.py
    return int(point / 100 * n_iter)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(path):
    # same hash on windows and linux checkouts
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def source_run(root, seed):
    runs = glob.glob(os.path.join(root, f'HalfCheetah_s{seed}', 'source', 'runs', '*'))
    if len(runs) != 1:
        sys.exit(f'seed {seed}: expected one source run, found {len(runs)}')
    return runs[0]


def check_source(run, seed):
    info = json.load(open(os.path.join(run, 'run_info.json'), encoding='utf-8'))
    a = info['args']
    ok = (a['env_id'] == ENV and a['seed'] == seed and a['optimizer'] == 'adam'
          and a['learning_rate'] == 0.0003 and a['total_timesteps'] == 1000000
          and a.get('resume_from') is None and info['git_dirty'] is False)
    if not ok:
        sys.exit(f'{run}: not a clean adam source for seed {seed}')
    return info['git_commit']


def load_tags(run, tags):
    # reads the event file record by record and keeps only the requested tags;
    # every other record (returns included) is dropped as soon as it is read, never stored
    files = glob.glob(os.path.join(run, 'events.out.tfevents.*'))
    if len(files) != 1:
        sys.exit(f'{run}: expected one event file, found {len(files)}')
    wanted = set(tags)
    out = {t: {} for t in tags}
    for event in LegacyEventFileLoader(files[0]).Load():
        if not event.HasField('summary'):
            continue
        for v in event.summary.value:
            if v.tag not in wanted:
                continue
            if not v.HasField('simple_value'):
                sys.exit(f'{run}: {v.tag} is not a plain scalar')
            if event.step in out[v.tag]:
                sys.exit(f'{run}: {v.tag} logged twice at step {event.step}')
            out[v.tag][event.step] = float(v.simple_value)
    for t in tags:
        if not out[t]:
            sys.exit(f'{run}: missing tag {t}')
    return out, sha256(files[0])


def signal(series, k, window):
    # mean over iterations k-window+1 .. k, all logged before the checkpoint at k
    steps = [i * NUM_STEPS for i in range(k - window + 1, k + 1)]
    if steps[0] <= 0 or any(s not in series for s in steps):
        sys.exit(f'window for iteration {k} is incomplete')
    vals = [series[s] for s in steps]
    if not all(math.isfinite(v) for v in vals):
        sys.exit(f'non-finite value in window for iteration {k}')
    return float(np.mean(vals))


def ranks(x):
    # average ranks, ties shared
    x = np.asarray(x, dtype=float)
    order = x.argsort(kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        idx = x == v
        r[idx] = r[idx].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def separation(v10, v30):
    # perfect separation of the 10% and 30% values, gap scaled by the pooled within-group sd
    v10, v30 = np.asarray(v10), np.asarray(v30)
    if v30.min() > v10.max():
        direction, gap, thr = 'up', v30.min() - v10.max(), (v30.min() + v10.max()) / 2
    elif v30.max() < v10.min():
        direction, gap, thr = 'down', v10.min() - v30.max(), (v30.max() + v10.min()) / 2
    else:
        return None
    # zero pooled sd with a positive gap counts as perfect separation: score is infinite
    sd = math.sqrt((v10.var(ddof=1) + v30.var(ddof=1)) / 2)
    score = gap / sd if sd > 0 else float('inf')
    return dict(direction=direction, gap=float(gap), pooled_sd=float(sd), score=float(score), threshold=float(thr),
                zero_sd=sd == 0)


def crossed(s, direction, thr):
    return s > thr if direction == 'up' else s < thr


def rule_point(values, direction, thr):
    # first checkpoint where the signal crosses; None means no switch
    for p in POINTS:
        if crossed(values[p], direction, thr):
            return p
    return None


def select(runs, n_iter, window, meta):
    iters = {p: ckpt_iter(p, n_iter) for p in POINTS}
    vals = {t: {} for t in CANDIDATES}
    for seed, run in runs.items():
        tags, _ = load_tags(run, CANDIDATES)
        for t in CANDIDATES:
            vals[t][seed] = {p: signal(tags[t], iters[p], window) for p in POINTS}
    seeds = list(runs)
    table = []
    for i, t in enumerate(CANDIDATES):
        v10 = [vals[t][s][10] for s in seeds]
        v30 = [vals[t][s][30] for s in seeds]
        sep = separation(v10, v30)
        xs = [p for s in seeds for p in POINTS]
        ys = [vals[t][s][p] for s in seeds for p in POINTS]
        table.append(dict(order=i, tag=t, separates=sep is not None, **(sep or {}), spearman_vs_point=spearman(xs, ys),
                          values={str(s): {str(p): vals[t][s][p] for p in POINTS} for s in seeds}))
    ok = [r for r in table if r['separates']]
    chosen = None
    if ok:
        # scores equal to 1 part in a million (event files are float32) go to the earlier candidate
        top = max(r['score'] for r in ok)
        best = min((r for r in ok if r['score'] >= top * (1 - 1e-6)), key=lambda r: r['order'])
        chosen = dict(tag=best['tag'], direction=best['direction'], threshold=best['threshold'], window=window,
                      in_sample_points={str(s): rule_point(vals[best['tag']][s], best['direction'], best['threshold'])
                                        for s in seeds})
    return dict(meta, n_iter=n_iter, window=window, checkpoint_iterations={str(p): k for p, k in iters.items()},
                candidates=table, chosen=chosen,
                result='selected' if chosen else 'no candidate separates 10% from 30% on all seeds: stop (negative result)')


def clean(x):
    # strict json: infinite score -> "inf", undefined spearman -> null
    if isinstance(x, float):
        return 'inf' if x == float('inf') else (None if math.isnan(x) else x)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def report(sel):
    lines = [f"rq2 selection ({sel['mode']}), seeds {sel['seeds']}, window {sel['window']} iterations, "
             f"checkpoints {sel['checkpoint_iterations']}"]
    for r in sel['candidates']:
        s = (f"{r['direction']:>4} gap {r['gap']:.4g} sd {r['pooled_sd']:.4g} score {float(r['score']):.3f} thr {r['threshold']:.6g}"
             if r['separates'] else 'does not separate')
        lines.append(f"  {r['order']} {r['tag']:<26} {s:<70} spearman vs time {r['spearman_vs_point']:+.3f}")
        for seed, v in r['values'].items():
            lines.append(f"      seed {seed}: " + '  '.join(f"{p}% {x:.6g}" for p, x in v.items()))
    c = sel['chosen']
    lines.append('chosen: ' + (f"{c['tag']}, switch when signal {'>' if c['direction'] == 'up' else '<'} {c['threshold']:.6g}; "
                               f"in-sample points {c['in_sample_points']}" if c else sel['result']))
    return '\n'.join(lines)


FROZEN = ['analysis/rq2_rule.py', 'docs/rq2_preregistration.md']


def git(*args):
    r = subprocess.run(['git', *args], capture_output=True)
    return r.returncode, r.stdout


def check_freeze(commit, selection):
    # the selection, this script and the prereg must match the freeze commit (git handles line endings),
    # the freeze commit must be in the history of HEAD, and the selection must come from this script
    top = git('rev-parse', '--show-toplevel')[1].decode().strip()
    if os.path.normcase(os.path.abspath(top)) != os.path.normcase(os.getcwd()):
        sys.exit('run from the repository root')
    code, full = git('rev-parse', '--verify', f'{commit}^{{commit}}')
    if code != 0:
        sys.exit(f'freeze commit {commit} not found')
    full = full.decode().strip()
    if git('merge-base', '--is-ancestor', full, 'HEAD')[0] != 0:
        sys.exit('freeze commit is not an ancestor of HEAD')
    paths = [os.path.relpath(os.path.abspath(p)).replace(os.sep, '/') for p in (selection, __file__)] + FROZEN
    for path in paths:
        if git('cat-file', '-e', f'{full}:{path}')[0] != 0:
            sys.exit(f'{path} is not in the freeze commit')
    # working tree and HEAD both identical to the freeze commit for these files
    if git('diff', '--quiet', full, '--', *paths)[0] != 0 or git('diff', '--quiet', full, 'HEAD', '--', *paths)[0] != 0:
        sys.exit('frozen files differ from the freeze commit')
    return full


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('--root', default='runs_oracle')
    s.add_argument('--out', required=True)
    s.add_argument('--test-runs', nargs=3, help='testing only: three run folders instead of block A')
    s.add_argument('--test-iters', type=int, default=N_ITER)
    s.add_argument('--test-window', type=int, default=WINDOW)
    a = sub.add_parser('apply')
    a.add_argument('--root', default='runs_oracle')
    a.add_argument('--selection', required=True)
    a.add_argument('--freeze-commit', help='hash of the freeze commit (required unless --test)')
    a.add_argument('--test', action='store_true', help='testing only: skip the git freeze check')
    a.add_argument('--test-iters', type=int, default=N_ITER)
    args = ap.parse_args()

    script_sha = text_sha256(os.path.abspath(__file__))
    if args.cmd == 'select':
        if args.test_runs:
            runs = {i + 1: r for i, r in enumerate(args.test_runs)}
            meta = dict(mode='TEST, not a preregistered result', seeds=list(runs), script_sha256=script_sha)
            n_iter, window = args.test_iters, args.test_window
        else:
            # block A only: seeds 6-10 are never opened here
            runs = {seed: source_run(args.root, seed) for seed in SELECT_SEEDS}
            commits = {seed: check_source(run, seed) for seed, run in runs.items()}
            meta = dict(mode='block A selection', seeds=SELECT_SEEDS, script_sha256=script_sha,
                        sources={str(k): os.path.basename(v) for k, v in runs.items()},
                        source_commits={str(k): v for k, v in commits.items()},
                        event_sha256={str(k): load_tags(v, [])[1] for k, v in runs.items()})
            n_iter, window = N_ITER, WINDOW
        sel = select(runs, n_iter, window, meta)
        text = report(sel)
        with open(args.out, 'x', encoding='utf-8') as f:
            json.dump(clean(sel), f, indent=1, allow_nan=False)
        with open(os.path.splitext(args.out)[0] + '.txt', 'x', encoding='utf-8') as f:
            f.write(text + '\n')
        print(text)
        return

    head = 'TEST'
    if not args.test:
        if not args.freeze_commit:
            sys.exit('give --freeze-commit')
        head = check_freeze(args.freeze_commit, args.selection)
    sel = json.load(open(args.selection, encoding='utf-8'))
    if not args.test:
        if sel['mode'] != 'block A selection':
            sys.exit('selection file is not the block A selection')
        if sel['script_sha256'] != script_sha:
            sys.exit('selection was made by a different version of this script')
    c = sel['chosen']
    if c is None:
        sys.exit('no rule was selected (negative result); nothing to apply')
    n_iter = args.test_iters if args.test else N_ITER
    iters = {p: ckpt_iter(p, n_iter) for p in POINTS}
    seeds = sel.get('test_seeds', HELDOUT_SEEDS) if args.test else HELDOUT_SEEDS
    print(f"rq2 apply ({'TEST' if args.test else 'held-out'}), rule from commit {head[:7]}: {c['tag']} "
          f"{'>' if c['direction'] == 'up' else '<'} {c['threshold']:.6g}, window {c['window']}")
    needed = []
    for seed in seeds:
        run = source_run(args.root, seed)
        if not args.test:
            check_source(run, seed)
        series = load_tags(run, [c['tag']])[0][c['tag']]
        v = {p: signal(series, iters[p], c['window']) for p in POINTS}
        pt = rule_point(v, c['direction'], c['threshold'])
        print(f"  seed {seed}: " + '  '.join(f"{p}% {x:.6g}" for p, x in v.items()) + f"  -> {pt if pt else 'no switch'}")
        if pt is not None and pt != 50:
            needed.append((seed, pt))
    print('extra muon runs needed: ' + (', '.join(f'seed {s} at {p}%' for s, p in needed) if needed else 'none'))


if __name__ == '__main__':
    main()
