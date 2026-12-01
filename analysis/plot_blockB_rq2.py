# block B and rq2 figure (held-out seeds 6-10), same style as plot_oracle.py
#   python analysis/plot_blockB_rq2.py
# reads results/oracle_blockB_halfcheetah.csv, results/rq2_heldout_analysis.txt, results/rq2_selection.json
# and, for the update_norm panel and the 30% scores, runs_oracle (seeds 6-10)
import csv
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import rq2_rule as rule
from rq2_analysis import score
from compare_runs import find_run

SEEDS = [6, 7, 8, 9, 10]
POINTS = [10, 30, 50, 70]
# palette slots 4-8, so held-out seeds never share a colour with seeds 1-3 in figure 1
STYLE = {6: ('#eda100', 'o'), 7: ('#e87ba4', 's'), 8: ('#008300', '^'), 9: ('#6250d6', 'p'), 10: ('#e34948', 'v')}
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3de'
ARMS = [('muon30', 'Muon 30%\n(RQ2 rule)'), ('muon', 'Muon 50%\n(fixed)'), ('lion', 'Lion 50%'), ('adam_reset', 'Adam reset\n50%')]


def main():
    root = 'runs_oracle'
    d = {a: {} for a, _ in ARMS}
    with open('results/oracle_blockB_halfcheetah.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['run'] in d and int(r['point']) == 50:
                d[r['run']][int(r['seed'])] = float(r['delta'])
    # 30% scores from the runs, checked against the committed rq2 output
    txt = open('results/rq2_heldout_analysis.txt', encoding='utf-8').read()
    for s in SEEDS:
        base = os.path.join(root, f'HalfCheetah_s{s}')
        delta = score(find_run(os.path.join(base, 'at30_muon', 'runs'))) - score(rule.source_run(root, s))
        m = re.search(rf'^\s*{s}\s+30%\s+\S+\s+\S+\s+([+-][\d.]+)', txt, re.M)
        if not m or abs(float(m.group(1)) - delta) > 0.051:
            raise SystemExit(f'seed {s}: 30% delta {delta:.2f} does not match results/rq2_heldout_analysis.txt')
        d['muon30'][s] = delta
    for a, _ in ARMS:
        if sorted(d[a]) != SEEDS:
            raise SystemExit(f'missing seeds for {a}: {sorted(d[a])}')

    sel = json.load(open('results/rq2_selection.json', encoding='utf-8'))
    c = sel['chosen']
    cand = [x for x in sel['candidates'] if x['tag'] == c['tag']][0]
    held = {}
    for s in SEEDS:
        series = rule.load_tags(rule.source_run(root, s), [c['tag']])[0][c['tag']]
        held[s] = [rule.signal(series, rule.ckpt_iter(p, rule.N_ITER), c['window']) for p in POINTS]

    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                         'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.labelcolor': INK, 'text.color': INK})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.75, 2.9), gridspec_kw={'width_ratios': [1.45, 1]})

    # (a) deltas per seed
    x = np.arange(len(ARMS))
    off = dict(zip(SEEDS, np.linspace(-0.16, 0.16, 5)))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    for s in SEEDS:
        col, mk = STYLE[s]
        y = [d[a][s] for a, _ in ARMS]
        ax.plot(x[:2] + off[s], y[:2], color=col, lw=0.7, alpha=0.5, zorder=2)  # paired 30% vs 50%
        ax.scatter(x + off[s], y, color=col, marker=mk, s=16, zorder=3, edgecolors='white', linewidths=0.5)
    table = []
    for i, (a, _) in enumerate(ARMS):
        v = np.array([d[a][s] for s in SEEDS])
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=INK, marker='D', ms=3.5, capsize=2.5, elinewidth=0.9, lw=0, zorder=4)
        ax.text(i, 1.0, f'{int((v > 0).sum())}/5 > 0', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=6.5, color=MUTED)
        table.append((a, *np.round(v, 1), int((v > 0).sum()), round(v.mean(), 1), round(v.std(ddof=1), 1)))
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in ARMS])
    ax.set_ylabel('Δ return vs Adam (no switch)')
    ax.set_title('(a) held-out seeds 6-10', pad=12)
    ax.spines[['top', 'right']].set_visible(False)

    # (b) the rq2 signal against its threshold
    bx.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    for s in ['1', '2', '3']:
        bx.plot(POINTS, [cand['values'][s][str(p)] for p in POINTS], color='#b4b2a9', lw=1, marker='o', ms=3, zorder=2)
    for s in SEEDS:
        col, mk = STYLE[s]
        bx.plot(POINTS, held[s], color=col, lw=0.8, marker=mk, ms=3.5, mec='white', mew=0.5, zorder=3)
    bx.axhline(c['threshold'], color=INK, ls='--', lw=0.9, zorder=1)
    bx.text(71, c['threshold'] + 0.01, f"threshold {c['threshold']:.3f}", ha='right', va='bottom', fontsize=6.5)
    bx.set_xticks(POINTS)
    bx.set_xticklabels([f'{p}%' for p in POINTS])
    bx.set_xlabel('checkpoint (fraction of training)')
    bx.set_ylabel('update norm, mean of 10 iterations')
    bx.set_title('(b) RQ2 signal: switch at first point below threshold', pad=12)
    bx.spines[['top', 'right']].set_visible(False)

    handles = [Line2D([], [], color=STYLE[s][0], marker=STYLE[s][1], lw=0, ms=4, label=f'seed {s}') for s in SEEDS]
    handles += [Line2D([], [], color='#b4b2a9', marker='o', ms=3, lw=1, label='seeds 1-3 (selection)'),
                Line2D([], [], color=INK, marker='D', ms=3.5, lw=0, label='mean ± 1 sd (n = 5)')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)

    os.makedirs('plots/oracle', exist_ok=True)
    fig.savefig('plots/oracle/blockB_rq2.pdf', bbox_inches='tight')
    fig.savefig('plots/oracle/blockB_rq2.png', dpi=300, bbox_inches='tight')
    with open('plots/oracle/blockB_rq2_table.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arm', 'seed6', 'seed7', 'seed8', 'seed9', 'seed10', 'positive', 'mean', 'sd'])
        w.writerows(table)
    print('wrote plots/oracle/blockB_rq2.pdf, .png, _table.csv')


if __name__ == '__main__':
    main()
