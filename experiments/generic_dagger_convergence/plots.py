"""Publication-oriented low-saturation blue-gray figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from thermal import PARAMETERS

BLUE = '#254c70'
TEAL = '#567d86'
GRAY = '#7f8c99'
PALE = '#c3ced6'
COLORS = ['#254c70', '#567d86', '#828fa7', '#9aa8b3', '#566479']


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#657383', 'axes.labelcolor': '#263544',
                         'xtick.color': '#455665', 'ytick.color': '#455665',
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white',
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def save(fig, out: Path, name: str):
    fig.tight_layout()
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out / f'{name}.{ext}', bbox_inches='tight', dpi=300)
    plt.close(fig)


def create_figures(out: Path, cfg: dict, trains: dict, dev: dict,
                   test: dict, rows: list[dict], report: dict):
    style()
    seeds = list(trains)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for color, seed in zip(COLORS, seeds):
        part = [r for r in rows if r['seed'] == seed]
        ax.plot([r['generation'] for r in part], [r['development_cost'] for r in part],
                marker='o', markersize=2.5, lw=1.2, color=color, label=f'Seed {seed}')
    ax.set(xlabel='Generation', ylabel='Development mean cost')
    ax.legend(ncol=3, frameon=False, fontsize=8)
    save(fig, out, 'development_by_seed')

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    generations = sorted(set(r['generation'] for r in rows))
    means, stds = [], []
    for g in generations:
        values = [r['development_cost'] for r in rows if r['generation'] == g]
        means.append(np.mean(values))
        stds.append(np.std(values, ddof=1) if len(values) > 1 else 0.)
    ax.errorbar(generations, means, yerr=stds, color=BLUE, ecolor=PALE,
                capsize=2, lw=1.4, marker='o', markersize=3)
    ax.set(xlabel='Generation', ylabel='Mean development cost (SD across seeds)')
    save(fig, out, 'development_mean_sd')

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharex=True)
    for color, seed in zip(COLORS, seeds):
        part = [r for r in rows if r['seed'] == seed]
        x = [r['generation'] for r in part]
        axes[0].plot(x, [r['training_loss'] for r in part], color=color, lw=1)
        axes[1].plot(x, [r['validation_loss'] for r in part], color=color, lw=1)
    axes[0].set(xlabel='Generation', ylabel='Aggregated training MSE')
    axes[1].set(xlabel='Generation', ylabel='Internal validation MSE')
    save(fig, out, 'loss_curves')

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for color, seed in zip(COLORS, seeds):
        part = [r for r in rows if r['seed'] == seed and r['generation'] > 1]
        ax.plot([r['generation'] for r in part],
                [r['normalized_policy_difference'] for r in part], color=color, lw=1.1)
    ax.axhline(cfg['convergence']['normalized_policy_difference_limit'],
               color=GRAY, ls='--', lw=.8)
    ax.set(xlabel='Generation', ylabel='Normalized adjacent-policy difference')
    save(fig, out, 'policy_difference')

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for color, seed in zip(COLORS, seeds):
        part = [r for r in rows if r['seed'] == seed]
        ax.plot([r['generation'] for r in part],
                np.minimum.accumulate([r['development_cost'] for r in part]),
                color=color, lw=1.2, label=f'Seed {seed}')
    ax.set(xlabel='Generation', ylabel='Best development cost so far')
    save(fig, out, 'historical_best')

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), gridspec_kw={'height_ratios': [2, 1]})
    groups = [np.concatenate([b[p] for b in trains.values()]) for p in PARAMETERS]
    for j, param in enumerate(PARAMETERS):
        lo, hi = cfg['ranges'][param]
        for offset, data in zip((-.22, 0, .22),
                                (groups[j], dev[param], test[param])):
            x = (data - lo) / (hi - lo)
            axes[0].boxplot(x, positions=[j + offset], widths=.17, showfliers=False,
                patch_artist=True, boxprops={'facecolor': [PALE, TEAL, BLUE][int(round((offset+.22)/.22))],
                                             'edgecolor': 'none'},
                medianprops={'color': '#172e44'}, whiskerprops={'color': GRAY},
                capprops={'color': GRAY})
    axes[0].set_xticks(range(len(PARAMETERS)), [f'P{j+1}' for j in range(len(PARAMETERS))])
    axes[0].set(ylabel='Normalized parameter value', ylim=(-.05, 1.05))
    strata = [np.concatenate([b['stratum'] for b in trains.values()]), dev['stratum'], test['stratum']]
    names = ['Train', 'Development', 'Test']
    for i, (name, cells, color) in enumerate(zip(names, strata, [PALE, TEAL, BLUE])):
        counts = np.bincount(cells.astype(int), minlength=16)
        axes[1].plot(range(16), counts / len(cells), marker='o', lw=1, ms=2,
                     color=color, label=name)
    axes[1].set(xlabel='Four-factor stratum (0–15)', ylabel='Fraction of scenarios', xticks=range(16))
    axes[1].legend(frameon=False, ncol=3)
    save(fig, out, 'dataset_coverage')

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    results = report['all_seed_models']
    x = np.arange(len(results))
    means = [results[str(s)]['baseline_minus_student']['mean'] for s in seeds]
    ci = [results[str(s)]['baseline_minus_student']['ci95'] for s in seeds]
    errors = np.asarray([[m - c[0] for m, c in zip(means, ci)],
                         [c[1] - m for m, c in zip(means, ci)]])
    ax.errorbar(x, means, yerr=errors, fmt='o', color=BLUE, ecolor=PALE,
                capsize=4, markersize=5)
    ax.axhline(0, color=GRAY, lw=.8)
    ax.set(xticks=x, xticklabels=[str(s) for s in seeds], xlabel='Training seed',
           ylabel='Baseline cost − student cost (95% CI)')
    save(fig, out, 'final_baseline_comparison')

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    axes[0, 0].plot(generations,
                    [np.mean([r['development_cost'] for r in rows if r['generation'] == g])
                     for g in generations], color=BLUE)
    axes[0, 0].set(ylabel='Development cost')
    for seed, color in zip(seeds, COLORS):
        part = [r for r in rows if r['seed'] == seed]
        axes[0, 1].plot([r['generation'] for r in part],
                        [r['validation_loss'] for r in part], color=color, lw=1)
        axes[1, 0].plot([r['generation'] for r in part],
                        [r['normalized_policy_difference'] for r in part], color=color, lw=1)
        axes[1, 1].plot([r['generation'] for r in part],
                        np.minimum.accumulate([r['development_cost'] for r in part]),
                        color=color, lw=1)
    for a, label in zip(axes.ravel(), ('Development cost', 'Validation MSE',
                                      'Policy difference', 'Historical best cost')):
        a.set(xlabel='Generation', ylabel=label)
    save(fig, out, 'learning_curves')
