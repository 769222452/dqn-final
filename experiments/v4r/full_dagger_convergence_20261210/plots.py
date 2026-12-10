"""Low-saturation publication figures for the complete certified-flight run."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from v4r_learned_drag import cases_for

COLORS = ['#244a6e', '#557984', '#7f90a5', '#a4acb7', '#657581']
GRAY = '#73818e'


def save(fig, out, name):
    fig.tight_layout()
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out/f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def create_figures(out: Path, p: dict, histories: dict, selection: dict, test: dict):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#657383', 'axes.labelcolor': '#263544',
                         'xtick.color': '#455665', 'ytick.color': '#455665',
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    seeds = list(histories)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for seed, color in zip(seeds, COLORS):
        rows = histories[seed]
        ax.plot([r['generation'] for r in rows], [r['development_hit_rate'] for r in rows],
                color=color, lw=1.2, marker='o', markersize=2, label=f'Seed {seed}')
    ax.set(xlabel='Generation', ylabel='Development hit rate')
    ax.legend(frameon=False, fontsize=8, ncol=3)
    save(fig, out, 'development_by_seed')

    generations = range(1, max(len(x) for x in histories.values())+1)
    means, sds = [], []
    for g in generations:
        values = [x[g-1]['development_hit_rate'] for x in histories.values() if len(x) >= g]
        means.append(np.mean(values))
        sds.append(np.std(values, ddof=1) if len(values) > 1 else 0.)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.errorbar(list(generations), means, yerr=sds, color=COLORS[0], ecolor='#c4ced6',
                marker='o', markersize=2.5, lw=1.2, capsize=2)
    ax.set(xlabel='Generation', ylabel='Development hit rate (mean ± seed SD)')
    save(fig, out, 'development_mean_sd')

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    for seed, color in zip(seeds, COLORS):
        rows = histories[seed]
        x = [r['generation'] for r in rows]
        axes[0].plot(x, [r['training_error'] for r in rows], color=color, lw=1)
        axes[1].plot(x, [r['internal_validation_error'] for r in rows], color=color, lw=1)
    axes[0].set(xlabel='Generation', ylabel='Training MSE')
    axes[1].set(xlabel='Generation', ylabel='Scenario-holdout MSE')
    save(fig, out, 'loss_curves')

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for seed, color in zip(seeds, COLORS):
        rows = histories[seed][1:]
        ax.plot([r['generation'] for r in rows],
                [r['normalized_policy_difference'] for r in rows], color=color, lw=1.1)
    ax.axhline(p['convergence']['normalized_policy_difference_limit'],
               color=GRAY, lw=.8, ls='--')
    ax.set(xlabel='Generation', ylabel='Normalized adjacent-policy difference')
    save(fig, out, 'policy_difference')

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for seed, color in zip(seeds, COLORS):
        rows = histories[seed]
        ax.plot([r['generation'] for r in rows],
                np.maximum.accumulate([r['development_hit_rate'] for r in rows]),
                color=color, lw=1.2)
    ax.set(xlabel='Generation', ylabel='Historical best development hit rate')
    save(fig, out, 'historical_best')

    cohorts = [('Training', [v for pair in p['training_seed_ranges'].values() for v in
               cases_for(*pair)], '#a4acb7'),
               ('Development', cases_for(*p['development_scenario_range']), '#557984'),
               ('Test', cases_for(*p['test_scenario_range']), '#244a6e')]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for name, cases, color in cohorts:
        for stratum, ax, marker in [('F', axes[0], 'o'), ('M', axes[1], 'o')]:
            rr = [c['target']['range_km'] for c in cases if c['stratum'] == stratum]
            vv = [c['target']['speed_mps'] for c in cases if c['stratum'] == stratum]
            ax.scatter(rr, vv, s=4, alpha=.22, color=color, label=name, marker=marker,
                       edgecolors='none', rasterized=True)
    for ax, label in zip(axes, ('F target stratum', 'M target stratum')):
        ax.set(xlabel='Target range (km)', ylabel='Target terminal speed (m/s)')
        ax.text(.03, .97, label, transform=ax.transAxes, va='top', color='#304455')
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out, 'dataset_coverage')

    methods = test['summary']['methods']
    labels = ['Strong PC']+[f'Seed {s}' for s in seeds]
    names = ['strong_pc_morph']+[f'mbrl_s{s}' for s in seeds]
    values = [methods[n]['hit_rate'] for n in names]
    lower = [v-methods[n]['hit_rate_95pct'][0] for v, n in zip(values, names)]
    upper = [methods[n]['hit_rate_95pct'][1]-v for v, n in zip(values, names)]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(np.arange(len(values)), values, yerr=[lower, upper], fmt='o',
                color=COLORS[0], ecolor='#a4acb7', capsize=3)
    ax.set(xticks=np.arange(len(values)), xticklabels=labels,
           ylabel='Independent-test hit rate (95% scenario CI)')
    save(fig, out, 'final_baseline_comparison')

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4))
    for seed, color in zip(seeds, COLORS):
        rows = histories[seed]
        x = [r['generation'] for r in rows]
        axes[0, 0].plot(x, [r['development_hit_rate'] for r in rows], color=color, lw=1)
        axes[0, 1].plot(x, [r['internal_validation_error'] for r in rows], color=color, lw=1)
        axes[1, 0].plot(x[1:], [r['normalized_policy_difference'] for r in rows[1:]],
                        color=color, lw=1)
        axes[1, 1].plot(x, np.maximum.accumulate([r['development_hit_rate'] for r in rows]),
                        color=color, lw=1)
    for ax, ylabel in zip(axes.ravel(), ('Development hit rate', 'Validation MSE',
                                        'Policy difference', 'Historical best hit rate')):
        ax.set(xlabel='Generation', ylabel=ylabel)
    save(fig, out, 'learning_curves')
