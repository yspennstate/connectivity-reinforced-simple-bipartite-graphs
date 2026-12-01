#!/usr/bin/env python3
"""Reproduce reinforced-bipartite figures from replayed evidence; no synthetic observations.

Run `python3 make_figures.py --replay` to rerun both original verification
programs (including all 384 seeded paths) on disposable snapshot copies.
Run without arguments to regenerate figures from those completed replays.
Dependencies: the source requirements.txt plus numpy and PyMuPDF for validation.
"""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
AUTHOR = ROOT / 'replay/author/primary'
REF = ROOT / 'replay/referee/primary_REF'
OUT = ROOT / 'figures'
COLORS = ['#236B8E', '#B5562C', '#53834A']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5,
    'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelsize': 8.5, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': .65, 'lines.linewidth': 1.4,
    'savefig.transparent': False,
})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_integrity():
    manifest = json.loads((DATA / 'source_manifest.json').read_text())
    for rel, meta in manifest.items():
        source = ROOT / rel
        parts = Path(rel).parts
        snapshot = DATA / ('source_' + parts[1]) / Path(*parts[2:])
        assert digest(source) == digest(snapshot) == meta['sha256'], rel
    for name in ('primary', 'primary_REF'):
        expected = {p for p in manifest if p.startswith('../' + name + '/')}
        actual = {'../' + name + '/' + str(p.relative_to(ROOT.parent / name))
                  for p in (ROOT.parent / name).rglob('*') if p.is_file()}
        assert expected == actual, 'Source inventory changed'
    return len(manifest)


def replay():
    # Preserve immutable snapshots; programs write only under replay/.
    for src, dst in [('source_primary', AUTHOR),
                     ('source_primary', REF.parent / 'primary'),
                     ('source_primary_REF', REF)]:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(DATA / src, dst)
    with (AUTHOR / 'replay_run.log').open('w') as log:
        subprocess.run([sys.executable, 'verification/run_all.py', '--simulations'],
                       cwd=AUTHOR, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (REF / 'replay_hostile_audit.txt').open('w') as log:
        subprocess.run([sys.executable, 'hostile_audit_op184.py'], cwd=REF,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def verify_replay():
    names = ['exact_states.json', 'stopped_chain.json', 'analytic_checks.json',
             'simulation_raw.csv', 'simulation_summary.csv', 'simulation_metadata.json']
    comparisons = {name: (AUTHOR / 'outputs' / name).read_bytes() ==
                   (DATA / 'source_primary/outputs' / name).read_bytes() for name in names}
    comparisons['referee_stdout'] = (REF / 'replay_hostile_audit.txt').read_bytes() == (
        DATA / 'source_primary_REF/hostile_audit_op184.txt').read_bytes()
    assert all(comparisons.values()), comparisons
    assert 'PASS check_artifacts.py' in (AUTHOR / 'replay_run.log').read_text()
    counts = {}
    for name in ['exact_states', 'stopped_chain', 'analytic_checks']:
        obj = json.loads((AUTHOR / 'outputs' / (name + '.json')).read_text())
        assert obj['status'] == 'PASS'
        counts[name] = sum(obj['checks'].values())
    assert sum(counts.values()) == 119358
    text = (REF / 'replay_hostile_audit.txt').read_text()
    independent = json.loads(next(s[7:] for s in text.splitlines() if s.startswith('COUNTS ')))
    observations = json.loads(next(s[13:] for s in text.splitlines() if s.startswith('OBSERVATIONS ')))
    assert sum(independent.values()) == 1067968
    report = dict(status='PASS', byte_identical=comparisons, author_assertions=counts,
                  referee_assertions=independent, referee_observations=observations,
                  source_files_unchanged=source_integrity(),
                  packages={n: importlib.metadata.version(n)
                            for n in ['matplotlib', 'numpy', 'sympy', 'mpmath']},
                  caveat='Assertion totals count implementation checks, not independent theorems.')
    (DATA / 'replay_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def finite_distribution():
    """New Fraction DP, independently recomputing the saved 2 by 4 case.

    Enumerate each labelled mask once; propagate normalized missing-edge
    weights, retaining exact rational isolate masses at every admissible time.
    """
    L, R, alpha, beta = 2, 4, F(2), F(3)
    pairs = [(u, v) for u in range(L) for v in range(R)]
    cache = {}
    for mask in range(1 << (L * R)):
        dl = [sum(bool(mask & (1 << i)) for i, (u, v) in enumerate(pairs) if u == x)
              for x in range(L)]
        dr = [sum(bool(mask & (1 << i)) for i, (u, v) in enumerate(pairs) if v == y)
              for y in range(R)]
        adj = [set() for _ in range(L + R)]
        for i, (u, v) in enumerate(pairs):
            if mask & (1 << i):
                adj[u].add(L + v)
                adj[L + v].add(u)
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for v in adj[u] - seen:
                seen.add(v)
                stack.append(v)
        missing = [(i, (dl[u] + alpha) * (dr[v] + beta))
                   for i, (u, v) in enumerate(pairs) if not mask & (1 << i)]
        cache[mask] = (dl, dr, len(seen) == L + R, missing)
    saved = json.loads((AUTHOR / 'outputs/exact_states.json').read_text())
    case = next(c for c in saved['cases'] if (c['L'], c['R'], c['alpha'], c['beta']) == (2, 4, '2', '3'))
    dist, rows = {0: F(1)}, []
    for t in range(L * R + 1):
        assert sum(dist.values()) == 1
        pmf = [F(0)] * (L + R + 1)
        connected = mean_l = mean_r = F(0)
        for mask, p in dist.items():
            dl, dr, conn, missing = cache[mask]
            pmf[dl.count(0) + dr.count(0)] += p
            connected += p * conn
            mean_l += p * dl.count(0)
            mean_r += p * dr.count(0)
        original = case['rows'][t]
        assert connected == F(original['connected'])
        assert mean_l == F(original['mean_left']) and mean_r == F(original['mean_right'])
        assert len(dist) == original['states']
        x = t / (L + R)**1.5
        mu = 4 * (L / (L + R))**3 / x**2 if t else None
        rows.append(dict(t=t, x=x, mu=mu, pmf=[str(v) for v in pmf],
                         connected=str(connected), no_isolates=str(pmf[0]),
                         mean_left=str(mean_l), mean_right=str(mean_r), states=len(dist)))
        nxt = defaultdict(F)
        for mask, p in dist.items():
            missing = cache[mask][3]
            z = sum(w for i, w in missing)
            for i, w in missing:
                nxt[mask | (1 << i)] += p * w / z
        dist = dict(nxt)
    obj = dict(L=L, R=R, alpha=str(alpha), beta=str(beta), arithmetic='Fraction',
               states=len(cache), rows=rows)
    (DATA / 'figure1_exact_distribution.json').write_text(json.dumps(obj, indent=2) + '\n')
    return obj


def clean(ax):
    ax.grid(axis='y', color='#d8dce0', lw=.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.6)


LAYOUT = {}


def save(fig, name, tables=()):
    """Check all actual label rectangles before saving; vector PDF only."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)
    if fig.legends:
        for legend in fig.legends:
            labels += list(legend.get_texts())
    for ax in fig.axes:
        labels += [ax.title] + list(ax.texts)
        if ax.axison:
            labels += [ax.xaxis.label, ax.yaxis.label]
            labels += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        if ax.get_legend():
            labels += list(ax.get_legend().get_texts())
    for table in tables:
        labels += [cell.get_text() for cell in table.get_celld().values()]
    labels = list({id(t): t for t in labels
                   if isinstance(t, Text) and t.get_visible() and t.get_text().strip()}.values())
    boxes = [(t, t.get_window_extent(renderer)) for t in labels]
    overlaps = []
    for i, (t, a) in enumerate(boxes):
        assert fig.bbox.contains(a.x0, a.y0) and fig.bbox.contains(a.x1, a.y1), t.get_text()
        for u, b in boxes[i + 1:]:
            width, height = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
            if width > .5 and height > .5:
                overlaps.append((t.get_text(), u.get_text()))
    assert not overlaps, (name, overlaps)
    LAYOUT[name] = dict(text_labels=len(labels), overlapping_label_pairs=0)
    fig.savefig(OUT / name, metadata={'Title': name.removesuffix('.pdf'),
                                    'Author': '', 'Creator': 'make_figures.py / Matplotlib',
                                    'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def figure1(exact):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.45))
    fig.subplots_adjust(left=.085, right=.985, bottom=.18, top=.76, wspace=.37)
    ax = axes[0]
    row = exact['rows'][5]
    j = np.arange(8)
    p = [float(F(v)) for v in row['pmf']] + [0.0]
    mu = row['mu']
    poisson = [math.exp(-mu) * mu**int(k) / math.factorial(int(k)) for k in j[:-1]]
    poisson += [1 - sum(poisson)]
    ax.bar(j - .19, p, width=.36, color=COLORS[0], label='Exact finite state')
    ax.bar(j + .19, poisson, width=.36, color='#d8b69b', edgecolor=COLORS[1],
           linewidth=.6, label='Poisson limit at same x')
    ax.set_xticks(j, [str(k) for k in j[:-1]] + ['7+'])
    ax.set_ylim(0, .62)
    ax.set_xlabel('Total isolated vertices I')
    ax.set_ylabel('Probability')
    ax.set_title('(a) Isolate law at t = 5', loc='left', pad=12)
    ax.text(.98, .96, f'x = {row["x"]:.3f}\n' + rf'$\mu(x)={mu:.3f}$',
            transform=ax.transAxes, ha='right', va='top', fontsize=7.5)
    clean(ax)
    ax = axes[1]
    rows = exact['rows']
    ax.plot([r['x'] for r in rows], [float(F(r['connected'])) for r in rows],
            '-o', color=COLORS[0], ms=4, label='Exact connectivity')
    ax.plot([r['x'] for r in rows], [float(F(r['no_isolates'])) for r in rows],
            ':s', mfc='white', color=COLORS[2], ms=4, label='Exact P(I = 0)')
    xx = np.linspace(.015, rows[-1]['x'], 400)
    yy = np.exp(-4 * (1/3)**3 / xx**2)
    ax.plot(xx, yy, '--', color='#222222', label=r'Limit $e^{-\mu(x)}$')
    ax.set_ylim(-.035, 1.04)
    ax.set_xlim(-.01, .56)
    ax.set_xticks([0, .2, .4])
    ax.set_xlabel(r'$x=t/N^{3/2}$')
    ax.set_title('(b) Admissible times only', loc='left', pad=12)
    ax.legend(loc='upper left', frameon=False, fontsize=6.7, handlelength=2)
    clean(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.50, .99),
               ncol=2, frameon=False)
    save(fig, 'fig1_critical_poisson_connectivity.pdf')
    return dict(pmf_time=5, pmf_mu=mu, poisson_display_bins=poisson,
                threshold_x=xx.tolist(), limiting_connectivity=yy.tolist())


def wilson(p, n):
    z = 1.959963984540054
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    r = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0., c-r), min(1., c+r)


def figure2():
    rows = list(csv.DictReader((AUTHOR / 'outputs/simulation_summary.csv').open()))
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.35), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.20, top=.75, wspace=.16)
    data = []
    for ax, (alpha, beta) in zip(axes, [(2, 2), (2, 4), (3, 5)]):
        a = min(alpha, beta)
        coeff = a**a * .5**(a+1) * ((alpha == a) + (beta == a))
        xx = np.linspace(.30, 2.10, 400)
        yy = np.exp(-coeff / xx**a)
        ax.plot(xx, yy, color='#222222', ls='--', label='Proved limit', lw=1.5)
        for N, color, marker in zip([80, 240, 720], COLORS, ['o', 's', '^']):
            block = sorted([r for r in rows if float(r['alpha']) == alpha and
                            float(r['beta']) == beta and int(r['N']) == N],
                           key=lambda r: float(r['x']))
            x = [float(r['x']) for r in block]
            p = [float(r['connected_frequency']) for r in block]
            intervals = [wilson(y, int(r['repetitions'])) for y, r in zip(p, block)]
            ax.errorbar(x, p, yerr=[[max(0., y-lo) for y, (lo, hi) in zip(p, intervals)],
                                   [max(0., hi-y) for y, (lo, hi) in zip(p, intervals)]],
                        color=color, marker=marker, markersize=3.6, ls='none',
                        elinewidth=.7, capsize=2, label=f'N = {N}')
            for r, bounds in zip(block, intervals):
                assert int(r['t']) <= (N//2) * (N-N//2)
                assert abs(float(r['asymptotic_connected']) - math.exp(-coeff / float(r['x'])**a)) < 1e-14
                data.append(dict(**r, wilson_lower=bounds[0], wilson_upper=bounds[1]))
        ax.set_title(rf'$\alpha={alpha},\ \beta={beta}$', pad=11)
        ax.set_xlim(.27, 2.12)
        ax.set_xticks([.4, 1., 2.])
        ax.set_ylim(-.04, 1.04)
        ax.set_xlabel(r'$x=t/N^{1+1/a}$')
        clean(ax)
    axes[0].set_ylabel('Connectivity probability')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.50, .99), ncol=4, frameon=False,
               handlelength=2, columnspacing=1.3)
    save(fig, 'fig2_reinforcement_phase_curve.pdf')
    return data


def figure3(report):
    author = report['author_assertions']
    fig, (ax, tabax) = plt.subplots(1, 2, figsize=(6.5, 3.7),
                                  gridspec_kw={'width_ratios': [1.0, 1.5]})
    fig.subplots_adjust(left=.025, right=.99, bottom=.17, top=.85, wspace=.10)
    # Labels are placed inside the panel, above each bar, avoiding long y ticks.
    values = [author['exact_states'], author['stopped_chain'], author['analytic_checks'],
              sum(report['referee_assertions'].values())]
    names = ['Author: state identities', 'Author: stopped chains',
             'Author: analytic checks', 'Independent referee audit']
    ax.set_xscale('log')
    ax.set_xlim(100, 4e6)
    ax.set_ylim(-.55, 3.85)
    for i, (name, value) in enumerate(zip(names, values)):
        y = 3 - i
        ax.barh(y, value-100, left=100, height=.23,
                color=COLORS[0] if i < 3 else COLORS[1])
        ax.text(105, y+.25, name, fontsize=7.6, va='bottom')
        ax.text(value*1.07, y, f'{value:,}', fontsize=7.5, va='center')
    ax.set_yticks([])
    ax.set_xticks([1e2, 1e4, 1e6], ['100', '10,000', '1,000,000'])
    ax.tick_params(labelsize=7, length=3)
    ax.set_xlabel('Passing assertions (log scale)', fontsize=8)
    ax.set_title('(a) Replayed assertion counts', loc='left', fontsize=8.5, pad=12)
    ax.spines['left'].set_visible(False)
    obs = report['referee_observations']
    exact = json.loads((AUTHOR / 'outputs/exact_states.json').read_text())
    stopped = json.loads((AUTHOR / 'outputs/stopped_chain.json').read_text())
    state_total = sum(2**(c['L']*c['R']) for c in exact['cases'])
    partial = sum(any(0 < F(r['failure']) < 1 for r in c['rows']) for c in stopped['cases'])
    cells = [
        ['State/parameter pairs', f'{state_total:,}', f'{obs["exhaustive_states"]:,}'],
        ['Parameter cases', str(len(exact['cases'])), str(obs['exhaustive_cases'])],
        ['Stopped chains', str(len(stopped['cases'])), str(obs['stopped_cases'])],
        ['Partial-stop chains', str(partial), str(obs['partial_stopped_cases'])],
        ['Marker histories', '—', str(obs['marker_paths'])],
        ['Large block graphs', '—', '4'],
        ['Seeded sample paths', '384', '—'],
    ]
    tabax.axis('off')
    tabax.set_title('(b) Distinct kinds of coverage', loc='left', fontsize=8.5, pad=12)
    table = tabax.table(cellText=cells, colLabels=['Coverage', 'Author', 'Referee'],
                        colWidths=[.60, .19, .21], bbox=[0, .04, 1, .94], cellLoc='right')
    table.auto_set_font_size(False)
    table.set_fontsize(7.1)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#d8dce0')
        cell.set_linewidth(.45)
        cell.PAD = .04
        if c == 0:
            cell.get_text().set_ha('left')
        if r == 0:
            cell.set_facecolor('#eaf0f3')
            cell.get_text().set_weight('bold')
    save(fig, 'fig3_verification_audit_summary.pdf', tables=[table])
    return dict(assertions=dict(zip(names, values)), coverage=cells,
                note='Dash: not part of that program; counts are not standardized evidence scores.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    source_integrity()
    if args.replay:
        replay()
    report = verify_replay()
    exact = finite_distribution()
    plotted = dict(figure1=figure1(exact), figure2=figure2(), figure3=figure3(report))
    (DATA / 'plotted_data.json').write_text(json.dumps(plotted, indent=2) + '\n')
    (DATA / 'figure_layout_validation.json').write_text(json.dumps(LAYOUT, indent=2) + '\n')
    source_integrity()
    print('PASS: 3 vector figures; all data saved; no overlapping or clipped text labels.')


if __name__ == '__main__':
    main()
