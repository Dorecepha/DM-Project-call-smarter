"""Builds eda/03_results.ipynb from the cell sources below (so the notebook diff stays reviewable).

    python eda/make_03_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace eda/03_results.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 03 — Results figures (task B4)

**Author:** Tin · **Input:** the B3 freeze run (`run_B3_freeze.bat` on the strong PC), copied to `eda/b3_freeze/`.

Every number in the report's evaluation chapter should come from these files or from the figures this notebook draws:

| Figure | File | Shows | Source |
|---|---|---|---|
| 1 | `eval_metrics` | ROC-AUC, PR-AUC, recall and F1 of "yes" per model: 10-fold CV (bars) and the test file (tick) | `results.csv` |
| 2 | `eval_times` | build and prediction time per model (10-fold CV, mean per fold) | `results.csv` |
| 3 | `eval_lift` | cumulative gain: share of subscribers reached when calling the top k% of the test clients | `lift_<MODEL>.csv` |
| 4 | `eval_cost` | cost per client vs. share called, for the cost ratios 1, 2, 5, 10 (#16) | `cost_<MODEL>.csv` |
| 5 | `eval_drift` | ROC-AUC on the random split, chronological split and the two rolling windows (#17) | `drift.csv` |

> **Draft mode.** Until `eda/b3_freeze/` exists, the notebook reads the laptop's `code/output/` (and the strong-PC
> `eda/m3_drift.csv`) and writes the figures to `eda/_draft_figures/` (git-ignored), **not** to `report/figures/`.
> Draft run times are not report numbers (finish-plan §5b: times come only from the freeze run).
""")

code(r"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

FREEZE = Path('b3_freeze')
if (FREEZE / 'results.csv').exists():
    SRC, DRIFT, FIG, DRAFT = FREEZE, FREEZE / 'drift.csv', Path('../report/figures'), False
    print('Source: B3 freeze run ->', FIG)
    print((FREEZE / 'machine.txt').read_text(errors='replace') if (FREEZE / 'machine.txt').exists() else '(no machine.txt)')
else:
    SRC, DRIFT, FIG, DRAFT = Path('../code/output'), Path('m3_drift.csv'), Path('_draft_figures'), True
    print('DRAFT: eda/b3_freeze/ not found. Reading', SRC, 'and', DRIFT, '-> figures go to', FIG)
FIG.mkdir(parents=True, exist_ok=True)

MODELS = ['DECISIONTREE', 'RANDOMFOREST', 'COSTSENSITIVE']
LABEL = {'DECISIONTREE': 'J48 -U -M 50', 'RANDOMFOREST': 'RandomForest -M 100',
         'COSTSENSITIVE': 'Cost-sensitive RF (5:1)', 'ZeroR': 'ZeroR'}
SHORT = {'DECISIONTREE': 'J48', 'RANDOMFOREST': 'RF', 'COSTSENSITIVE': 'Cost-\nsens.'}
TWO_LINE = {'DECISIONTREE': 'J48\n-U -M 50', 'RANDOMFOREST': 'RandomForest\n-M 100', 'COSTSENSITIVE': 'Cost-sensitive\nRF (5:1)'}

# Fixed categorical order (validated: dataviz validate_palette.js, light mode, adjacent CVD dE >= 9.2).
# Aqua is below 3:1 contrast on white, so every bar/line also carries a text label or legend entry.
COLOR = {'DECISIONTREE': '#2a78d6', 'RANDOMFOREST': '#eb6834', 'COSTSENSITIVE': '#1baf7a'}
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
BLUES = ['#9ec5f4', '#5598e7', '#256abf', '#104281']   # sequential (ordinal) ramp for the cost ratios 1, 2, 5, 10
plt.rcParams.update({'figure.dpi': 110, 'font.size': 8.5, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 9, 'axes.titlecolor': INK,
                     'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'legend.frameon': False, 'lines.linewidth': 1.6})
TEXT_W = 6.0   # report text width in inches (IU template), so figures are drawn at their printed size

def save(name):
    for ext in ('pdf', 'png'):
        plt.savefig(FIG / f'eval_{name}.{ext}', bbox_inches='tight', dpi=200)
    print('saved', FIG / f'eval_{name}.pdf')

def bar_label(ax, x, v, fmt, top):
    ax.text(x, v + top * 0.015, fmt.format(v), ha='center', va='bottom', fontsize=7, color=INK2,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.4))

res = pd.read_csv(SRC / 'results.csv')
display(res)
""")

md("""
## 1. Model quality — ROC-AUC, PR-AUC, recall and F1 of "yes"

Bars: 10-fold CV on `train.arff` (Step 4). Dark tick: the test file, used once. Dashed line: ZeroR (always "no").
Recall and F1 are at the default 0.5 cut-off, which is why the cost-sensitive model (#15) differs mainly there.
""")

code(r"""
metrics = [('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC'), ('recall_yes', 'Recall (yes)'), ('f1_yes', 'F1 (yes)')]
cv = res[res.setting == 'cv10'].set_index('model'); te = res[res.setting == 'test'].set_index('model')
fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 2.3), sharey=True)
x = np.arange(len(MODELS))
for ax, (col, title) in zip(axes, metrics):
    v = [cv.loc[m, col] for m in MODELS]
    ax.bar(x, v, width=0.66, color=[COLOR[m] for m in MODELS], zorder=2, edgecolor='white', linewidth=1)
    for xi, m in zip(x, MODELS):
        ax.plot([xi - 0.3, xi + 0.3], [te.loc[m, col]] * 2, color=INK, linewidth=1.6, zorder=3)
        ax.text(xi, max(cv.loc[m, col], te.loc[m, col]) + 0.02, f'{cv.loc[m, col]:.3f}', ha='center', va='bottom',
                fontsize=7, color=INK2)   # above the bar and the test tick, so the label never hides the tick
    z = cv.loc['ZeroR', col] if 'ZeroR' in cv.index else np.nan
    if np.isfinite(z) and z > 0:
        ax.axhline(z, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=4)
    ax.set_title(title); ax.set_xticks(x, [SHORT[m] for m in MODELS], fontsize=7.5); ax.set_ylim(0, 1)
axes[0].set_ylabel('score (higher is better)')
handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[m]) for m in MODELS] + \
          [plt.Line2D([], [], color=INK, linewidth=1.6), plt.Line2D([], [], color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))]
fig.legend(handles, [LABEL[m] + ' (10-fold CV)' for m in MODELS] + ['test file', 'ZeroR'],
           loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.17))
fig.tight_layout(); save('metrics'); plt.show()
display(res.pivot(index='model', columns='setting', values=['roc_auc', 'pr_auc', 'recall_yes', 'f1_yes']).round(3))
""")

md("""
## 2. Run time — build and prediction

Mean per fold of the 10-fold CV, in milliseconds (build on ~29,600 rows, predict ~3,300 rows). Two panels, not two
y-axes: the two times differ by two orders of magnitude.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.1))
for ax, (col, title) in zip(axes, [('build_ms', 'Build time per fold (ms)'), ('predict_ms', 'Prediction time per fold (ms)')]):
    v = [cv.loc[m, col] for m in MODELS]
    ax.bar(x, v, width=0.6, color=[COLOR[m] for m in MODELS], zorder=2)
    for xi, vi in zip(x, v):
        bar_label(ax, xi, vi, '{:,.0f}' if vi >= 10 else '{:.1f}', max(v))
    ax.set_title(title); ax.set_xticks(x, [TWO_LINE[m] for m in MODELS], fontsize=7); ax.set_ylim(0, max(v) * 1.2)
fig.tight_layout(); save('times'); plt.show()
if DRAFT:
    print('DRAFT times (laptop, not for the report)')
display(cv.loc[MODELS, ['build_ms', 'predict_ms']].round(1))
""")

md("""
## 3. Business view — cumulative gain (lift) on the test file

Clients ranked by the model's probability of "yes"; calling the top k% reaches the plotted share of all subscribers.
Dashed diagonal: calling in random order. Moro et al. (2014) report 79% of subscribers when calling the top 50% (their
NN, rolling-window test, so not directly comparable: #16).
""")

code(r"""
lift = {m: pd.read_csv(SRC / f'lift_{m}.csv') for m in MODELS}
fig, ax = plt.subplots(figsize=(TEXT_W * 0.88, 2.9))
ax.plot([0, 100], [0, 100], color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), label='random order')
for m in MODELS:
    d = lift[m]
    ax.plot(np.r_[0, d.share_called * 100], np.r_[0, d.share_of_subscribers_reached * 100],
            color=COLOR[m], label=LABEL[m])
ax.axvline(50, color=GRID, linewidth=0.8, zorder=0)
ax.plot([50], [79], marker='D', markersize=6, color=INK, linestyle='none', label='paper: 79% at 50%')
at50 = {m: float(lift[m].loc[np.isclose(lift[m].share_called, 0.5), 'share_of_subscribers_reached'].iloc[0]) for m in MODELS}
ax.text(1.04, 0.30, 'calling the top 50%\nreaches:\n' + '\n'.join(f'  {LABEL[m]}: {100 * at50[m]:.1f}%' for m in MODELS),
        transform=ax.transAxes, fontsize=7, color=INK2, va='top')
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(axis='x', color=GRID, linewidth=0.6)
ax.set_xlabel('share of test clients called,\nbest-ranked first (%)'); ax.set_ylabel('share of subscribers reached (%)')
ax.set_title('Cumulative gain on the test file'); ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1.0))
fig.tight_layout(); save('lift'); plt.show()
display(pd.read_csv(SRC / 'business.csv').set_index('model').round(3))
""")

md("""
## 4. Cost per client vs. how many clients are called (#16)

Cost in units of one wasted call: a wasted call costs 1, a missed subscriber costs the ratio (1, 2, 5, 10; 5 is the
assumed ratio). The dot marks the cheapest share to call for each ratio. One panel per model.
""")

code(r"""
cost = {m: pd.read_csv(SRC / f'cost_{m}.csv') for m in MODELS}
ratios = [c.replace('cost_per_client_ratio_', '') for c in cost[MODELS[0]].columns if c.startswith('cost_per_client_ratio_')]
fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.3), sharey=True)
for ax, m in zip(axes, MODELS):
    d = cost[m]
    for r, c in zip(ratios, BLUES):
        y = d[f'cost_per_client_ratio_{r}']; i = int(y.idxmin())
        ax.plot(d.share_called * 100, y, color=c, label=f'{float(r):g} : 1' + (' (assumed, #16)' if float(r) == 5 else ''))
        ax.plot([d.share_called[i] * 100], [y[i]], marker='o', markersize=4.5, color=c, markeredgecolor='white', zorder=3)
    ax.set_title(LABEL[m]); ax.set_xlim(0, 100); ax.set_ylim(bottom=0); ax.set_xlabel('share called (%)')
axes[0].set_ylabel('cost per client\n(wasted call = 1)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, title='missed subscriber : wasted call   (dot = cheapest share to call)', title_fontsize=7,
           loc='lower center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(); save('cost'); plt.show()
best = pd.read_csv(SRC / 'business.csv').set_index('model')
display(best.loc[MODELS, [c for c in best.columns if c.startswith(('best_share', 'cost_per_client'))]].round(3))
""")

md("""
## 5. Drift over time (#17)

Same models, four ways of testing: a random 80/20 split (as in Steps 2–4), a chronological 80/20 split (train on the
earlier calls, test on the later ones), and the paper's rolling window over the last 1,293 calls, retrained every 10
calls on either the last 20,000 calls (sliding) or all past calls (expanding). Only ROC-AUC is compared: PR-AUC's
baseline is the yes-rate, which changes between the test sets (11% → 31% → 50%). Short lines over the rolling bars:
the paper's realistic AUCs (rolling window, 22 features, data to 2013).
""")

code(r"""
drift = pd.read_csv(DRIFT)
schemes = [('random_80_20', 'random\n80/20'), ('chrono_80_20', 'chronological\n80/20'),
           ('rolling_sliding', 'rolling, last\n20,000 calls'), ('rolling_expanding', 'rolling, all\npast calls')]
fig, ax = plt.subplots(figsize=(TEXT_W, 2.6))
w = 0.26
for j, m in enumerate(MODELS):
    v = [float(drift[(drift.model == m) & (drift.setting == s)].roc_auc.iloc[0]) for s, _ in schemes]
    xs = np.arange(len(schemes)) + (j - 1) * (w + 0.02)
    ax.bar(xs, v, width=w, color=COLOR[m], label=LABEL[m], zorder=2)
    for xi, vi in zip(xs, v):
        ax.text(xi, vi + 0.012, f'{vi:.3f}', ha='center', va='bottom', fontsize=6, color=INK2)
# The paper's own realistic test (rolling window), as a separate neutral group: not our models, so no series colour.
px = len(schemes) + np.array([-0.5, 0.5]) * (w + 0.02)
ax.bar(px, [0.757, 0.794], width=w, color=['#b5b4ae', '#8a8984'], zorder=2)
for xi, (name, vi) in zip(px, [('DT', 0.757), ('NN', 0.794)]):
    ax.text(xi, vi + 0.012, f'{name}\n{vi:.3f}', ha='center', va='bottom', fontsize=6, color=INK2)
ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=4, label='random guess (0.5)')
ax.set_xticks(np.arange(len(schemes) + 1), [l for _, l in schemes] + ['Moro et al. (2014)\nrolling window'], fontsize=7.5)
ax.set_ylim(0, 1); ax.set_ylabel('ROC-AUC'); ax.set_title('How well each model ranks future calls')
ax.legend(fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.22))
fig.tight_layout(); save('drift'); plt.show()
display(drift.pivot(index='model', columns='setting', values='roc_auc').loc[MODELS, [s for s, _ in schemes]].round(3))
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
out = Path(__file__).with_name('03_results.ipynb')
nbf.write(nb, out)
print('wrote', out)
