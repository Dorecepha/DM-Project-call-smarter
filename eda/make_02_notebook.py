"""Builds eda/02_m1_analysis.ipynb from the cell sources below (so the notebook diff stays reviewable).

    python eda/make_02_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace eda/02_m1_analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 — M1 analysis: Step 1 evidence and proposed decisions

**Author:** Tin (leader) · **Status:** every decision here is **PROPOSED** until the team agrees it at the kick-off,
then it is copied into `docs/decisions.md`.

This notebook is the *worked answer* to the questions in the guided worksheet `01_eda.ipynb` (Nhi's), plus the checks
the worksheet does not cover (attribute ranking, a Weka before/after test, the order of the cleaning rules).

> **Exploration only.** Nothing here produces the graded train/test files; those come from `Preprocessor.java` (M2).
> Figures are saved to `../report/figures/m1_*.pdf` (report) and `.png` (slides).

**Decision point** — every choice is judged against it:
*we predict, immediately before each call, whether the client will subscribe to a term deposit.*
""")

code(r"""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW = Path('../code/data/raw/bank-additional-full.csv')
FIG = Path('../report/figures'); FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(RAW, sep=';')
YES = df['y'].eq('yes')
NUM = df.select_dtypes('number').columns.tolist()
CAT = [c for c in df.columns if c not in NUM and c != 'y']

# One look for every figure: blue = series 1, orange = series 2 (validated colour-blind safe), ink text, hairline grid.
BLUE, ORANGE, INK, INK2, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titlecolor': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y',
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})

def rate(mask):
    # (rows, % yes) for a boolean mask
    return int(mask.sum()), round(YES[mask].mean() * 100, 1)

def rate_table(col, data=None):
    d = df if data is None else data
    y = d['y'].eq('yes')
    return (y.groupby(d[col], observed=True).agg(calls='size', yes_rate=lambda s: round(s.mean() * 100, 1))
             .sort_values('yes_rate', ascending=False))

def save(name):
    for ext in ('pdf', 'png'):
        plt.savefig(FIG / f'm1_{name}.{ext}', bbox_inches='tight', dpi=200)

def bar_rates(ax, labels, rates, counts, color=BLUE, base=None):
    # Single-series bar chart of yes-rates; each bar labelled with its rate and (n). Dashed line = overall rate.
    x = np.arange(len(labels))
    if base is not None:
        ax.axhline(base, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.text(0.99, 0.97, f'dashed line = overall {base:.1f}%', transform=ax.transAxes,
                ha='right', va='top', fontsize=7.5, color=INK2)
    ax.bar(x, rates, width=0.62, color=color, zorder=2)
    top = max(rates)
    for xi, r in zip(x, rates):
        ax.text(xi, r + top * 0.02, f'{r:.1f}%', ha='center', va='bottom', fontsize=7.5, color=INK2, zorder=3,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    ax.set_xticks(x, [f'{l}\nn={n:,}' for l, n in zip(labels, counts)], fontsize=7.5); ax.set_ylabel('% subscribed (yes)')
    ax.set_ylim(0, top * 1.25)

BASE = round(YES.mean() * 100, 1)
print(df.shape, f'yes-rate {BASE}%')
""")

# ---------------------------------------------------------------- 1
md("""
## 1. Overview, class balance → how we will measure models

Rubric Step 1 asks us to *identify attributes for data mining*. First: what does the raw file look like?
""")
code(r"""
overview = pd.DataFrame({
    'type': ['numeric' if c in NUM else 'nominal' for c in df.columns],
    'distinct': df.nunique(),
    'empty cells': df.isna().sum(),
    "'unknown'": [(df[c] == 'unknown').sum() if c in CAT else 0 for c in df.columns],
    'example': df.iloc[0],
})
overview
""")
code(r"""
n_yes = int(YES.sum())
print(f'{len(df):,} calls · {n_yes:,} yes ({YES.mean():.2%}) · {len(df) - n_yes:,} no')
print(f'ZeroR ("always no") accuracy = {1 - YES.mean():.2%}  <- a model that never finds a single subscriber')
""")
md("""
**Decision 0 (metrics) — PROPOSED:** report **ROC-AUC, PR-AUC, and precision / recall / F1 of the `yes` class**, plus the
confusion matrix; accuracy only next to the ZeroR baseline.
*Why:* only 11.3% of rows are `yes`, so "always no" scores 88.7% accuracy while being useless for "who should we call first".
ROC-AUC measures exactly the ranking quality our decision point needs; PR-AUC is the stricter version when the positive class is
rare. This is not a cleaning rule, but it decides how every cleaning rule is judged below.
""")

# ---------------------------------------------------------------- 2
md("""
## 2. Leakage audit of every column (decision #1)

Test: *"At the moment the bank decides whether to call (right before each call), would it know this value?"*
""")
code(r"""
audit = pd.DataFrame([
    ('age, job, marital, education', 'yes', 'client profile, stored by the bank'),
    ('default, housing, loan', 'yes', 'credit records (sometimes unknown)'),
    ('contact, month, day_of_week', 'yes', 'chosen by the bank when it plans the call'),
    ('duration', 'NO', 'length of the call: only known after hanging up'),
    ('campaign', 'yes*', 'count of calls so far incl. this one; *recorded at the LAST call (see section 7)'),
    ('pdays, previous, poutcome', 'yes', 'history of earlier campaigns'),
    ('emp.var.rate … nr.employed', 'yes*', 'published national statistics; *quarterly values may be published late'),
], columns=['columns', 'known before the call?', 'why'])
audit
""")
code(r"""
bins = [-1, 60, 120, 180, 300, 600, 1000, 5000]
labels = ['<1 min', '1–2', '2–3', '3–5', '5–10', '10–16', '>16 min']
g = YES.groupby(pd.cut(df['duration'], bins, labels=labels), observed=True)
t = pd.DataFrame({'calls': g.size(), 'yes_rate': (g.mean() * 100).round(1)})
fig, ax = plt.subplots(figsize=(6.4, 2.8))
bar_rates(ax, labels, t['yes_rate'], t['calls'], base=BASE)
ax.set_xlabel('call length'); ax.set_title('Subscription rate by call length: duration is decided by the answer')
save('duration_leakage'); plt.show()
print(df.groupby('y')['duration'].median().rename('median duration (s)'))
""")
md("""
**Decision #1 — drop `duration` (already agreed).** It is the only column that fails the leakage test, and the causality
runs backwards: a "yes" makes the call long (paperwork), so short calls are almost never "yes". The feasibility run showed
how much it inflates results (pruned tree ROC-AUC 0.94 with vs 0.78 without). We keep a with-`duration` run only as a
*leakage demo* for the report.
""")

# ---------------------------------------------------------------- 3
md("""
## 3. The `unknown` values (decisions #2 and #3)

There are **no empty cells**; missing categorical values are written as the word `unknown`. Lecture 3 options:
keep as its own category · fill with the mode · delete the rows.
""")
code(r"""
rows = []
for c in [c for c in CAT if (df[c] == 'unknown').any()]:
    u, k = df[c] == 'unknown', df[c] != 'unknown'
    rows.append({'column': c, 'unknown rows': int(u.sum()), '% of data': round(u.mean() * 100, 1),
                 'yes% if unknown': rate(u)[1], 'yes% if known': rate(k)[1]})
unk = pd.DataFrame(rows).set_index('column').sort_values('unknown rows', ascending=False)
unk['gap (pp)'] = (unk['yes% if unknown'] - unk['yes% if known']).round(1)
unk
""")
code(r"""
any_unknown = (df[CAT] == 'unknown').any(axis=1)
print(f'Deleting every row with an unknown would remove {any_unknown.sum():,} rows ({any_unknown.mean():.1%}),')
print(f'  and those rows subscribe at {rate(any_unknown)[1]}% vs {rate(~any_unknown)[1]}% for the rest -> deletion biases the data.')
print('housing & loan unknown on exactly the same rows:', ((df.housing == 'unknown') == (df.loan == 'unknown')).all())

fig, ax = plt.subplots(figsize=(6.4, 2.8))
x = np.arange(len(unk)); w = 0.36
ax.bar(x - w/2 - 0.01, unk['yes% if known'], w, color=BLUE, label='value known')
ax.bar(x + w/2 + 0.01, unk['yes% if unknown'], w, color=ORANGE, label="value = 'unknown'")
for xi, (kn, un) in enumerate(zip(unk['yes% if known'], unk['yes% if unknown'])):
    ax.text(xi + w/2, un + 0.4, f'{un:.1f}', ha='center', fontsize=7.5, color=INK2)
    ax.text(xi - w/2, kn + 0.4, f'{kn:.1f}', ha='center', fontsize=7.5, color=INK2)
ax.set_xticks(x, [f'{c}\n(n={n:,})' for c, n in zip(unk.index, unk['unknown rows'])])
ax.set_ylabel('% subscribed (yes)'); ax.set_ylim(0, 19); ax.legend(loc='upper right', ncols=2)
ax.set_title("'unknown' is not random noise: in default and education it carries signal")
save('unknown_rates'); plt.show()
""")
code(r"""
rate_table('default')
""")
md("""
**Decision #2 — PROPOSED: keep `unknown` as its own category in every column** (a no-op in `Preprocessor`).
- *Delete rows?* No: it throws away 26% of the data, and those rows are a different population (7.3% vs 12.7% yes),
  so the remaining data would no longer represent the bank's clients.
- *Fill with the mode?* No: in `default` the unknown group subscribes at 5.2% vs 12.9% — merging it into `no` erases the
  strongest signal in that column. Mode filling also *learns* from the data, so it could only run inside a
  `FilteredClassifier`, never in `Preprocessor`.
- *Keep as a category:* every Weka learner handles an extra nominal value, and the model can learn what "unknown" means.
  For `job`, `housing`, `loan` the gap is < 1 pp (harmless either way); for `marital` only 80 rows.

**Decision #3 — PROPOSED: keep `default` as it is.** Its value `yes` occurs only 3 times (all `y = no`), so on its own it says
nothing — but the column is not useless: `unknown` vs `no` is the 5.2% vs 12.9% split above. Merging `yes` into another
value would be a change we can't justify with 3 rows; J48 will never split on a 3-row branch anyway (minimum leaf size 2,
plus pruning). *Feedback on the worksheet:* it hints "drop default because of 3 yes"; the evidence says the opposite.
""")

# ---------------------------------------------------------------- 4
md("""
## 4. `pdays`, `previous`, `poutcome`: disguised missing data and an inconsistency (decisions #4 and #5)
""")
code(r"""
real = df['pdays'] != 999
print(f'pdays = 999: {(~real).sum():,} rows ({(~real).mean():.1%}); real values 0–{df.loc[real, "pdays"].max()} on {real.sum():,} rows')
print(f'mean pdays with 999 included = {df.pdays.mean():.1f} days; mean of real values = {df.loc[real, "pdays"].mean():.1f} days')
pd.crosstab([df['previous'] > 0, real], df['poutcome'], rownames=['previous > 0', 'pdays recorded'])
""")
code(r"""
groups = {
    'never contacted\n(previous = 0)': (df.previous == 0),
    'failure,\npdays = 999': (df.poutcome == 'failure') & ~real,
    'failure,\npdays recorded': (df.poutcome == 'failure') & real,
    'success\n(pdays recorded)': (df.poutcome == 'success'),
}
g = pd.DataFrame({k: rate(m) for k, m in groups.items()}, index=['calls', 'yes_rate']).T
fig, ax = plt.subplots(figsize=(6.4, 2.8))
bar_rates(ax, g.index, g['yes_rate'], g['calls'].astype(int), base=BASE)
ax.set_title('Previous-campaign history: 4,110 clients were contacted before but have pdays = 999')
save('pdays_history'); plt.show()
""")
code(r"""
b = pd.cut(df.loc[real, 'pdays'], [-1, 6, 30], labels=['0–6 days', '7+ days'])
YES[real].groupby(b, observed=True).agg(calls='size', yes_rate=lambda s: round(s.mean() * 100, 1))
""")
md("""
**What the data says**
1. `999` is a **code**, not a number of days: it drags the mean from 6.0 to 962.5. Any method that uses distances, means or
   a bell curve (Naive Bayes, Logistic regression, normalisation) is misled by it. J48 is not (it just splits at `pdays <= 27`).
2. The documentation says 999 = "not previously contacted", **but 4,110 rows have `pdays = 999` and `previous > 0`**, all with
   `poutcome = failure`. So 999 really means *"no day count recorded"*. The day count is recorded for every success and for
   only 142 failures — and those 142 subscribe at 51% vs 13%. So *whether* `pdays` is recorded is informative beyond `poutcome`.
3. `previous > 0` ⇔ `poutcome ≠ nonexistent` on **every** row: these two columns agree perfectly; `pdays` is the odd one out.

**Decision #4 — PROPOSED: recode `pdays = 999` as a missing value (`?` in ARFF); keep `pdays` numeric (0–27).**
- *Why missing:* point 2 shows 999 means "no day count recorded" — Lecture 3's **disguised missing data**. The honest fix is to
  make it explicit missing, so no learner ever sees a fake "999 days". This is a fixed row-by-row rule (no statistics computed),
  so it is allowed in `Preprocessor`; if a learner needs complete values (Weka's `Logistic` does), it fills them **inside its
  own training fold**, which respects the leakage rule.
- *Evidence (section 9):* J48's ROC-AUC rises from 0.70–0.71 to **0.73 on all 5 CV seeds** (PR-AUC 0.365 → 0.381);
  Naive Bayes and Logistic do not change (ROC-AUC 0.775 / 0.791 for every variant).
- *Why we lose almost nothing:* once 999 is missing, Weka's information gain of `pdays` is 0 — the day counts themselves say
  little (0–6 days: 65.7% yes, 7+: 58.5%). Its apparent strength was "recorded or not", which is nearly a copy of
  `poutcome = success` (all 1,373 successes are recorded). The only part not covered by `poutcome` is the 142 failures with a
  recorded day count. *Plausible reason J48 improves:* it no longer spends a split on a near-duplicate of `poutcome`
  (to be confirmed by looking at the two trees in M2).
- *Rejected alternatives:* leave 999 as a number (works for J48 by luck, misleads anything that uses means/distances; worst J48
  score); bins {`none`, `0-6`, `7+`} (my first proposal — clear to explain, but no gain for any model in Weka, so it adds a
  column change without evidence).

**Decision #5 — PROPOSED: do NOT add a "contacted before" flag.** The trustworthy source would be `previous > 0`, but that is
*exactly* `poutcome ≠ nonexistent` already. A flag would be a duplicate column (it double-counts the same evidence in Naive Bayes).
*Feedback on the plan:* row #5 was asking the right question (which column to trust), but the answer is "`poutcome` already is
the flag", so the rule becomes documentation, not code.
""")

# ---------------------------------------------------------------- 5
md("""
## 5. Duplicates, and the order of the cleaning rules (decision #6)
""")
code(r"""
exact = df.duplicated()
no_dur = df.drop(columns=['duration']).duplicated()
print(f'exact duplicate rows (all 21 columns)     : {exact.sum()}')
print(f'duplicates once duration is dropped        : {no_dur.sum():,}')
key = df.drop(columns=['duration', 'y']).astype(str).agg('|'.join, axis=1)
conflict = df.groupby(key)['y'].nunique()
print(f'input patterns (no duration) seen with BOTH y=yes and y=no: {(conflict > 1).sum()}')
df[df.duplicated(keep=False)].head(4)
""")
md("""
**Decision #6 — PROPOSED: remove the 12 exact duplicates (keep the first), on the RAW rows, before dropping `duration`
and before the split.**
- *Why remove:* if the same row lands in train and test, the test set partly measures memorisation. 12 rows is 0.03% of the data,
  so removing them cannot hurt.
- *Could they be two different people?* There is no client ID, so maybe — but all 21 values, including the call length in
  seconds and the same-day economic figures, match. Either way the effect is negligible; the leakage risk is not.
- **Order matters (feedback on `Preprocessor.java`):** the current TODO says *"removing duplicates should come after any rule
  that changes column values"*. That is wrong here: after dropping `duration`, 1,784 rows (instead of 12) become exact copies of another
  row although they were different calls (different lengths; 237 input patterns even occur with both answers). Deduplicating then would delete real data.
  **Correct order: remove duplicates → drop `duration` → recode `pdays` → split.**
- Bonus finding for the report: 237 input patterns occur with both `yes` and `no`, so **no model can be 100% correct** with
  these inputs — a natural ceiling.
""")

# ---------------------------------------------------------------- 6
md("""
## 6. Outliers: `age` and `campaign` (1.5 × IQR rule, Lecture 2)
""")
code(r"""
def iqr_report(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
    return pd.Series({'Q1': q1, 'Q3': q3, 'high fence': hi, 'outliers': int(((s < lo) | (s > hi)).sum()), 'max': s.max()})
pd.DataFrame({c: iqr_report(df[c]) for c in ['age', 'campaign', 'previous']}).round(1)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
ab = pd.cut(df.age, [0, 24, 34, 44, 59, 120], labels=['<25', '25–34', '35–44', '45–59', '60+'])
t = YES.groupby(ab, observed=True).agg(['size', 'mean'])
bar_rates(axes[0], t.index, (t['mean'] * 100).round(1), t['size'], base=BASE)
axes[0].set_xlabel('age band'); axes[0].set_title('age: the "outliers" (60+) subscribe most')
cb = pd.cut(df.campaign, [0, 1, 2, 3, 5, 10, 60], labels=['1', '2', '3', '4–5', '6–10', '>10'])
t = YES.groupby(cb, observed=True).agg(['size', 'mean'])
bar_rates(axes[1], t.index, (t['mean'] * 100).round(1), t['size'], base=BASE)
axes[1].set_xlabel('calls to this client in this campaign'); axes[1].set_title('campaign: more calls, fewer yes')
plt.tight_layout(); save('age_campaign'); plt.show()
""")
md("""
**Decision #9 — PROPOSED: keep `age` and `campaign` unchanged (no removal, no capping); discuss the `campaign` caveat in the report.**
- The IQR rule flags 469 ages (above 69.5) and 2,406 campaign values (above 6). They are **real but extreme**, not errors:
  ages 17–98 are plausible, and an auto-dialler calling someone 56 times is plausible.
- Removing the age "outliers" would delete the group with the *highest* yes-rate (60+: 39.6%) — outlier ≠ noise.
- J48 only cares about the order of values, so extremes cannot distort it. If the Step 3 model is scale-sensitive,
  normalisation goes inside the `FilteredClassifier`.
- *Caveat:* `campaign` is the count **at the client's last call**, and calling stops after a "yes". People who said yes on
  call 1 have `campaign = 1` forever; people who keep saying no keep climbing. So part of the falling curve is how the data was
  recorded, not a property of the client. It is still known before the call ("this is call number k"), so it passes the leakage test.
""")

# ---------------------------------------------------------------- 7
md("""
## 7. Redundancy and relevance (decision #7)
""")
code(r"""
econ = ['emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
df[econ].corr().round(2)
""")
code(r"""
print('distinct values:', {c: df[c].nunique() for c in econ})
print('distinct combinations of the 5 indicators:', len(df[econ].drop_duplicates()))
rate_table('nr.employed').sort_index()
""")
code(r"""
o = pd.crosstab(df['contact'], df['y']).values.astype(float)
e = o.sum(1, keepdims=True) * o.sum(0, keepdims=True) / o.sum()
print(f'chi2(contact, y) = {((o - e) ** 2 / e).sum():.1f}  (critical value 10.83 at p = 0.001, 1 df) -> strongly related')
rate_table('contact')
""")
md("""
### Which attributes carry the most information? (Weka `InfoGainAttributeEval`)

Information gain of each attribute about `y`, computed by Weka on the proposed cleaned data (variant D from section 9).
This is **exploratory** — it looks at all rows. Real attribute selection (Step 3) must run inside each CV fold.
""")
code(r"""
ig = pd.read_csv('m1_infogain.csv').sort_values('info_gain')
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh(ig['attribute'], ig['info_gain'], color=BLUE, height=0.62)
ax.grid(axis='y', visible=False); ax.grid(axis='x', visible=True)
for yi, v in enumerate(ig['info_gain']):
    ax.text(v + 0.0006, yi, f'{v:.3f}', va='center', fontsize=7.5, color=INK2)
ax.set_xlabel('information gain about y (bits)')
ax.set_title('Attribute ranking (Weka InfoGain, duration excluded)')
save('infogain'); plt.show()
print('pdays scores 0 once 999 is missing: the real day counts add nothing beyond poutcome (see decision #4).')
ig.sort_values('info_gain', ascending=False).reset_index(drop=True)
""")
md("""
**Decision #7 — PROPOSED: keep all five economic indicators in `Preprocessor`; any removal is Step 3 attribute selection
inside a `FilteredClassifier`.**
- They are highly redundant (`euribor3m`–`emp.var.rate` r = 0.97, `euribor3m`–`nr.employed` 0.95) and they top the InfoGain
  ranking. Redundancy does not hurt J48 (it picks one), but it double-counts in Naive Bayes — that is a Step 3 argument.
- Choosing *which* to drop by looking at correlations on all rows is itself learning from data, so it does not belong before the split.
- **Important caveat for the report:** there are only 375 distinct combinations of the five figures and `nr.employed` has only
  11 values — each one is a *period of time*. The indicators act as a **calendar**: e.g. `nr.employed = 5228.1` (mid-2008) → 5.3% yes,
  `4963.6` (late 2010) → 47.4%. A model can learn "which period was good" rather than "which client is good". That is fine for a
  random split, but it explains why performance collapses on future periods (section 8).

At the bottom of the ranking, `housing`, `loan` and `day_of_week` carry almost no information (< 0.001 bits). We still keep
them in `Preprocessor`: dropping them is a learned choice and belongs to Step 3 attribute selection, where it can be tested.

`contact` (χ² = 863 ≫ 10.83): keep — mobile 14.7% vs landline 5.2%. `poutcome` is not redundant despite `previous`: it adds the outcome.
""")

# ---------------------------------------------------------------- 8
md("""
## 8. Time order and drift (decision #8)
""")
code(r"""
block = np.arange(len(df)) // 2000
yr = YES.groupby(block).mean() * 100
eu = df['euribor3m'].groupby(block).mean()
xs = yr.index * 2000 + 1000
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
a1.plot(xs, yr.values, color=BLUE, linewidth=2, marker='o', markersize=4)
a1.set_ylabel('% subscribed'); a1.set_title('Subscription rate climbs over time while the interest rate falls')
a1.annotate(f'{yr.iloc[0]:.1f}%', (xs[0], yr.iloc[0]), xytext=(4, 6), textcoords='offset points', fontsize=7.5, color=INK2)
a1.annotate(f'{yr.iloc[-1]:.1f}%', (xs[-1], yr.iloc[-1]), xytext=(-30, 0), textcoords='offset points', fontsize=7.5, color=INK2)
a2.plot(xs, eu.values, color=BLUE, linewidth=2)
a2.set_ylabel('euribor 3m (%)'); a2.set_xlabel('row number in the file (= date order, May 2008 → Nov 2010), blocks of 2,000 calls')
cut = int(0.8 * len(df))
for a in (a1, a2):
    a.axvline(cut, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
a1.text(cut + 300, yr.max() * 0.9, 'last 20%\nof rows', fontsize=7.5, color=INK2)
plt.tight_layout(); save('drift_over_time'); plt.show()
print(f'yes-rate in first 80% of rows: {YES[:cut].mean():.1%}   last 20%: {YES[cut:].mean():.1%}')
""")
md("""
**Decision #8 — PROPOSED: main results use a stratified random 80/20 split (seed 1); a chronological split is used only in
the drift experiment.**
- A date split gives a training file with 6.4% yes and a test file with 30.8% yes — the test would mostly measure how much the
  world changed (2008 crisis → 2010), and the two files would not share the class balance the rubric's evaluation assumes.
- The rubric's 10-fold cross-validation is itself a stratified random procedure; the held-out test file should match it.
- *Honest limitation* (put it in the report): the random split mixes all periods into both files, and together with the
  "calendar" indicators (section 7) this makes our scores **optimistic for future campaigns**. The feasibility run measured it:
  logistic regression ROC-AUC 0.79 random vs 0.75 chronological; the pruned tree 0.78 vs 0.66. That is exactly what the
  `DriftExperiment` stretch goal should show.
""")

# ---------------------------------------------------------------- 9
md("""
## 9. Does the cleaning change what Weka learns? (before/after check)

`eda/m1_weka_check.py` wrote four ARFF variants and ran **real Weka** classifiers on each with 10-fold CV (seed 1):

| Variant | Rules applied |
|---|---|
| A | raw, `duration` dropped (the minimum) |
| B | A + 12 exact duplicates removed |
| C | B + `pdays` → `pdays_bin` {none, 0-6, 7+} (alternative) |
| D | B + `pdays = 999` → missing `?` (**proposed**) |
""")
code(r"""
res = pd.read_csv('m1_weka_check.csv')
cols = ['roc_auc', 'pr_auc', 'recall_yes', 'precision_yes', 'f1_yes', 'accuracy_%', 'wall_s_10fold']
res.pivot_table(index='model', columns='variant', values='roc_auc').round(3)
""")
code(r"""
res.set_index(['model', 'variant'])[cols].sort_index().round(3)
""")
md("""
### Is the J48 difference bigger than cross-validation noise?
The 10 folds are drawn at random, so one run can be lucky. Same model, 5 different fold seeds:
""")
code(r"""
seeds = pd.read_csv('m1_j48_seeds.csv')
seeds.pivot_table(index='seed', columns='variant', values=['roc_auc', 'pr_auc']).round(3)
""")
code(r"""
seeds.groupby('variant')[['roc_auc', 'pr_auc']].agg(['mean', 'min', 'max']).round(3)
""")
md("""
**Reading:**
- Removing the 12 duplicates (A → B) changes nothing measurable, as expected; it is done for correctness, not for score.
- Binning `pdays` (C) is inside the noise for every model. Naive Bayes only trades precision for recall (same ROC-AUC).
- 999 → missing (D) lifts J48 on **every** seed (min 0.729 vs max 0.711 for the raw data) and leaves the others unchanged → decision #4.
- *Cross-step finding for Peer B (Step 2):* default J48 ranks clients clearly worse than Logistic (0.73 vs 0.79 ROC-AUC). Its
  default leaves are tiny (minimum 2 rows), which gives coarse probabilities; the feasibility run reached 0.78 with leaves of
  at least 50 rows. Tuning `-M` (minNumObj) is worth a row in the Step 2 experiments.
- Peer B repeats this comparison in Java in M2 (the plan's "before/after screening table").
""")


# ---------------------------------------------------------------- 10
md("""
## 10. Proposed cleaned schema (for `docs/data-contract.md`)
""")
code(r"""
clean = df.drop_duplicates().drop(columns=['duration']).copy()
clean['pdays'] = clean['pdays'].astype(float).where(clean['pdays'] != 999)   # 999 -> missing
print(clean.shape, f"yes-rate {clean.y.eq('yes').mean():.2%}")
print('expected split sizes (80/20 stratified):',
      round(len(clean) * 0.8), 'train /', round(len(clean) * 0.2), 'test (exact counts come from Preprocessor)')
clean['pdays'].describe().round(2)
""")
md("""
| Step (in this order) | Rows | Columns |
|---|---|---|
| raw file | 41,188 | 21 |
| remove 12 exact duplicates (#6) | 41,176 | 21 |
| drop `duration` (#1) | 41,176 | 20 |
| `pdays = 999` → missing `?` (#4) | 41,176 | 20 |
| keep `unknown`, `default`, outliers, economic indicators (#2, #3, #7, #9) | 41,176 | 20 |
| stratified 80/20 split, seed 1 (#8) | ≈ 32,941 / 8,235 | 20 |

The full attribute table is in `docs/data-contract.md` → *Cleaned schema (PROPOSED)*.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
Path(__file__).with_name("02_m1_analysis.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote 02_m1_analysis.ipynb")
