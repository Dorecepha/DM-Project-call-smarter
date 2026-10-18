"""Figures for the M1 kick-off deck (slides/m1-kickoff/m1_kickoff.tex).

Exploration only (Python is allowed for charts, not for the graded program).
Run from anywhere:  python slides/m1-kickoff/make_figures.py
Inputs : code/data/raw/bank-additional-full.csv, eda/m1_weka_check.csv, eda/m1_j48_seeds.csv, eda/m1_infogain.csv
Output : slides/m1-kickoff/figures/*.pdf  (vector, sized for a 16:9 Beamer frame)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "code" / "data" / "raw" / "bank-additional-full.csv"
EDA = ROOT / "eda"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

# ── Palette (same as the M1 explainer page) ────────────────────────────────
YES = "#008A72"    # subscribers / proposed option
UNK = "#C8680A"    # "unknown" values, late rows, things to look at
NO = "#9AA5B2"     # neutral comparison
BAD = "#B3261E"    # leakage
INK = "#15202B"
MUTED = "#56636F"
LINE = "#D5DCE4"
SUNK = "#E9EDF2"

# ── Font: Fira Sans if available (matches the deck), else DejaVu Sans ──────
for p in [Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/fira"),
          Path.home() / "AppData/Local/Microsoft/Windows/Fonts", Path("C:/Windows/Fonts")]:
    if p.exists():
        for f in p.glob("FiraSans-*.otf"):
            font_manager.fontManager.addfont(str(f))
family = "Fira Sans" if any("Fira Sans" == f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

plt.rcParams.update({
    "font.family": family, "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlepad": 6, "axes.labelsize": 7.5,
    "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": LINE, "grid.linewidth": .6, "text.color": INK,
    "savefig.bbox": "tight", "savefig.pad_inches": .03, "pdf.fonttype": 42 if family == "DejaVu Sans" else 3,
    "legend.frameon": False, "legend.fontsize": 7,
})

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)

def base_line(ax, value, horizontal=True, label=None):
    kw = dict(color=INK, lw=.9, ls=(0, (3, 3)), alpha=.6, zorder=3)
    (ax.axvline if horizontal else ax.axhline)(value, **kw)
    if label:
        if horizontal:
            ax.text(value, 1.0, " " + label, transform=ax.get_xaxis_transform(), fontsize=6.5, color=MUTED, va="bottom")
        else:
            ax.text(1.0, value, label, transform=ax.get_yaxis_transform(), fontsize=6.5, color=MUTED, ha="right", va="bottom")

def hbars(ax, labels, values, colors, fmt, xmax, base=None, base_label=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=.66, zorder=2)
    for yi, v in zip(y, values):
        ax.text(v + xmax * .012, yi, fmt(v), va="center", fontsize=7, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_ylim(-.6, len(labels) - .4 + (.55 if base_label else 0))
    if base is not None:
        base_line(ax, base, True, None)
        if base_label:
            ax.text(base + xmax * .012, len(labels) - .55, f"{base_label} {base:.1f}%", fontsize=6.3, color=MUTED, va="center")

df = pd.read_csv(RAW, sep=";")
y = df["y"].eq("yes")
N, YES_N = len(df), int(y.sum())
BASE = y.mean() * 100
print(f"{N} rows, {YES_N} yes ({BASE:.2f}%)  font={family}")

# ── 1. Waffle: about 11 in 100 ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(1.55, 1.55))
k = round(BASE)
for i in range(100):
    r, c = divmod(i, 10)
    ax.add_patch(Rectangle((c, 9 - r), .84, .84, color=YES if i < k else NO, alpha=1 if i < k else .45, lw=0))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.axis("off")
save(fig, "f01_waffle")

# ── 2. Thresholds on seven toy clients ─────────────────────────────────────
clients = [(.9, 1), (.8, 0), (.6, 1), (.4, 0), (.3, 1), (.2, 0), (.1, 0)]
fig, axes = plt.subplots(3, 1, figsize=(3.05, 1.75), sharex=True)
for ax, t in zip(axes, [.25, .5, .75]):
    tp = sum(1 for s, c in clients if s >= t and c); fp = sum(1 for s, c in clients if s >= t and not c)
    fn = sum(1 for s, c in clients if s < t and c); tn = 7 - tp - fp - fn
    ax.axvspan(t, 1.02, color=UNK, alpha=.09, lw=0)
    ax.axhline(0, color=LINE, lw=1.2, zorder=1)
    ax.axvline(t, color=UNK, lw=1.4, zorder=2)
    for s, c in clients:
        ax.scatter(s, 0, s=70, zorder=3, color=YES if c else "white", edgecolor=YES if c else NO, linewidth=1.5)
    prec = f"{tp / (tp + fp):.0%}" if tp + fp else "–"
    ax.text(-.02, 0, f"threshold {t:.2f}", ha="right", va="center", fontsize=7.5, color=UNK, weight="semibold")
    ax.text(1.06, 0, f"call {tp + fp}   precision {prec}   recall {tp / 3:.0%}   accuracy {(tp + tn) / 7:.0%}",
            ha="left", va="center", fontsize=7.3)
    ax.set_ylim(-1, 1); ax.set_yticks([]); ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
axes[-1].set_xticks([0, .25, .5, .75, 1]); axes[-1].set_xlim(-.02, 1.02)
axes[-1].set_xlabel("model score (shaded = we call)")
save(fig, "f02_thresholds")

# ── 3. Leakage: yes-rate by call length + model with/without duration ─────
bins = [(0, 60, "< 1 min"), (60, 120, "1–2 min"), (120, 180, "2–3 min"), (180, 300, "3–5 min"),
        (300, 600, "5–10 min"), (600, 960, "10–16 min"), (960, 10**6, "> 16 min")]
rates = [y[(df.duration >= lo) & (df.duration < hi)].mean() * 100 for lo, hi, _ in bins]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.3, 1.7), gridspec_kw={"width_ratios": [1.35, 1], "wspace": .5})
hbars(a1, [b[2] for b in bins], rates, [YES] * 7, lambda v: f"{v:.1f}%", 72, BASE, "overall")
a1.set_title("Yes-rate by call length")
# Feasibility run (feasibility/results.txt): pruned tree, 10-fold CV
vals = {"ROC-AUC": (.78, .94), "Recall (yes)": (.28, .53)}
x = np.arange(2)
a2.bar(x - .19, [v[0] for v in vals.values()], .36, color=NO, label="without duration", zorder=2)
a2.bar(x + .19, [v[1] for v in vals.values()], .36, color=BAD, label="with duration", zorder=2)
for i, (lo, hi) in enumerate(vals.values()):
    a2.text(i - .19, lo + .02, f"{lo:.2f}", ha="center", fontsize=7); a2.text(i + .19, hi + .02, f"{hi:.2f}", ha="center", fontsize=7)
a2.set_xticks(x, list(vals)); a2.set_ylim(0, 1.08); a2.yaxis.grid(True); a2.set_axisbelow(True)
a2.tick_params(axis="x", length=0)
a2.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, handlelength=1, columnspacing=1)
a2.set_title("Pruned tree, 10-fold CV")
save(fig, "f03_duration")

# ── 4. "unknown" vs known yes-rate ──────────────────────────────────────────
cols = ["default", "education", "marital", "housing", "job"]
rows = []
for c in cols:
    u = df[c].eq("unknown")
    rows.append((c if c != "housing" else "housing / loan", int(u.sum()), y[u].mean() * 100, y[~u].mean() * 100))
fig, ax = plt.subplots(figsize=(2.9, 2.05))
yy = np.arange(len(rows))[::-1]
ax.barh(yy + .19, [r[2] for r in rows], .36, color=UNK, label="unknown", zorder=2)
ax.barh(yy - .19, [r[3] for r in rows], .36, color=YES, label="known", zorder=2)
for yi, r in zip(yy, rows):
    ax.text(r[2] + .3, yi + .19, f"{r[2]:.1f}%", va="center", fontsize=6.5)
    ax.text(r[3] + .3, yi - .19, f"{r[3]:.1f}%", va="center", fontsize=6.5)
ax.set_yticks(yy, [f"{r[0]}\n{r[1]:,} unknown" for r in rows], fontsize=6.8)
ax.set_xlim(0, 19); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
base_line(ax, BASE, True, f"overall {BASE:.1f}%")
ax.legend(loc="lower right", handlelength=1)
ax.set_xlabel("yes-rate (%)")
save(fig, "f04_unknown")

# ── 5. J48 ROC-AUC over five CV seeds, three pdays options ─────────────────
seeds = pd.read_csv(EDA / "m1_j48_seeds.csv")
names = {"A raw (duration dropped)": "999 kept as a number", "C + pdays binned": "pdays binned",
         "D + pdays 999 as missing (proposed)": "999 → missing (proposed)"}
fig, ax = plt.subplots(figsize=(4.6, 1.3))
for i, (key, lab) in enumerate(names.items()):
    v = seeds.loc[seeds.variant == key, "roc_auc"].to_numpy()
    yi = 2 - i
    ax.add_patch(Rectangle((v.min() - .0008, yi - .22), v.max() - v.min() + .0016, .44, color=SUNK, lw=0, zorder=1))
    ax.scatter(v, [yi] * len(v), s=46, zorder=3, color=YES if "proposed" in key else NO, edgecolor="white", linewidth=1)
    ax.text(v.max() + .0018, yi, f"{v.min():.3f}–{v.max():.3f}", va="center", fontsize=7, color=INK)
ax.set_yticks([2, 1, 0], list(names.values())); ax.tick_params(axis="y", length=0)
ax.set_xlim(.69, .742); ax.set_ylim(-.6, 2.6); ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.set_xlabel("J48 ROC-AUC (each dot = one 10-fold CV with a different seed)")
save(fig, "f05_seeds")

# ── 6. Outliers: age and campaign yes-rates ─────────────────────────────────
age_bins = [(17, 25, "17–24"), (25, 30, "25–29"), (30, 40, "30–39"), (40, 50, "40–49"), (50, 60, "50–59"), (60, 200, "60+")]
camp_bins = [(1, 2, "1"), (2, 3, "2"), (3, 4, "3"), (4, 6, "4–5"), (6, 11, "6–10"), (11, 999, "11+")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.0, 1.55), gridspec_kw={"wspace": .62})
for ax, col, bb, title, hi in [(a1, "age", age_bins, "Yes-rate by age", 60), (a2, "campaign", camp_bins, "Yes-rate by calls this campaign", 999)]:
    r = [y[(df[col] >= lo) & (df[col] < h)].mean() * 100 for lo, h, _ in bb]
    n = [int(((df[col] >= lo) & (df[col] < h)).sum()) for lo, h, _ in bb]
    colors = [UNK if lo >= hi or (col == "campaign" and lo >= 11) else YES for lo, h, _ in bb]
    hbars(ax, [f"{b[2]}  ({k:,})" for b, k in zip(bb, n)], r, colors, lambda v: f"{v:.1f}%", 48, BASE, "overall")
    ax.set_title(title)
save(fig, "f06_age_campaign")

# ── 7. Correlation of the five economic indicators ─────────────────────────
ind = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
cm = df[ind].corr().to_numpy()
fig, ax = plt.subplots(figsize=(2.2, 1.9))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#FFFFFF", YES])
ax.imshow(np.abs(cm), cmap=cmap, vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(cm[i, j]) > .6 else INK)
short = ["emp.var", "cons.price", "cons.conf", "euribor3m", "nr.empl"]
ax.set_xticks(range(5), short, rotation=40, ha="right"); ax.set_yticks(range(5), short)
ax.tick_params(length=0); ax.spines[:].set_visible(False)
save(fig, "f07_corr")

# ── 8. nr.employed acts as a calendar ──────────────────────────────────────
g = df.groupby("nr.employed").agg(calls=("y", "size"), rate=("y", lambda s: s.eq("yes").mean() * 100)).sort_index(ascending=False)
fig, ax = plt.subplots(figsize=(2.55, 1.9))
hbars(ax, [f"{v:g}  ({c:,})" for v, c in zip(g.index, g.calls)], g.rate.to_numpy(),
      [UNK if v < 5099 else YES for v in g.index], lambda v: f"{v:.0f}%", 68, BASE, None)
ax.set_xlabel("yes-rate (%)"); ax.tick_params(axis="y", labelsize=6.3)
save(fig, "f08_nremployed")

# ── 9. Weka InfoGain ranking ───────────────────────────────────────────────
ig = pd.read_csv(EDA / "m1_infogain.csv")
fig, ax = plt.subplots(figsize=(2.75, 2.2))
yy = np.arange(len(ig))[::-1]
ax.barh(yy, ig.info_gain, color=[UNK if i < 5 else YES for i in range(len(ig))], height=.7, zorder=2)
for yi, v in zip(yy, ig.info_gain):
    ax.text(v + .0015, yi, "0" if v == 0 else ("<.001" if v < .001 else f"{v:.3f}"), va="center", fontsize=6)
ax.set_yticks(yy, ig.attribute, fontsize=6.4); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, .118); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlabel("information gain about y (bits)")
save(fig, "f09_infogain")

# ── 10. Drift: yes-rate and euribor per twentieth of the file ──────────────
edges = np.linspace(0, N, 21).astype(int)
dr = [y.iloc[a:b].mean() * 100 for a, b in zip(edges[:-1], edges[1:])]
eu = [df.euribor3m.iloc[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.2, 2.0), sharex=True, gridspec_kw={"height_ratios": [1.8, 1], "hspace": .4})
xs = np.arange(1, 21)
a1.bar(xs, dr, .78, color=[UNK if i >= 16 else YES for i in range(20)], zorder=2)
for i in (0, 14, 19):
    a1.text(xs[i], dr[i] + 1.2, f"{dr[i]:.1f}%", ha="center", fontsize=6.8)
a1.axhline(BASE, color=INK, lw=.9, ls=(0, (3, 3)), alpha=.6)
a1.text(.6, BASE + 1.2, f"overall {BASE:.1f}%", fontsize=6.5, color=MUTED)
a1.set_ylim(0, 60); a1.yaxis.grid(True); a1.set_axisbelow(True); a1.set_ylabel("yes-rate (%)")
a1.set_title("Each bar = 1/20 of the file (≈ 2,059 calls), oldest first · amber = last 20%")
a2.plot(xs, eu, color=INK, lw=1.6, marker="o", ms=3)
a2.set_ylim(0, 5.6); a2.set_yticks([0, 2.5, 5]); a2.yaxis.grid(True); a2.set_ylabel("euribor3m (%)")
a2.set_xticks([1, 20], ["May 2008", "Nov 2010"]); a2.tick_params(axis="x", length=0)
save(fig, "f10_drift")

# ── 11. Train/test yes-share: date split vs stratified ─────────────────────
cut = int(N * .8)
chrono = (y.iloc[:cut].mean() * 100, y.iloc[cut:].mean() * 100)
rng = np.random.default_rng(1)
test_idx = np.concatenate([rng.choice(np.flatnonzero(y == v), int(round((y == v).sum() * .2)), replace=False) for v in (True, False)])
mask = np.zeros(N, bool); mask[test_idx] = True
strat = (y[~mask].mean() * 100, y[mask].mean() * 100)
fig, ax = plt.subplots(figsize=(2.4, 1.85))
x = np.arange(2)
ax.bar(x - .19, [chrono[0], strat[0]], .36, color=NO, label="train (80%)", zorder=2)
ax.bar(x + .19, [chrono[1], strat[1]], .36, color=[UNK, YES], label="test (20%)", zorder=2)
for i, (a, b) in enumerate([chrono, strat]):
    ax.text(i - .19, a + .8, f"{a:.1f}%", ha="center", fontsize=7); ax.text(i + .19, b + .8, f"{b:.1f}%", ha="center", fontsize=7)
ax.set_xticks(x, ["date split", "stratified random"]); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 36); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_ylabel("share of yes (%)")
ax.legend(loc="upper right", handlelength=1)
save(fig, "f11_split")

# ── 12. Weka before/after: ROC-AUC per model and variant ───────────────────
wk = pd.read_csv(EDA / "m1_weka_check.csv")
var = {"A raw (duration dropped)": ("A raw", NO, "o"), "B + duplicates removed": ("B + dedup", NO, "s"),
       "C + pdays binned": ("C + pdays bins", NO, "^"), "D + pdays 999 as missing (proposed)": ("D + 999 → ? (proposed)", YES, "D")}
models = ["Logistic", "NaiveBayes", "J48", "ZeroR"]
fig, ax = plt.subplots(figsize=(5.0, 1.45))
for i, m in enumerate(models):
    ax.axhline(i, color=SUNK, lw=9, zorder=1)
for j, (key, (lab, col, mk)) in enumerate(var.items()):
    sub = wk[wk.variant == key].set_index("model")
    off = (1.5 - j) * .16
    ax.scatter([sub.loc[m, "roc_auc"] for m in models], np.arange(4) + off, color=col, marker=mk, s=24,
               edgecolor="white", linewidth=.6, zorder=3, label=lab)
d = wk[wk.variant == "D + pdays 999 as missing (proposed)"].set_index("model")
for i, m in enumerate(models):
    ax.text(d.loc[m, "roc_auc"] + .006, i - .24, f"{d.loc[m, 'roc_auc']:.3f}", fontsize=6.8, color=YES, va="center")
ax.set_yticks(range(4), ["Logistic", "Naive Bayes", "J48", "ZeroR"]); ax.tick_params(axis="y", length=0)
ax.set_ylim(-.5, 3.5)
ax.set_xlim(.47, .83); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlabel("ROC-AUC (10-fold CV, seed 1)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handletextpad=.3, columnspacing=1.2, fontsize=6.8)
save(fig, "f12_weka")


# ════════════════════════════════════════════════════════════════════════
# Crash-course figures (for teammates new to data mining)
# ════════════════════════════════════════════════════════════════════════

# ── 13. A model is nested if-else learned from data (real split numbers) ──
low = df["nr.employed"] < 5087.65
succ = df["poutcome"].eq("success")
def leaf(mask):
    return y[mask].mean() * 100, int(mask.sum())
nodes = {
    "root": leaf(pd.Series(True, index=df.index)),
    "low": leaf(low), "high": leaf(~low),
    "low_s": leaf(low & succ), "low_n": leaf(low & ~succ),
    "high_s": leaf(~low & succ), "high_n": leaf(~low & ~succ),
}
fig, ax = plt.subplots(figsize=(5.3, 2.05))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
def box(x, yv, title, key, w=2.1, h=.78, leafbox=False):
    rate, n = nodes[key]
    col = YES if rate > 30 else (NO if leafbox else LINE)
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, yv - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                 fc="white" if not leafbox else (YES if rate > 30 else SUNK), ec=col, lw=1.2, alpha=1 if not leafbox else (.16 if rate > 30 else 1)))
    ax.text(x, yv + .14, title, ha="center", va="center", fontsize=7.2, weight="semibold")
    ax.text(x, yv - .17, f"{rate:.1f}% yes  ·  {n:,} calls", ha="center", va="center", fontsize=6.8, color=MUTED)
def edge(x1, y1, x2, y2, lab):
    ax.annotate("", xy=(x2, y2 + .39), xytext=(x1, y1 - .39), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=.9, shrinkA=0, shrinkB=0))
    ax.text((x1 + x2) / 2 + (.08 if x2 > x1 else -.08), (y1 + y2) / 2, lab, fontsize=6.6, color=UNK, ha="left" if x2 > x1 else "right", va="center")
box(5, 3.7, "all calls", "root", w=2.0)
box(2.5, 2.2, "nr.employed < 5087.65", "low", w=2.5); box(7.5, 2.2, "nr.employed ≥ 5087.65", "high", w=2.5)
for x, k, t in [(1.25, "low_s", "poutcome = success"), (3.75, "low_n", "otherwise"), (6.25, "high_s", "poutcome = success"), (8.75, "high_n", "otherwise")]:
    box(x, .55, t, k, w=2.3, leafbox=True)
edge(5, 3.7, 2.5, 2.2, "yes"); edge(5, 3.7, 7.5, 2.2, "no")
for px, cx in [(2.5, 1.25), (2.5, 3.75), (7.5, 6.25), (7.5, 8.75)]:
    edge(px, 2.2, cx, .55, "yes" if cx in (1.25, 6.25) else "no")
save(fig, "f13_tree")

# ── 14. Memorising vs learning: tree size vs train/test ROC-AUC ───────────
try:
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import roc_auc_score
    X = pd.get_dummies(df.drop(columns=["y", "duration"]), dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=1)
    leaves = [2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1]
    tr, te = [], []
    for m in leaves:
        t = DecisionTreeClassifier(min_samples_leaf=m, random_state=1).fit(Xtr, ytr)
        tr.append(roc_auc_score(ytr, t.predict_proba(Xtr)[:, 1])); te.append(roc_auc_score(yte, t.predict_proba(Xte)[:, 1]))
    fig, ax = plt.subplots(figsize=(3.2, 1.95))
    xs = np.arange(len(leaves))
    ax.plot(xs, tr, color=NO, lw=2, marker="o", ms=3.5, label="score on training rows (seen)")
    ax.plot(xs, te, color=YES, lw=2, marker="o", ms=3.5, label="score on test rows (unseen)")
    best = int(np.argmax(te))
    ax.annotate(f"best on unseen\n{te[best]:.2f}", xy=(best, te[best]), xytext=(best - 2.6, te[best] - .17), fontsize=6.6,
                color=YES, arrowprops=dict(arrowstyle="-", color=YES, lw=.7))
    ax.annotate(f"memorised\n{tr[-1]:.2f} vs {te[-1]:.2f}", xy=(xs[-1], te[-1]), xytext=(xs[-1] - 2.4, .58), fontsize=6.6,
                color=UNK, arrowprops=dict(arrowstyle="-", color=UNK, lw=.7))
    ax.set_xticks(xs[::2], [str(l) for l in leaves][::2]); ax.set_xlabel("minimum rows per leaf  (← simpler tree · bigger tree →)")
    ax.set_ylim(.5, 1.02); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_ylabel("ROC-AUC")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4)
    save(fig, "f14_overfit")
    print("overfit:", [round(v, 3) for v in tr], [round(v, 3) for v in te])
except ImportError:
    print("scikit-learn not installed: skipped f14_overfit (pip install scikit-learn)")

# ── 15. 10-fold cross-validation ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.0, 1.95))
for r in range(10):
    for c in range(10):
        test = r == c
        ax.add_patch(Rectangle((c * 1.0, 9 - r), .9, .78, color=UNK if test else YES, alpha=1 if test else .28, lw=0))
    ax.text(-.25, 9 - r + .39, f"run {r + 1}", ha="right", va="center", fontsize=6.3, color=MUTED)
ax.text(10.2, 9.4, "score 1", fontsize=6.3, va="center", color=MUTED); ax.text(10.2, .4, "score 10", fontsize=6.3, va="center", color=MUTED)
ax.text(10.2, 4.9, "→ average", fontsize=6.8, va="center", weight="semibold")
ax.set_xlim(-2.1, 13.4); ax.set_ylim(-1.7, 10); ax.axis("off")
ax.add_patch(Rectangle((0, -.75), .9, .5, color=YES, alpha=.28, lw=0)); ax.text(1.1, -.5, "train on these 9 parts", fontsize=6.3, va="center")
ax.add_patch(Rectangle((0, -1.55), .9, .5, color=UNK, lw=0)); ax.text(1.1, -1.3, "test on the 1 part left out", fontsize=6.3, va="center")
save(fig, "f15_cv")

# ── 16. Reading a box plot: age, with the 1.5 × IQR fences ────────────────
q1, med, q3 = df.age.quantile([.25, .5, .75])
iqr = q3 - q1; hi = q3 + 1.5 * iqr
fig, ax = plt.subplots(figsize=(5.2, 1.3))
ax.add_patch(Rectangle((q1, -.3), q3 - q1, .6, fc=YES, alpha=.18, ec=YES, lw=1.2))
ax.plot([med, med], [-.3, .3], color=YES, lw=2)
ax.plot([df.age.min(), q1], [0, 0], color=MUTED, lw=1); ax.plot([q3, hi], [0, 0], color=MUTED, lw=1)
ax.plot([hi, hi], [-.18, .18], color=MUTED, lw=1)
out = df.age[df.age > hi]
ax.scatter(out.sample(min(150, len(out)), random_state=1), np.random.default_rng(1).uniform(-.12, .12, min(150, len(out))),
           s=6, color=UNK, alpha=.6, lw=0)
ax.axvline(hi, color=UNK, lw=1, ls=(0, (3, 3)))
ax.text(q1 - .4, .42, f"Q1 = {q1:.0f}", ha="right", fontsize=6.8)
ax.text(med, .42, f"median {med:.0f}", ha="center", fontsize=6.8, color=YES)
ax.text(q3 + .4, .42, f"Q3 = {q3:.0f}", ha="left", fontsize=6.8)
ax.text(hi + .6, .42, f"fence = Q3 + 1.5 × IQR = {hi:.1f}", fontsize=6.8, color=UNK)
ax.text(hi + .6, -.42, f"{len(out)} ages above the fence (up to {df.age.max()})", fontsize=6.8, color=UNK, va="top")
ax.annotate("", xy=(q3, -.5), xytext=(q1, -.5), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=.8))
ax.text((q1 + q3) / 2, -.6, f"IQR = {iqr:.0f}", ha="center", va="top", fontsize=6.8, color=MUTED)
ax.set_ylim(-.9, .62); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("age")
save(fig, "f16_box")

# ── 17. What correlation r looks like (illustration, synthetic points) ──
fig, axes = plt.subplots(1, 3, figsize=(4.6, 1.45), gridspec_kw={"wspace": .25})
rng = np.random.default_rng(7)
for ax, r, note in zip(axes, [0.0, 0.5, 0.97], ["unrelated", "loosely related", "near-copies"]):
    xv = rng.normal(size=300); yv = r * xv + np.sqrt(1 - r ** 2) * rng.normal(size=300)
    ax.scatter(xv, yv, s=4, color=YES, alpha=.5, lw=0)
    ax.set_title(f"r = {r:.2f}: {note}", loc="center", fontsize=7.3)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[["left", "bottom"]].set_color(LINE)
save(fig, "f17_scatter")

# ── 18. Information gain intuition: splitting by poutcome ─────────────────
def H(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
groups = df.groupby("poutcome").y.agg(lambda s: s.eq("yes").mean())
sizes = df.poutcome.value_counts()
Hy = H(y.mean()); Hc = sum(sizes[g] / N * H(groups[g]) for g in groups.index)
fig, ax = plt.subplots(figsize=(2.9, 1.9))
labs = ["all calls", "nonexistent", "failure", "success"]
vals = [y.mean() * 100, groups["nonexistent"] * 100, groups["failure"] * 100, groups["success"] * 100]
ns = [N, sizes["nonexistent"], sizes["failure"], sizes["success"]]
ax.bar(range(4), vals, color=[NO, YES, YES, YES], width=.62, zorder=2)
for i, (v, n) in enumerate(zip(vals, ns)):
    ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7)
    ax.text(i, -9, f"{n:,}", ha="center", fontsize=6.3, color=MUTED)
ax.axvline(.5, color=LINE, lw=1)
ax.set_xticks(range(4), labs, fontsize=6.8); ax.tick_params(axis="x", length=0)
ax.set_ylim(-14, 80); ax.set_yticks([0, 25, 50, 75]); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_ylabel("yes-rate (%)")
ax.spines["bottom"].set_visible(False)
ax.text(1.45, 76, f"uncertainty {Hy:.3f} → {Hc:.3f} bits\ngain = {Hy - Hc:.3f} bits", ha="center", fontsize=6.8, va="top")
save(fig, "f18_ig_poutcome")
print(f"IG(poutcome) = {Hy:.4f} - {Hc:.4f} = {Hy - Hc:.4f}")
