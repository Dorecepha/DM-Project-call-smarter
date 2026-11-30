"""Statistics on the frozen test-file predictions (improvement plan B1-B3, decision #18).

Input: eda/b3_freeze/call_list_<MODEL>.csv (rank, row, p_yes, actual_y for each of the 8,235 test
clients). Nothing is re-trained here. Run directly to (re)write the eda/m4_b*.csv tables:

    python eda/m4_stats.py

and import it from eda/03_results.ipynb for the figures.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FREEZE = HERE / 'b3_freeze'
MODELS = ['DECISIONTREE', 'RANDOMFOREST', 'COSTSENSITIVE']
RATIOS = [1, 2, 5, 10]          # missed subscriber : wasted call (#16)
SHARES = [0.10, 0.20, 0.50]     # reach at the top 10 / 20 / 50 % (business.csv)
N_BOOT, SEED = 1000, 1


def load_predictions(freeze=FREEZE):
    """DataFrame indexed by test row (1-based), one p_yes column per model, plus y (1 = yes)."""
    out = None
    for m in MODELS:
        d = pd.read_csv(freeze / f'call_list_{m}.csv').set_index('row').sort_index()
        if out is None:
            out = pd.DataFrame({'y': (d.actual_y == 'yes').astype(int)})
        out[m] = d.p_yes
    return out


# ── ROC-AUC with DeLong's variance (Sun & Xu 2014 fast algorithm) ──────────────────────────────

def _midrank(x):
    return stats.rankdata(x, method='average')


def delong(y, scores):
    """AUCs and their DeLong covariance matrix for several score vectors on the same rows."""
    y = np.asarray(y)
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(np.r_[pos[r], neg[r]]) for r in range(k)])
    auc = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return auc, s


def delong_ci(y, score, level=0.95):
    auc, s = delong(y, [score])
    se = float(np.sqrt(s[0, 0]))
    z = stats.norm.ppf(0.5 + level / 2)
    return float(auc[0]), se, float(auc[0] - z * se), float(auc[0] + z * se)


def delong_paired(y, a, b):
    """Two-sided p-value for AUC(a) = AUC(b) on the same rows."""
    auc, s = delong(y, [a, b])
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(var)
    return float(auc[0]), float(auc[1]), float(z), float(2 * stats.norm.sf(abs(z)))


# ── Reach (cumulative gain) exactly as BusinessEval computes it: tied scores share their yeses ──

def reached_curve(y, p):
    """reached[c] = expected subscribers among the first c clients called, c = 0..n."""
    order = np.lexsort((np.arange(len(p)), -p))
    ps, ys = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    sizes = np.diff(np.r_[starts, len(ps)])
    per_row = np.repeat(np.add.reduceat(ys, starts) / sizes, sizes)
    return np.r_[0.0, np.cumsum(per_row)]


def reach_at(y, p, share):
    r = reached_curve(y, p)
    n = len(p)
    return r[int(np.floor(share * n + 0.5))] / y.sum()   # Java Math.round


def at_cutoff(y, p, cut, ratio=None, strict=False):
    """Recall, precision, F1 of "yes" and (if ratio) cost per client when calling p >= cut (p > cut if strict)."""
    pred = p > cut if strict else p >= cut
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    rec = tp / (tp + fn); prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    out = dict(called=int(pred.sum()), share_called=float(pred.mean()), tp=tp, fp=fp, fn=fn,
               recall=rec, precision=prec, f1=f1)
    if ratio is not None:
        out['cost_per_client'] = (fp + ratio * fn) / len(y)
    return out


# ── B1 ─────────────────────────────────────────────────────────────────────────────────────────

def b1_intervals(pred):
    y = pred.y.to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    rows = []
    for m in MODELS:
        p = pred[m].to_numpy()
        auc, se, lo, hi = delong_ci(y, p)
        rows.append(dict(model=m, metric='roc_auc', estimate=auc, ci_low=lo, ci_high=hi, method='DeLong', se=se))
        # PR-AUC is left out: Weka's PRC area uses its own interpolation, which a quick Python
        # version does not reproduce exactly (0.42 vs Weka's 0.445 for J48), so no interval for it.
        point = {'recall_yes': at_cutoff(y, p, 0.5, strict=True)['recall'],
                 'f1_yes': at_cutoff(y, p, 0.5, strict=True)['f1']}
        point.update({f'reach_at_{int(s * 100)}': reach_at(y, p, s) for s in SHARES})
        boot = {k: [] for k in point}
        for b in idx:
            yb, pb = y[b], p[b]
            c = at_cutoff(yb, pb, 0.5, strict=True)
            boot['recall_yes'].append(c['recall']); boot['f1_yes'].append(c['f1'])
            for s in SHARES:
                boot[f'reach_at_{int(s * 100)}'].append(reach_at(yb, pb, s))
        for k, v in point.items():
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            rows.append(dict(model=m, metric=k, estimate=v, ci_low=lo, ci_high=hi,
                             method=f'bootstrap {N_BOOT}x, percentile', se=float(np.std(boot[k], ddof=1))))
    return pd.DataFrame(rows)


def b1_pairs(pred):
    y = pred.y.to_numpy()
    rows = []
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            auc_a, auc_b, z, pval = delong_paired(y, pred[a].to_numpy(), pred[b].to_numpy())
            rows.append(dict(model_a=a, model_b=b, auc_a=auc_a, auc_b=auc_b, diff=auc_a - auc_b, z=z, p_value=pval))
    return pd.DataFrame(rows)


# ── B2: the cost rule p >= 1 / (1 + ratio) (decision #18) ───────────────────────────────────────

def b2_cost_rule(pred):
    y = pred.y.to_numpy()
    rows = []
    for m in MODELS:
        p = pred[m].to_numpy()
        for r in RATIOS:
            for rule, cut, strict in [('default 0.5', 0.5, True), ('cost rule 1/(1+ratio)', 1 / (1 + r), False)]:
                rows.append(dict(model=m, ratio=r, rule=rule, cutoff=cut, **at_cutoff(y, p, cut, r, strict)))
    return pd.DataFrame(rows)


# The operating point each model would use at the assumed 5 : 1 ratio: the plain models with the
# cost rule p >= 1/6, the cost-sensitive forest at 0.5 (its training already weights a miss 5 times,
# so the 1/6 rule would count the ratio twice).
OPERATING = {'DECISIONTREE': (1 / 6, False), 'RANDOMFOREST': (1 / 6, False), 'COSTSENSITIVE': (0.5, True)}


def b2_cost_intervals(pred, ratio=5):
    """Bootstrap 95% intervals for the cost per client at each model's operating point, and paired differences."""
    y = pred.y.to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    point, boot = {}, {}
    for m, (cut, strict) in OPERATING.items():
        p = pred[m].to_numpy()
        point[m] = at_cutoff(y, p, cut, ratio, strict)['cost_per_client']
        boot[m] = np.array([at_cutoff(y[b], p[b], cut, ratio, strict)['cost_per_client'] for b in idx])
    rows = []
    for m in MODELS:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        rows.append(dict(item=m, cutoff=OPERATING[m][0], estimate=point[m], ci_low=lo, ci_high=hi))
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            d = boot[a] - boot[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(item=f'{a} - {b}', cutoff=np.nan, estimate=point[a] - point[b], ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def cost_vs_cutoff(y, p, ratio, cuts):
    return np.array([at_cutoff(y, p, c, ratio)['cost_per_client'] for c in cuts])


# ── B3: calibration ─────────────────────────────────────────────────────────────────────────────

def b3_calibration(pred, bins=10):
    y = pred.y.to_numpy()
    rows, brier = [], []
    for m in MODELS:
        p = pred[m].to_numpy()
        # deciles by rank (ties broken by row order), so every bin has ~824 clients
        order = np.lexsort((np.arange(len(p)), -p))
        dec = np.empty(len(p), dtype=int)
        dec[order] = np.arange(len(p)) * bins // len(p) + 1
        for d in range(1, bins + 1):
            sel = dec == d
            rows.append(dict(model=m, decile=d, clients=int(sel.sum()), mean_p_yes=float(p[sel].mean()),
                             yes_rate=float(y[sel].mean()), p_min=float(p[sel].min()), p_max=float(p[sel].max())))
        bs = float(np.mean((p - y) ** 2))
        brier.append(dict(model=m, brier=bs, brier_base_rate=float(np.mean((y.mean() - y) ** 2)),
                          mean_p_yes=float(p.mean()), yes_rate=float(y.mean())))
    return pd.DataFrame(rows), pd.DataFrame(brier)


def write_tables(pred=None, out_dir=HERE):
    """Computes every B1-B3 table and writes it to eda/m4_b*.csv; returns them by file name."""
    pred = load_predictions() if pred is None else pred
    tables = {'m4_b1_intervals.csv': b1_intervals(pred), 'm4_b1_delong_pairs.csv': b1_pairs(pred),
              'm4_b2_cost_rule.csv': b2_cost_rule(pred), 'm4_b2_cost_intervals.csv': b2_cost_intervals(pred)}
    cal, br = b3_calibration(pred)
    tables.update({'m4_b3_calibration.csv': cal, 'm4_b3_brier.csv': br})
    for name, t in tables.items():
        t.to_csv(out_dir / name, index=False, float_format='%.4f', lineterminator='\n')
        print('wrote', out_dir / name)
    return tables


if __name__ == '__main__':
    write_tables()
