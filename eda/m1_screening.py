"""M1 classifier screening with the Weka Experimenter engine (Tin, reassigned from Nhu at the kick-off).

Exploration only (not graded code). Same setup as the Weka Experimenter GUI:
  - data: raw UCI rows with `duration` removed (variant A of m1_weka_check.py), i.e. BEFORE Step 1 cleaning
  - 10 runs x 10-fold stratified cross-validation (run r uses seed r), Weka default options
  - IR statistics for the class value `yes` (ClassifierSplitEvaluator -C 2)
  - significance: corrected paired t-test (Nadeau & Bengio), two-tailed, alpha 0.05, baseline J48 -
    the same test as weka.experiment.PairedCorrectedTTester, computed here from the per-fold results.

Run from the repo root after building the jar (cd code && mvnw.cmd -q package):
    python eda/m1_screening.py            # ~25-30 min; skips models whose result file already exists
    python eda/m1_screening.py --force    # re-run every model
    python eda/m1_screening.py --data-only  # only write the dataset (code/data/processed/m1_check/screening_A.arff)
Writes eda/m1_screening.csv (summary, read by docs/screening.md) and eda/m1_screening_folds.csv (all 600 folds).
Models run one after another (never in parallel) so the timings are not distorted.
"""
import csv
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from m1_weka_check import JAR, RAW, WORK, variants, write_arff

ROOT = JAR.parents[2]
DATA = WORK / "screening_A.arff"
OUT = ROOT / "eda/m1_screening.csv"
FOLDS_OUT = ROOT / "eda/m1_screening_folds.csv"
RUNS, FOLDS, ALPHA, BASELINE = 10, 10, 0.05, "J48"

# label -> classifier and its options (Weka defaults, written out so the table shows exactly what ran)
MODELS = {
    "ZeroR": ["weka.classifiers.rules.ZeroR"],
    "J48": ["weka.classifiers.trees.J48", "--", "-C", "0.25", "-M", "2"],
    "J48 -M 50": ["weka.classifiers.trees.J48", "--", "-C", "0.25", "-M", "50"],
    "NaiveBayes": ["weka.classifiers.bayes.NaiveBayes"],
    "Logistic": ["weka.classifiers.functions.Logistic", "--", "-R", "1.0E-8", "-M", "-1"],
    "RandomForest": ["weka.classifiers.trees.RandomForest", "--", "-P", "100", "-I", "100", "-num-slots", "1",
                     "-K", "0", "-M", "1.0", "-V", "0.001", "-S", "1"],
}

# Experimenter column -> our name. Higher is better for all of them except the times.
METRICS = {
    "Area_under_ROC": "roc_auc",
    "Area_under_PRC": "pr_auc",
    "IR_precision": "precision_yes",
    "IR_recall": "recall_yes",
    "F_measure": "f1_yes",
    "Percent_correct": "accuracy_%",
    "Elapsed_Time_training": "train_s",
    "Elapsed_Time_testing": "test_s",
}
TESTED = ["roc_auc", "pr_auc", "precision_yes", "recall_yes", "f1_yes", "accuracy_%"]


def result_file(label):
    return WORK / f"exp_{label.replace(' ', '_')}.arff"


def run_experiment(label, args):
    """One Experimenter run for one classifier: 10 x 10-fold CV, results as ARFF (one row per fold)."""
    cmd = ["java", "-cp", str(JAR), "weka.experiment.Experiment", "-r", "-L", "1", "-U", str(RUNS),
           "-T", str(DATA),
           "-D", f"weka.experiment.InstancesResultListener -O {result_file(label)}",
           "-P", "weka.experiment.CrossValidationResultProducer", "--", "-X", str(FOLDS),
           "-W", "weka.experiment.ClassifierSplitEvaluator", "--", "-C", "2", "-W"] + args
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def read_results(path):
    """Minimal ARFF reader for an Experimenter result file (numeric + quoted nominal values)."""
    names, rows, in_data = [], [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if in_data:
                rows.append(next(csv.reader([s], quotechar="'", skipinitialspace=True)))
            elif s.lower().startswith("@attribute"):
                names.append(s.split()[1])
            elif s.lower() == "@data":
                in_data = True
    df = pd.DataFrame(rows, columns=names)
    out = df[["Key_Run", "Key_Fold"]].astype(int)
    for col, name in METRICS.items():
        out[name] = pd.to_numeric(df[col].replace("?", np.nan))
    return out


def corrected_ttest(x, base):
    """Nadeau & Bengio corrected resampled t-test on matched (run, fold) pairs; returns (t, p)."""
    d = np.asarray(x) - np.asarray(base)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (np.sign(d.mean()) * np.inf, 0.0)
    t = d.mean() / np.sqrt((1 / k + 1 / (FOLDS - 1)) * var)   # test/train size ratio = 1/9 for 10-fold
    return t, 2 * stats.t.sf(abs(t), k - 1)


def main():
    if not JAR.exists():
        raise SystemExit(f"Build the jar first: {JAR} not found (cd code && mvnw.cmd -q package)")
    WORK.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        write_arff(variants(pd.read_csv(RAW, sep=";"))["A raw (duration dropped)"], DATA, "bank-raw-no-duration")
    if "--data-only" in sys.argv:   # just the dataset, e.g. to load it in the Experimenter GUI
        print("wrote", DATA)
        return

    folds = []
    for label, args in MODELS.items():
        if "--force" in sys.argv or not result_file(label).exists():
            print(f"{label:13s} running {RUNS} x {FOLDS}-fold CV ...", end=" ", flush=True)
            t0 = time.perf_counter()
            run_experiment(label, args)
            print(f"{time.perf_counter() - t0:.0f} s", flush=True)
        r = read_results(result_file(label))
        assert len(r) == RUNS * FOLDS, f"{label}: expected {RUNS * FOLDS} folds, got {len(r)}"
        folds.append(r.assign(model=label))
    folds = pd.concat(folds).sort_values(["model", "Key_Run", "Key_Fold"])
    folds.to_csv(FOLDS_OUT, index=False)

    base = folds[folds.model == BASELINE].set_index(["Key_Run", "Key_Fold"])
    summary = []
    for label in MODELS:
        m = folds[folds.model == label].set_index(["Key_Run", "Key_Fold"]).loc[base.index]
        row = {"model": label}
        for name in METRICS.values():
            row[name] = m[name].mean()
            row[name + "_sd"] = m[name].std(ddof=1)
        for name in TESTED:
            if label == BASELINE:
                row[name + "_vs_J48"] = "base"
                continue
            both = m[name].notna() & base[name].notna()
            if not both.any():
                row[name + "_vs_J48"] = "n/a"
                continue
            t, p = corrected_ttest(m[name][both], base[name][both])
            # Weka's Experimenter notation: v = significantly better, * = significantly worse
            row[name + "_vs_J48"] = ("v" if t > 0 else "*") if p < ALPHA else ""
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT, index=False, float_format="%.4f")

    show = summary[["model"] + [c for n in TESTED for c in (n, n + "_vs_J48")] + ["train_s", "test_s"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("saved", OUT, "and", FOLDS_OUT)


if __name__ == "__main__":
    main()
