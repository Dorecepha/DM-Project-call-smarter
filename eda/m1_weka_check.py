"""M1 evidence check: does each proposed Step 1 rule change what Weka learns?

Exploration only (not graded code). Writes ARFF variants of the raw data with Python, then runs
real Weka classifiers on them with 10-fold cross-validation (seed 1) through the Weka CLI inside
the project jar. The graded preprocessing is still implemented in Java (Preprocessor.java, M2).

Run from the repo root after building the jar (cd code && mvnw.cmd -q package):
    python eda/m1_weka_check.py                  # 4 variants x 4 models  -> eda/m1_weka_check.csv  (~5 min)
    python eda/m1_weka_check.py --j48-seeds      # J48 on A/C/D, seeds 1-5 -> eda/m1_j48_seeds.csv  (~4 min)
    python eda/m1_weka_check.py --infogain-only  # attribute ranking      -> eda/m1_infogain.csv
All three CSVs are read by eda/02_m1_analysis.ipynb.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "code/data/raw/bank-additional-full.csv"
JAR = ROOT / "code/target/bankmining.jar"
WORK = ROOT / "code/data/processed/m1_check"      # git-ignored (code/data/processed/)
OUT = ROOT / "eda/m1_weka_check.csv"
IG_OUT = ROOT / "eda/m1_infogain.csv"
SEEDS_OUT = ROOT / "eda/m1_j48_seeds.csv"

MODELS = {
    "ZeroR": ["weka.classifiers.rules.ZeroR"],
    "J48": ["weka.classifiers.trees.J48"],
    "NaiveBayes": ["weka.classifiers.bayes.NaiveBayes"],
    "Logistic": ["weka.classifiers.functions.Logistic"],
}


def pdays_bin(p):
    # Fixed cut points from the meaning of the column (not learned from data), so this is a
    # row-by-row rule that is allowed before the split.
    if p == 999:
        return "none"          # no day count recorded (NOT "never contacted": see decision #5)
    return "0-6" if p <= 6 else "7+"


def variants(raw):
    v0 = raw.drop(columns=["duration"])                                   # baseline: only #1
    dedup = raw.drop_duplicates().reset_index(drop=True)                  # #6 on RAW rows first
    v1 = dedup.drop(columns=["duration"])
    v2 = v1.copy()
    v2.insert(v2.columns.get_loc("pdays"), "pdays_bin", v2["pdays"].map(pdays_bin))
    v2 = v2.drop(columns=["pdays"])                                       # #4 alternative: bins
    v3 = v1.copy()
    v3["pdays"] = v3["pdays"].astype("float").where(v3["pdays"] != 999)   # #4 proposed: 999 -> ?
    return {
        "A raw (duration dropped)": v0,
        "B + duplicates removed": v1,
        "C + pdays binned": v2,
        "D + pdays 999 as missing (proposed)": v3,
    }


def write_arff(df, path, relation):
    lines = [f"@relation {relation}", ""]
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            lines.append(f"@attribute {col} numeric")
        else:
            values = sorted(df[col].dropna().unique()) if col != "y" else ["no", "yes"]
            lines.append(f"@attribute {col} {{{','.join(repr(str(v)) for v in values)}}}")
    lines += ["", "@data"]
    body = df.astype(object).where(df.notna(), "?")
    for row in body.itertuples(index=False):
        lines.append(",".join(v if v == "?" else (repr(v) if isinstance(v, str) else str(v)) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_weka(model_args, arff, seed=1):
    cmd = ["java", "-cp", str(JAR)] + model_args + ["-t", str(arff), "-x", "10", "-s", str(seed), "-o", "-v"]
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    secs = time.perf_counter() - t0
    cv = out[out.index("=== Stratified cross-validation ==="):]
    acc = float(re.search(r"Correctly Classified Instances\s+\d+\s+([\d.]+)", cv).group(1))
    # Per-class rows: TP FP Precision Recall F-Measure MCC ROC PRC Class
    yes = re.search(r"^\s*([\d.?]+)\s+([\d.?]+)\s+([\d.?]+)\s+([\d.?]+)\s+([\d.?]+)\s+([\d.?-]+)"
                    r"\s+([\d.?]+)\s+([\d.?]+)\s+yes\s*$", cv, re.M)
    num = lambda s: float("nan") if s == "?" else float(s)
    return {"accuracy_%": acc, "precision_yes": num(yes.group(3)), "recall_yes": num(yes.group(4)),
            "f1_yes": num(yes.group(5)), "roc_auc": num(yes.group(7)), "pr_auc": num(yes.group(8)),
            "wall_s_10fold": round(secs, 1)}


def info_gain(arff):
    """Weka InfoGainAttributeEval + Ranker on one ARFF (exploratory: it sees every row)."""
    cmd = ["java", "-cp", str(JAR), "weka.attributeSelection.InfoGainAttributeEval", "-i", str(arff),
           "-s", "weka.attributeSelection.Ranker -T -1.7976931348623157E308 -N -1"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    ranked = re.findall(r"^\s*([\d.]+)\s+\d+\s+(\S+)\s*$", out[out.index("Ranked attributes:"):], re.M)
    return pd.DataFrame([{"attribute": a, "info_gain": float(g)} for g, a in ranked])


def main():
    if not JAR.exists():
        raise SystemExit(f"Build the jar first: {JAR} not found (cd code && mvnw.cmd -q package)")
    WORK.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW, sep=";")
    if "--infogain-only" in sys.argv:
        write_arff(variants(raw)["D + pdays 999 as missing (proposed)"], WORK / "infogain_D.arff", "bank-D")
        ig = info_gain(WORK / "infogain_D.arff")
        ig.to_csv(IG_OUT, index=False)
        print(ig.to_string(index=False), "\nsaved", IG_OUT)
        return
    if "--j48-seeds" in sys.argv:
        # Is a J48 difference between variants bigger than the noise from how the 10 folds are drawn?
        rows = []
        for i, (name, df) in enumerate(variants(raw).items()):
            if "ABCD"[i] not in "ACD":
                continue
            arff = WORK / f"seeds_{'ABCD'[i]}.arff"
            write_arff(df, arff, f"bank-{'ABCD'[i]}")
            for seed in range(1, 6):
                r = run_weka(MODELS["J48"], arff, seed)
                print(name, seed, r["roc_auc"], r["pr_auc"])
                rows.append({"variant": name, "seed": seed, **r})
        pd.DataFrame(rows).to_csv(SEEDS_OUT, index=False)
        print("saved", SEEDS_OUT)
        return
    rows = []
    for i, (name, df) in enumerate(variants(raw).items()):
        arff = WORK / f"variant_{'ABCD'[i]}.arff"
        write_arff(df, arff, f"bank-{'ABCD'[i]}")
        for model, args in MODELS.items():
            print(f"{name:32s} {model:11s}", end=" ", flush=True)
            r = run_weka(args, arff)
            print(r)
            rows.append({"variant": name, "rows": len(df), "model": model, **r})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
