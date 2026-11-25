# Classifier screening (M1)

Done by Tin on 2026-10-18 (reassigned from Nhu at the kick-off, see `meetings.md`). Nhu repeats it on the cleaned data in
M2 (task U3 in `docs/plan.md`) and adds an "After cleaning" table below.

**Question.** Before we write any model code: how do the usual Weka classifiers compare on this data? Is J48 a fair
Step 2 choice, and which algorithm is the strongest Step 3 candidate? The project brief allows Weka to be used "to find
the best algorithm". This is that step.

## Setup

| | |
|---|---|
| Tool | Weka 3.8.6 **Experimenter** engine (`weka.experiment.Experiment`), run by `eda/m1_screening.py` |
| Data | all 41,188 raw rows, **`duration` removed** (decision #1); no other cleaning (`pdays = 999` still a number, 12 duplicates kept) |
| Method | **10 runs × 10-fold stratified CV** (run *r* shuffles with seed *r*) → 100 scores per model |
| Classifiers | Weka defaults: ZeroR · J48 (`-C 0.25 -M 2`) · J48 `-M 50` (leaves of ≥ 50 rows) · NaiveBayes · Logistic · RandomForest (100 trees) |
| Class for precision/recall/F1/PR-AUC | `yes` (`ClassifierSplitEvaluator -C 2`) |
| Significance | corrected paired t-test (Nadeau & Bengio, as Weka's `PairedCorrectedTTester`), two-tailed, α = 0.05, **baseline J48** |
| Timings | elapsed seconds **per fold**: train = build on 37,069 rows, test = predict 4,119 rows; models run one at a time |

## Results

Mean over 100 folds (± standard deviation). **v** = significantly better than J48, **\*** = significantly worse, blank =
no significant difference. For the time columns, lower is better (they are not tested).

| Model | ROC-AUC | PR-AUC | Precision (yes) | Recall (yes) | F1 (yes) | Accuracy % | Train s | Test s |
|---|---|---|---|---|---|---|---|---|
| ZeroR | 0.500 \* | 0.113 \* | — | 0.000 \* | — | 88.73 \* | 0.003 | 0.001 |
| **J48** (baseline) | 0.706 ± 0.014 | 0.342 ± 0.020 | 0.649 | 0.245 | 0.355 | 89.99 | 1.48 | 0.002 |
| J48 `-M 50` | 0.715 ± 0.010 **v** | 0.355 ± 0.018 **v** | 0.664 | 0.241 | 0.353 | 90.07 | 0.88 | 0.002 |
| NaiveBayes | 0.775 ± 0.011 **v** | 0.406 ± 0.018 **v** | 0.383 \* | **0.539 v** | **0.448 v** | 85.02 \* | 0.05 | 0.013 |
| Logistic | **0.791 ± 0.011 v** | **0.453 ± 0.020 v** | 0.660 | 0.229 \* | 0.340 \* | 89.99 | 3.01 | 0.005 |
| RandomForest | 0.767 ± 0.012 **v** | 0.400 ± 0.023 **v** | 0.524 \* | 0.291 **v** | 0.374 **v** | 89.04 \* | **9.19** | **0.281** |

Full numbers: `eda/m1_screening.csv` (summary) and `eda/m1_screening_folds.csv` (all 600 folds).
ZeroR's precision and F1 are undefined (0/0): it never predicts `yes`.

## What it means

1. **Accuracy cannot tell the models apart.** Every real model lands between 85% and 90%, close to ZeroR's 88.7% ("always
   no"). NaiveBayes has the *lowest* accuracy and still finds the most subscribers. This is why decision #12 judges
   models by ROC-AUC, PR-AUC and the precision/recall of `yes`.
2. **J48 is a fair Step 2 model, but it is not the strongest.** It clearly beats ZeroR (0.706 vs 0.500), it is fast, and
   it is easy to explain, which suits the rubric's Step 2. All three other learners rank clients significantly better, and
   that gap is the room Step 3 has to improve on.
3. **Bigger leaves help J48 only a little.** `-M 50` is significantly better (0.706 → 0.715) and trains faster. That is
   a real gain, but a small one, so Nhu's U2 tuning should not expect a big jump. *(The scikit-learn feasibility run
   gave 0.78 for a tree with leaves ≥ 50; Weka's J48 behaves differently.)*
4. **Each Step 3 candidate is strong in a different way.**
   - **Logistic** gives the best ranking (highest ROC-AUC and PR-AUC), which is exactly what "call the most promising
     first" needs. At Weka's default 0.5 threshold it finds only 23% of subscribers, though. Cost-sensitive learning
     (Step 3) moves that threshold.
   - **NaiveBayes** finds the most subscribers at the default threshold (recall 0.54, double J48's) and is the fastest.
     Its ranking is second best. Its weakness is that it counts correlated inputs twice (the five economic indicators,
     decision #7).
   - **RandomForest** is better than J48 but below Logistic and NaiveBayes in ranking, and it is by far the slowest:
     about 6× J48's build time and about 100× its prediction time. *(The feasibility run had it best, at 0.796, using
     scikit-learn with 200 trees. Weka's default forest grows every tree down to single rows (`-M 1`), so its
     probabilities are coarse.)*

   Choosing the Step 3 model is Tin's decision (`docs/plan.md` §4). This table is the evidence for it and does not make
   the choice.
5. **The scores have a ceiling.** 237 input patterns occur with both answers (decision #6), so no model can be perfect.
   ROC-AUC values around 0.8 are typical for this dataset without `duration`.

## Caveats (say these in the report)
- **This is before cleaning.** Raw `pdays = 999` is a fake large number. Trees cope with it, but it can mislead NaiveBayes
  (one normal curve over 0–27 and 999) and Logistic (one slope over the same range). Decision #4 turns it into a missing
  value. The "After cleaning" table (U3) shows whether the ranking changes.
- **This screening saw all rows**, including rows that later end up in `test.arff`. That is acceptable for *choosing an
  algorithm* (exploration), but the numbers in the report come from 10-fold CV on `train.arff` and from the separate test
  file (Nhu's `Evaluator`).
- **Default options only.** A tuned model (J48 in U2, the Step 3 model) can move. Compare models at the options you
  actually ship.

## How to reproduce

**Script (exactly this table, about 30 min):**
```bash
cd code && ./mvnw -q package && cd ..
python eda/m1_screening.py
```
To get only the dataset, run `python eda/m1_screening.py --data-only`. It writes
`code/data/processed/m1_check/screening_A.arff`.

**Experimenter GUI (for U3 on the cleaned `train.arff`):**
1. Open the Weka GUI Chooser and click **Experimenter**. In Setup, click **New**, then switch to **Advanced** mode.
2. Destination: **InstancesResultListener** (an ARFF file).
3. Result generator: **CrossValidationResultProducer**, `numFolds` = 10. Click its `splitEvaluator` (a
   ClassifierSplitEvaluator) and set **`classForIRStatistics` = 2** so precision, recall and PR-AUC are for `yes`.
   The default, 1, means `no`.
4. Runs: from 1 to 10. Datasets: add `code/data/processed/train.arff`.
5. Generator properties: enable them, choose `classifier`, and add the six classifiers with the options in the Setup table above.
6. On the **Run** tab, click Start. On the **Analyse** tab, click Experiment, then choose:
   - Testing with: **Paired T-Tester (corrected)**
   - Significance 0.05
   - Test base **J48**
   - Comparison field `Area_under_ROC` (then repeat for `Area_under_PRC`, `IR_recall`, `IR_precision`, `F_measure`,
     `Percent_correct`, `Elapsed_Time_training`, `Elapsed_Time_testing`)
7. Copy the Analyse output into a new **"After cleaning"** table below and write 3–5 sentences on what changed.

## After cleaning (M2, Nhu — task U3)

Done by Nhu on 2026-11-25 using the Weka 3.8.6 Experimenter GUI (`CrossValidationResultProducer`, `ClassifierSplitEvaluator -C 2`, `PairedCorrectedTTester`, two-tailed, α = 0.05, baseline **J48**).
Evaluated on cleaned `code/data/processed/train.arff` only (**32,941 rows**, `duration` dropped, 12 exact duplicates removed, `pdays = 999` recoded to `?`; `test.arff` untouched) using **10 runs × 10-fold stratified CV** (100 folds per model, 600 results total). Mean (± standard deviation); **v** = significantly better than J48, **\*** = significantly worse, blank = no significant difference.

| Model | ROC-AUC | PR-AUC | Precision (yes) | Recall (yes) | F1 (yes) | Accuracy % | Train s | Test s |
|---|---|---|---|---|---|---|---|---|
| ZeroR | 0.500 ± 0.00 \* | 0.113 ± 0.00 \* | — | 0.00 \* | — | 88.73 \* | 0.002 | 0.001 |
| **J48** (baseline) | 0.712 ± 0.02 | 0.343 ± 0.03 | 0.64 | 0.23 | 0.334 | 89.82 | 0.62 | 0.001 |
| J48 `-M 50` | 0.705 ± 0.01 | 0.345 ± 0.02 | **0.67 v** | 0.22 | 0.335 | **89.99 v** | 0.37 | 0.001 |
| NaiveBayes | 0.775 ± 0.01 **v** | 0.384 ± 0.02 **v** | 0.33 \* | **0.63 v** | **0.429 v** | 81.13 \* | 0.02 | 0.008 |
| Logistic | **0.791 ± 0.01 v** | **0.450 ± 0.03 v** | 0.65 | 0.22 | 0.334 | 89.92 | 1.68 | 0.003 |
| RandomForest | 0.770 ± 0.01 **v** | 0.391 ± 0.02 **v** | 0.51 \* | 0.28 **v** | 0.363 **v** | 88.90 \* | **4.78** | **0.163** |

**What changed after cleaning:**
1. **The overall ranking is unchanged.** Logistic still leads clearly in ROC-AUC (**0.791**, identical to M1) and PR-AUC (**0.450** vs 0.453), followed by NaiveBayes (**0.775**) and RandomForest (**0.770**), with all three still significantly outperforming J48 on both ranking metrics. Cleaning does not change the Step 3 candidate shortlist.
2. **Default J48 gained slightly while `J48 -M 50` tied it on ranking.** Recoding `pdays = 999 → ?` nudged default J48 ROC-AUC from **0.706 → 0.712**, whereas `J48 -M 50` moved from **0.715 → 0.705** (no statistically significant difference from default J48 in ROC-AUC, PR-AUC, recall, or F1, while still significantly higher in precision `0.67` and accuracy `89.99%`, ~1.7× faster to train at `0.37 s`, and ~16× smaller in tree size — see decision #13).
3. **NaiveBayes shifted strongly toward recall at the cost of precision and accuracy.** After `pdays = 999` became missing, NaiveBayes recall (`yes`) jumped from **0.539 → 0.63** (still the highest F1 at **0.429 v**), while precision fell (**0.383 → 0.33**), PR-AUC dipped (**0.406 → 0.384**), and accuracy dropped from **85.02% → 81.13%**, even though ROC-AUC stayed identical (**0.775**).
4. **Logistic and RandomForest barely moved.** Logistic's metrics are virtually unchanged, and RandomForest remained third in ROC-AUC (**0.770**), nudged slightly ahead of NaiveBayes in PR-AUC (**0.391** vs **0.384**), and stayed by far the slowest model (`4.78 s` train, `0.163 s` test).

> **Caveat (Tin, 2026-11-26).** The M1 table used all 41,188 rows; this one uses the 32,941 rows of `train.arff`. Compare
> rankings and significance, not the third decimal: part of J48's 0.706 → 0.712 comes from the different rows, not only
> from cleaning. On all 41,176 cleaned rows, default J48 reaches 0.731 (decisions.md #4). An independent re-run of this
> table without the GUI reproduces every number (`spikes/ExperimenterCheck.java`, `eda/m2_experimenter_check.csv`).
