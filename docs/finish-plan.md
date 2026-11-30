# Finish plan — from M2 to submission

Written 2026-11-26 by Tin. Replaces the dates in `docs/plan.md` (that file keeps the task cards and their details).
The deadline is set by the lab instructor and is at least three weeks away. The weeks below assume a deadline around
**Dec 17**: if the real date is different, shift the weeks, not the order.

**Who does what from now on (updated 2026-11-26).** Tin does **all remaining work** — code, decisions #13–#17, report and
slides — with an AI assistant. The owner columns below that name Nhi or Nhu are kept as the original split; Tin now does
those tasks. Data-mining choices are still recorded in `docs/decisions.md` **before** they are implemented.
Two things stay with the whole team because they are graded: the **contributions table** in `conclusion.tex` must say
honestly who did what (Nhi: N1–N3; Nhu: U1–U3), and **all three** must be able to explain the whole pipeline in the Q&A
(task C7).

---

> **Progress 2026-11-26 (evening):** A1–A3, A5, A6 and A8 are done. Decisions #13–#16 are DECIDED (J48 `-U -M 50`;
> RandomForest `-M 100`; cost-sensitive reweighting at 5 : 1; no money figures, the paper's contact-budget view), and
> `DECISIONTREE`, `RANDOMFOREST` and `COSTSENSITIVE` all train and evaluate.
>
> **Progress 2026-11-27:** A7, B1 (BusinessEval) and B2 (`drift` command, incl. the paper's rolling window = E2) are
> done, with tests (22). First results on the laptop: calling the top 50% reaches ~80% of subscribers for all three
> models (paper: 79%); J48 drift: random split 0.793 → chronological 0.657 → rolling window 0.744 (paper's DT: 0.757).
> For J48 the sliding and expanding windows give identical predictions: its first split (`nr.employed`) isolates the
> recent period, so older calls never reach those leaves (the "calendar" caveat of #7). The forest runs of E2 need the
> strong PC (`dist/strong-pc/run_E2_drift.bat`). Next: B3 freeze, B4 figures, then the report.
>
> **Progress 2026-11-30:** E1–E3 are done (§5b results), B3 (freeze run on the strong PC, 2026-11-29) and B4
> (`eda/03_results.ipynb` → `report/figures/eval_*`) are done. Next: the report (B5, C1).

## 1. Where we are (2026-11-26)

| Rubric part (brief) | Points | Status |
|---|---|---|
| Step 1 — cleaning (15) + analysis (5) | 20 | **Code done** (N1–N3 merged; `preprocess` matches `data-contract.md` exactly). Chapter not written. |
| Step 2 — classifier with Weka, ARFF input | 20 | J48 + `evaluate` done (U1). **J48 options need a second look** (§2). Chapter not written. |
| Step 3 — another algorithm / improvement | 20 | Not started (screening evidence exists: `docs/screening.md`, M1 + after cleaning). |
| Step 4 — 10-fold CV, run times, remarks, report | 20 | CV + build/predict times + `results.csv` done. BusinessEval, drift, figures and chapters not done. |
| Collaboration + presentation | 20 | Kick-off slides only. Final slides, contributions table and rehearsals not done. |

Open PRs: `feat/j48-options` (U2, Nhu), `docs/screening-after` (U3, Nhu), `chore/simplify-eval` (Tin, refactor, not pushed).

---

## 2. Finding that changes Step 2 (read before the U2 PR is merged)

Tin re-ran Nhu's U2 grid and U3 screening with the Weka API (`spikes/ExperimenterCheck.java`, same folds as the
Experimenter: 10 runs × 10 folds, seeds 1–10, corrected paired t-test, base `J48 -C 0.25 -M 2`).
**Every number in Nhu's U2 row and U3 table reproduces exactly**, so her runs are correct.

The run also covered the options the U2 card listed but the GUI run skipped (`-C 0.1 / 0.5`), and the unpruned tree.
They change the conclusion (full table: `eda/m2_experimenter_check.csv`; train.arff only, test.arff untouched):

| J48 options | ROC-AUC | PR-AUC | Recall (yes) | Leaves |
|---|---|---|---|---|
| `-C 0.25 -M 2` (default) | 0.712 | 0.343 | 0.228 | 193 |
| `-C 0.25 -M 50` (U2 choice) | 0.705 | 0.345 | 0.224 | 12 |
| `-C 0.1 -M 50` | 0.705 | 0.345 | 0.225 | 9 |
| `-C 0.5 -M 25` | 0.760 v | 0.409 v | 0.256 v | 107 |
| `-C 0.5 -M 100` | 0.760 v | 0.399 v | 0.227 | 21 |
| `-U -M 50` (unpruned) | **0.793 v** | **0.433 v** | 0.248 v | 155 |
| `-U -M 100` | 0.791 v | 0.419 v | 0.229 | 54 |
| `-U -M 200` | 0.788 v | 0.410 v | 0.251 v | 26 |
| *Logistic (for comparison)* | *0.791 v* | *0.450 v* | *0.225* | — |

What it means:
- **Pruning is what hurts J48's ranking here.** With `-C 0.25` the pruned tree collapses to a few leaves, so many
  clients get the same probability of "yes" and the ranking is coarse. Less pruning (`-C 0.5`) or no pruning (`-U`)
  with large leaves (`-M` ≥ 50, which already prevents tiny overfitted leaves) ranks clients much better.
- An unpruned J48 with `-M 100`–`200` ranks **as well as Logistic** with 26–54 leaves, which is still a readable tree.
- Caveat for the report: we chose among ~20 settings using the same CV, so the best CV score is slightly optimistic.
  The test file, used once at the end, gives the honest number.

**Action (U2 follow-up, Nhu leads, team decides):** reopen decisions.md #13. Suggested options to discuss:
(a) keep `-C 0.25 -M 50` (smallest tree), (b) `-U -M 100` (Logistic-level ranking, 54 leaves),
(c) `-U -M 50` (best ROC/PR-AUC, 155 leaves). Rule from the card: best ROC-AUC, and among settings that are not
significantly different, the simpler tree. Nhu re-runs the chosen comparison in the Experimenter GUI so she can
defend it, updates row #13 (grid table incl. PR-AUC and recall, the skipped `-C` values, and the caveat above) and
`ModelFactory.decisionTree()`. Move the `test` numbers out of row #13: they belong in the evaluation chapter, not in
the evidence for a choice.

**Consequence for Step 3.** "Logistic beats J48" was the expected Step 3 story. If J48 is tuned to 0.79, Step 3 has to
improve on that in another way (§4, decision #14).

---

## 3. Decisions to make (new rows in `decisions.md`, all OPEN)

| # | Decision | Options (evidence) | Who decides | When |
|---|---|---|---|---|
| 13 | J48 options (revisit) | see §2 | Nhu + team | Sun Nov 29 |
| 14 | Step 3 second classifier | Logistic (best PR-AUC 0.450, fast) · RandomForest tuned (0.770 at defaults, slow) · NaiveBayes (best recall 0.63, double-counts the economic indicators, #7) | Tin + team | Sun Nov 29 |
| 15 | How cost-sensitive learning is done | `CostSensitiveClassifier` reweighting the training rows vs. `minimizeExpectedCost` (moves the decision threshold, keeps the ranking) | Tin + team | Sun Nov 29 |
| 16 | Cost numbers | cost of one call vs. value of one subscription → cost matrix (FN : FP ratio); cite a source or state it as an assumption | team (cost meeting) | Sun Nov 29 |
| 17 | Drift fix to try | sliding window of recent calls (the paper's rolling window, E2) / all past calls / none (just report) | Tin | after E2 runs |

One meeting on **Sun Nov 29** covers #13–#16 (≈ 1 h). Tin brings the evidence for each option; the meeting notes go in
`docs/meetings.md`.

---

## 4. Week A — Nov 27 – Dec 3: finish the models (Step 2 + Step 3)

| Task | Owner | Done when |
|---|---|---|
| A1 Review U2/U3, merge U3 (`docs/screening-after`). Ask Nhu to add one caveat: the M1 table used all rows, so compare rankings, not the third decimal (J48 0.706 → 0.712 is mostly that). | Tin | U3 merged |
| A2 Decision meeting #13–#16 (§3) | all | rows #13–#16 DECIDED, meeting logged |
| A3 U2 follow-up: final J48 options in `ModelFactory` + row #13 | Nhu (Tin reviews) | `evaluate --model DECISIONTREE` shows the chosen options |
| A4 Push and merge `chore/simplify-eval` | Tin (Nhu reviews) | merged |
| A5 Step 3 model: final `ModelName` value (e.g. `LOGISTIC`), `ModelFactory` entry. Logistic handles the missing `pdays` itself inside each fold (its own `ReplaceMissingValues`), so no `Preprocessor` change. | Tin | `train` writes `output/<NAME>`; `evaluate` writes its rows |
| A6 `CostConfig` (one place for the cost numbers) + `COSTSENSITIVE` entry wrapping the chosen base model | Tin | `evaluate --model COSTSENSITIVE` works; recall of yes rises at a known cost in precision |
| A7 `Evaluator.evaluate(...)`: move the CV + test + ZeroR sequence out of `Main`, so Step 3 and the drift experiment reuse it | Tin | `Main.evaluate` only parses, calls and prints |
| A8 Tests for each new model (small subset, as in `EvaluatorTest`) | Tin | `mvnw -q package` passes |

**In parallel (no code), Nhi:** start `report/chapters/preprocessing.tex` now. Step 1 is final, and every number is in
`decisions.md`, `data-contract.md` and the M1 figures (task N4 in `plan.md`). **Nhu:** start the Step 2 part of
`models.tex` (how J48 works, gain ratio, pruning: §2 is a good story for "why pruning hurt here").

---

## 5. Week B — Dec 4 – 10: business view, drift, final numbers

| Task | Owner | Done when |
|---|---|---|
| B1 BusinessEval: `liftCurve`, `profitCurve`, `callList` from `HoldoutResult` (trained model + `pYes`), called from `evaluate` | Tin | `output/lift_*.csv`, `profit_*.csv`, `call_list_*.csv` for every model; lift at 10% clearly > 1 |
| B2 DriftExperiment + `drift` command: random vs. chronological 80/20 split vs. the paper's rolling window (E2, §5b); the comparison answers #17 | Tin | `output/drift.csv`; expected direction: ROC-AUC drops on the chronological split, and the rolling window recovers part of it |
| B3 **Freeze results**: one clean run of `preprocess` + `evaluate` for every model; commit nothing generated, but record the command and the git commit in `evaluation.tex` | Tin | `results.csv` final; numbers no longer change |
| B4 `eda/03_results.ipynb`: metric bar chart, build/predict time chart, lift/gain curve, profit curve, drift chart → `report/figures/eval_*.pdf` | Tin | Restart & Run All clean; figures in `report/figures/` |
| B5 Report drafts | Nhi: `preprocessing.tex` complete · Nhu: `models.tex` Step 2 + `evaluation.tex` Method section · Tin: `intro.tex`, `models.tex` Step 3 | each chapter compiles in `main.tex` |

**B3 freeze run (for `evaluation.tex`).** `run_B3_freeze.bat` from the strong-PC bundle built at commit `7ff4263`
(the graded code is the same at the commit that adds `eda/b3_freeze/`: no change under `code/`, `spikes/` or
`scripts/` since). It runs `preprocess` on the raw CSV, then `train`, `evaluate` and `drift` for DECISIONTREE,
RANDOMFOREST and COSTSENSITIVE. Machine: Intel Core i9-12900K, 24 logical processors, 64 GB RAM, Oracle Java 22.0.1
(HotSpot), heap 12 GB; run 2026-11-29 19:01–19:20. SHA-256 of `train.arff` = `9d9812f2…09322e631`, the same as on
the laptop. Every metric in `results.csv`, `business.csv` and `drift.csv` is identical to the earlier laptop and E2 runs;
only the times differ. Inputs: `eda/b3_freeze/` (`machine.txt` holds the details above); figures:
`report/figures/eval_*.pdf`. **Run times in the report come from this run only.** The run used Java 22, not 11: the
C6 dry run checks that the program also runs on JDK 11.

---

## 5b. Strong-PC experiments (E1–E3) — run during Week B on the separate PC

**Easiest way:** run `scripts/make_strongpc_bundle.sh` on the laptop. It builds `dist/strong-pc/` (≈ 37 MB: the jar
with Weka inside, the cleaned data, the scripts, one `.bat` per experiment and a README). Copy that folder to the strong
PC, which only needs Java 11+, run the `.bat` files there and bring back its `results/` folder.
From PowerShell or cmd on Windows: `cmd /c scripts\make_strongpc_bundle.bat` (finds Git for Windows' `sh.exe`).
**Improvement plan part C, simplest:** in the repo on the strong PC, `git pull`, then `scripts\run_plan_c.bat`
(PowerShell or cmd). It builds the jar, runs C4, C3, C2 and C1 (≈ 1 h) and writes the results straight into `eda/`
(`m4_c1_ablation.csv`, `m4_c2_null_test.csv`, `m4_c3_timings.csv`, `m4_c4_freeze_check.txt`); logs go to `dist/plan_c/`.
`scripts\run_plan_c.bat C2` runs only C2. The bundle route below still works:
Improvement plan part C (2026-11-30): the bundle also holds `run_C1_ablation.bat`, `run_C2_null_test.bat`,
`run_C3_timings.bat`, `run_C4_freeze_check.bat` (code: `spikes/PlanC.java`; frozen results to compare with in
`reference/`) and `run_C_all.bat`, which runs all four one after another (≈ 1 h).

All three use Java 11 + Weka 3.8.6 core only, so the graded program does not change. Without the bundle, on the strong PC:
`git pull`, `cd code`, `mvnw -q package`, `run.bat preprocess --input data/raw/bank-additional-full.csv --out data/processed`,
then run each command **from the repo root**. Commit only the CSV each one writes (in `eda/`). Use the thread count of
that PC (16 below) and give Java most of its memory (`-Xmx`).

| | Experiment | Why | Command | Output | Feeds |
|---|---|---|---|---|---|
| **E1** | **Nested CV** for the tuned J48 and RandomForest: the options are re-chosen inside every outer fold (inner 10-fold CV), and scored once on the outer fold | #13 and #14 chose options among many settings on the same CV, so those scores are slightly optimistic. Nested CV gives the honest estimate and shows whether the choice is stable (same option in most folds?) | `java -Xmx12g -cp code/target/bankmining.jar spikes/NestedCv.java code/data/processed/train.arff 16 > eda/m3_nested_cv.csv` (≈ 1,300 builds, ~30–60 min) | per outer fold: chosen option, inner and outer ROC-AUC, PR-AUC, recall | report the nested ROC-AUC next to the plain CV score in `evaluation.tex`; replace the optimism caveat in #13/#14 with the measured gap |
| **E2** | **Time-ordered test as in Moro et al. (2014)**: rolling window of W = 20,000 consecutive calls, predict the next K = 10, slide, over the last L = 1,293 calls (U = 130 retrainings), for J48, RandomForest, COSTSENSITIVE and ZeroR. Plus the simple chronological 80/20 split | The random split mixes 2008 and 2010; a bank always predicts the future from the past. This is the paper's own "realistic" test (their AUC: LR 0.715, DT 0.757, SVM 0.767, NN 0.794), so it is the fairest comparison with the paper | part of task **B2**: `run.bat drift --input data/raw/bank-additional-full.csv --model <MODEL>` (graded code in `DriftExperiment`, written by Tin in Week B) | `output/drift.csv`: random 80/20 vs chronological 80/20 vs rolling window, ROC-AUC / PR-AUC / recall per model | the "Drift over time" section; decision **#17** becomes "is a sliding window of recent calls better than all past calls?" with this evidence |
| **E3** | **Neural network** (`MultilayerPerceptron`, the paper's best model type) vs the Step 3 forest, 10 × 10-fold CV, corrected t-test, base = RandomForest `-M 100` | We chose RandomForest without trying the paper's winner, because it is too slow for the laptop. A grader may ask "why not a neural network?" | `java -Xmx16g -cp code/target/bankmining.jar spikes/ExperimenterCheck.java code/data/processed/train.arff 16 nn > eda/m3_nn_check.csv` (overnight, see notes) | ROC-AUC, PR-AUC, recall per network setting vs the forest and Logistic | if a network is **significantly** better on ROC-AUC or PR-AUC, revisit #14 (a decision for Tin, recorded before any code changes); otherwise one paragraph in `models.tex`: "we tested it, it did not beat the forest, and it is N× slower" |

Notes:
- Paper differences to state in the report: their data has 150 candidate features (22 used, several not public), runs to
  2013 and used an ensemble of 7 networks; ours has the 20 public inputs and ends in Nov 2010. Compare the method and
  the direction of the results, not the third decimal.
- **Run times in the report come from one machine** (task B3, the freeze run). If the freeze runs on the strong PC,
  say which PC in `evaluation.tex`.
- Smoke tests on the laptop (2026-11-26, 4 threads) ran end to end: E1 on 1/20 of the rows in 23 s, E3 on 1/50 of
  the rows in 17 min. The network's run time grows with the number of rows, so on the full `train.arff` expect E1
  ≈ 30–60 min and **E3 ≈ 4–12 h even on 16 threads: start E3 overnight**, and start it first. The smoke-test numbers
  themselves mean nothing (a few hundred rows). Add `sample=K` as the last argument to repeat a smoke test.

### Results (strong PC, 2026-11-27; bundle from commit 2bcf174)

All three runs finished. The strong PC reproduces the laptop exactly: the J48 rows of E2 match the laptop's
`output/drift.csv`, and the RF `-M 100` and Logistic rows of E3 match `eda/m2_step3_check.csv`, so both PCs used the
same data and code. Wall-clock times from the `.time` files, **not for the report** (B3 gives the report's times):
E3 8 h 47 min, E1 5 min 34 s (it ran next to E3), E2 20 min for all three models. The bundle's E2 skipped ZeroR,
which scores ROC-AUC 0.5 by construction.

- **E1, nested CV** (`eda/m3_nested_cv.csv`): the plain CV scores are not inflated by the option search.
  J48: `-U -M 50` chosen in 10 of 10 outer folds; nested ROC-AUC / PR-AUC 0.793 / 0.430 vs plain CV 0.793 / 0.433.
  RandomForest: nested 0.800 / 0.459 vs plain 0.798 / 0.461. All gaps are ≤ 0.003, within the noise of a 10-fold mean.
  The forest's inner CV picked `-M 200` (not in the #14 grid) in 9 of 10 folds and `-M 100` in 1, by margins of only
  −0.0001 to +0.0012 ROC-AUC (the inner choice uses ROC-AUC only). Follow-up 10 × 10 CV on the laptop
  (`eda/m3_rf_m_check.csv`, `spikes/ExperimenterCheck.java ... rfm`): `-M 200` ties `-M 100` on ROC-AUC (0.799) and
  PR-AUC (0.459) but is significantly worse on recall (0.189) and F1 (0.296); `-M 400` is also significantly worse on
  PR-AUC (0.456). **Tin kept `-M 100` (2026-11-28).** → #13, #14.
- **E2, drift** (`eda/m3_drift.csv`): ROC-AUC drops on the chronological split (J48 0.793 → 0.657, RF 0.789 → 0.701,
  COSTSENSITIVE 0.793 → 0.696), and the rolling window recovers part of it (0.744 / 0.733–0.738 / 0.726–0.727), as
  expected. In the rolling test J48 is ahead of the forests by 0.006–0.018, but one set of 1,293 calls (standard
  error ≈ 0.014) cannot separate them. Sliding (last 20,000 calls) vs expanding (all past calls) differ by ≤ 0.006:
  **#17 decided by Tin, 2026-11-28: no winner, report both.** Our best realistic AUC (0.744) is below the paper's DT
  0.757 and NN 0.794 (they had 22 selected features, including some that are not public, and data up to 2013).
  Recall, precision and accuracy at the 0.5 cut-off do not carry over between periods (yes-rate 6.4% → 30.8% → 50.0%).
  → #17, the "Drift over time" section of `evaluation.tex`.
- **E3, neural network** (`eda/m3_nn_check.csv`): no MultilayerPerceptron setting beats RF `-M 100`. All 6 are
  significantly worse on ROC-AUC and PR-AUC; the best (`-H a -N 2000 -V 10 -E 20 -D`) scores 0.787 / 0.445 vs
  0.798 / 0.461. Logistic is also significantly worse (0.791 / 0.450). #14 stands. In `models.tex`: "we tested the
  paper's model type and it did not beat the forest". A speed comparison needs times from one machine and one
  session (B3); do not quote the 8 h 47 min, which covers all 8 models × 100 folds.

---

## 6. Week C — Dec 11 – 17: report, slides, submission

| Task | Owner | Done when |
|---|---|---|
| C1 `evaluation.tex` Results, Run time, Business view, Discussion (uses B3/B4; mention the ceiling of 237 contradictory patterns, #6, and the drift) | Nhu | every number traceable to `results.csv` or a figure |
| C2 `conclusion.tex` + **team contributions table** (collaboration is graded) + references | Tin | done |
| C3 Final edit: one voice, consistent numbers, figures sized to the text column, references cited | Tin | PDF reviewed by all three |
| C4 Slides `slides/final/` from the kick-off template: Step 1 (Nhi, ~4), Step 2 + 4 (Nhu, ~5), Step 3 + business + drift (Tin, ~5) | each owner | one deck, ≤ 15 min |
| C5 Submission details: real IDs/names in `make_submission.*`, `cover.tex` (names, IDs, instructor), README team line, CODEOWNERS usernames | Tin | no `TODO(Tin)` left in those files |
| C6 **Dry run on a clean machine**: unzip the submission, run with **JDK 11**, with absolute and relative paths, from a different working directory; check model files `DECISIONTREE`, Step 3 and cost-sensitive are written | Tin + Nhu | works without the repo |
| C7 Rehearsal + Q&A drill: each person explains the whole pipeline (leakage rule, why not accuracy, what a fold is, build vs. predict time, why pruning hurt J48) | all | everyone answers without notes |

**Buffer: Dec 18 → deadline.** Fixes only. Submit on Blackboard as soon as C6 passes; don't wait for the last day.

---

## 7. Risks and how we handle them

- **Deadline / scope not confirmed.** The brief's overview mentions "one clustering/classification method and one
  sequence mining method", but Steps 1–4 and the marks only cover classification. Tin asks the lab instructor this week
  to confirm the deadline and that Steps 1–4 are the full scope.
- **Report is the biggest open item** (all five chapters are still outlines). That is why Nhi and Nhu start writing in
  Week A, not after the code.
- **Run times are noisy.** The first CV fold includes JVM warm-up. In the report, compare times between models run on
  the same machine in one session, and say so.
- **Selection bias** from choosing J48 options among many settings with CV (§2): report the test-file number once, at
  the end, as the honest estimate.
- **If Week B slips**, drop in this order: the drift fix (keep the random vs. chronological comparison), the profit
  curve (keep the lift curve), the call list.
