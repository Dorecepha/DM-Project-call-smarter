# Task plan M2–M4 — Nhi & Nhu

Written 2026-10-18 after the kick-off (`docs/meetings.md`). Owner of this file: Tin. If a date or task changes, Tin
updates this file in a PR, so it always shows the current plan.

**Where we are.** M1 is closed. Every Step 1 decision (#1–#12 in `docs/decisions.md`) is DECIDED, and the cleaned schema
in `docs/data-contract.md` is frozen. Tin did Nhu's M1 items: the classifier screening is in `docs/screening.md` and the
Java CV spike is `spikes/CvSpike.java`. From now on the job is to **turn the decisions into Java (M2)**, **write them up (M3)**
and **present them (M4)**.

> **2026-11-26: the remaining work, owners and dates are in [`finish-plan.md`](finish-plan.md).** The cards below stay
> as the detailed instructions; their dates are replaced by the finish plan.

### Status update 2026-11-23 (Tin)
- **Merged:** N1 + N2 (`Preprocessor`: dedup → drop `duration` → `pdays` 999 → `?`), N3 (Weka leakage numbers in
  decisions.md #1) and U1 (`Evaluator`, `evaluate` command). `preprocess` matches `data-contract.md` exactly:
  12 duplicates removed, 32,941 train / 8,235 test rows, 11.27% yes in each, 39,661 missing `pdays`.
- **Changed after the merge** (cleanup PR, review by Nhu):
  - `results.csv` keeps one row per (model, setting): re-running `evaluate` replaces rows instead of adding duplicates.
    Units are documented in `EvalResult` (accuracy is a percentage, the other metrics are 0–1, `NaN` = undefined).
  - `Evaluator.evaluateOnTest` now returns a `HoldoutResult`: the metrics, **the trained model** and `pYes` (probability
    of "yes" per test row). U4 should use these instead of training the model again.
  - `Config.POSITIVE_CLASS` + `DataLoader.positiveClassIndex(data)` replace the hard-coded `"yes"`.
  - `dropDuration` / `recodePdays` now throw if the column is missing, instead of silently skipping the rule.
- **Expected J48 number corrected:** default J48 with 10-fold CV on `train.arff` gives ROC-AUC **0.708**, not 0.73. On all
  41,176 cleaned rows it gives 0.731, the same as variant D in `eda/m1_weka_check.csv`, so the code is right. The gap
  is from using 80% of the rows (U1, N2 sanity check and U2 should compare against 0.708).
- **Next:** Nhu U2 (J48 options) and U3 (before/after screening; N2 is merged so it is unblocked), then U4 once
  Tin's `CostConfig` lands. Nhi N4 (preprocessing chapter). Tin Step 3.
- **Dates:** the M2–M4 dates below have passed. The final deadline is set by the lab instructor; new due dates:
  TODO(Tin) — fill in once confirmed.

---

## 0. How to use this file

### The loop for every task
1. Pull `main`, then make a branch with the name given on the task card: `git switch -c feat/...`.
2. Read the files the card points to **before** you write code. Every number you need is already in `docs/`.
3. Write the code. Keep each PR small (one card, or one part of a card).
4. Build and test with `cd code` then `mvnw.cmd -q package` on Windows, or `./mvnw -q package` in Git Bash. This also runs the unit tests.
5. Run the "Done when" command on the card and compare your output with the expected numbers.
6. Open a PR and fill in the template. Paste the command and its output under "How it was tested".
7. Tin reviews within 24 h. Answer the review questions **in your own words**: being able to explain the change is part of
   "done".

### Rules that apply to every card
- **Leakage rule.** `Preprocessor` may only apply fixed rules that look at one row at a time. Anything that *learns* from
  the data (mode or mean, normalising, choosing attributes, resampling) goes inside a `FilteredClassifier` in
  `ModelFactory`. The README has the table.
- **Never tune on the test file.** Choose options with 10-fold CV on `train.arff` only. `test.arff` is opened once, at the
  end, to report the final numbers.
- **One seed.** Use `Config.SEED`. Find attributes by name (`data.attribute("pdays")`), never by position.
- **Record decisions.** A new data-mining choice becomes a new row in `docs/decisions.md` (options, choice, why, numbers)
  *before* you implement it.
- **Stuck for more than an hour?** Post in the group chat with what you tried and the exact error. That is not failing;
  it saves the team time.
- **Using an AI assistant is fine**, but the PR is yours. If you can't explain a line, it doesn't get merged.

### Where things are
| What | Where |
|---|---|
| Step 1 decisions + evidence | `docs/decisions.md`, `eda/02_m1_analysis.ipynb`, `docs/m1-briefing.md` |
| Cleaned schema (frozen) | `docs/data-contract.md` |
| Classifier screening (M1) | `docs/screening.md`, `eda/m1_screening.csv` |
| Weka CV pattern in Java | `spikes/CvSpike.java` |
| Weka API in Java (official guide) | https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/ |
| Report chapters | `report/chapters/*.tex` (the owner is written at the top of each file) |
| Kick-off slides (style to reuse) | `slides/m1-kickoff/` |

---

## 1. Calendar and who waits for whom

| Phase | Dates | Goal | Done when |
|---|---|---|---|
| **M2** | Oct 19 – Oct 25 | Code feature-complete | `preprocess`, `train` and `evaluate` work for J48 and ZeroR; `results.csv` written |
| Midterm | Oct 26 – Nov 1 | No project work (fixes only) | — |
| **M3** | Nov 2 – Nov 8 | Report draft | Every chapter drafted; final results frozen in `output/` |
| **M4** | Nov 9 – Nov 15 | Done | Report PDF + slides; `make_submission` builds the zip |
| Buffer | Nov 16 – presentation | Q&A practice, submit | Everyone can explain the whole pipeline |

```
Nhi  N1 dedup + drop duration ──► N2 pdays + order ──► cleaned train/test.arff ──► U3 Nhu: before/after screening
                                                          │
Nhu  U1 Evaluator (works on today's ARFF, no waiting) ───┴──► U2 J48 options ──► Tin: integration run (Oct 25)
Tin  Step 3 model + CostConfig (Oct 23) ──────────────────────────────────────────► U4 Nhu: BusinessEval (M3)
```

Nhu is never blocked: `preprocess` already writes `train.arff`/`test.arff` today (raw schema, no cleaning yet), so
`Evaluator` can be built and tested on those files and simply re-run once Nhi's rules are merged. Those files still
contain `duration`, so their scores are too good. That is expected until N1 lands (see U1).

---

## 2. Nhi — Step 1 (preprocessing + data analysis), drift experiment

### N0 · Catch up on M1 · due **Sun Oct 19** · no branch
**Why:** Step 1 is worth 20 points (15 for cleaning, 5 for analysis) and it is your chapter. In the Q&A you must be able to defend every decision.
**Steps**
1. Read `docs/m1-briefing.md` (about 15 min) and the "Leakage rule" section of the README.
2. Set up Python once: `python -m venv .venv`, activate it, then `pip install -r eda/requirements.txt`.
3. Open `eda/02_m1_analysis.ipynb` and do **Restart & Run All**. Read each section next to the matching row of
   `docs/decisions.md`.
4. Answer the six questions in §6 of the briefing out loud, without looking at the answers.
5. Leave a read-through comment on the M1 PR (`feat/m1-step1-analysis`) with at least one question about something you
   couldn't explain yet.

*Optional:* `eda/01_eda.ipynb` is the guided worksheet behind the same analysis. Doing it yourself is the best way to
really own Step 1, but it is not required.
**Done when:** you can explain #1, #4, #6 and #11 to Nhu in two minutes each.

### N1 · `removeDuplicates` + `dropDuration` · due **Tue Oct 21** · branch `feat/preprocess-dedup-duration`
**Why:** decisions #6 and #1 are the first two cleaning rules. #11 fixes their order: dedup must run **before** duration
is dropped.
**Files:** `code/src/main/java/vn/edu/hcmiu/bankmining/data/Preprocessor.java` (the methods and `applyCleaningRules`), plus a
new test `code/src/test/java/vn/edu/hcmiu/bankmining/PreprocessorTest.java`.
**Weka to look up:** `Instances`, `Instance.toString()`, `Instances.deleteAttributeAt` or
`weka.filters.unsupervised.attribute.Remove`. The Javadoc of each method has hints.
**Steps**
1. `removeDuplicates`: keep the first copy of each row and print how many rows were removed.
2. `dropDuration`: remove the attribute **by name**.
3. Un-comment both calls in `applyCleaningRules`, in the order given by #11.
4. Look at how `DataLoaderTest` loads the raw CSV, then write `PreprocessorTest`:
   - after the two rules there are 41,176 rows and 20 attributes;
   - `duration` is gone;
   - the class attribute is still `y`.
5. Run `preprocess` (command below).

**Done when:** in `code/`:
```bash
run.bat preprocess --input data/raw/bank-additional-full.csv --out data/processed
```
prints 12 duplicates removed, and train ≈ 32,941 / test ≈ 8,235 rows with ≈ 11.27% yes in each. Tests pass.
**PR:** paste the console output. Explain in two sentences why dedup has to come first. The number to quote is 1,784.

### N2 · `recodePdays`, final order, tidy-up · due **Thu Oct 23** · branch `feat/preprocess-pdays`
**Why:** decision #4 (999 → missing). This is the only rule that changed a Weka score: J48 ROC-AUC goes from 0.70 to 0.73.
**Steps**
1. `recodePdays`: set every `pdays = 999` to missing (`?`) and keep the column numeric. The Javadoc explains why this is
   *marking*, not imputing.
2. Delete `treatUnknown` and `addContactedBeforeFlag`. Keep the comments in `applyCleaningRules` that cite #2, #3 and #5,
   so a reader sees those decisions were made on purpose.
3. Extend `PreprocessorTest`:
   - 39,661 missing `pdays` values;
   - no 999 left;
   - train and test have equal headers (`train.equalHeaders(test)`);
   - the header keeps the **full** nominal value lists (e.g. `default` still has `yes`; see the note under the table in
     `data-contract.md`).
4. Compare the output with `docs/data-contract.md`, attribute by attribute. If anything differs, stop and tell Tin: the
   contract is frozen.
5. **Sanity check:** open `data/processed/train.arff` in the Weka Explorer, go to Classify, choose J48 and run 10-fold CV.
   ROC-AUC for `yes` should be close to the 0.73 of variant D in `eda/m1_weka_check.csv`. It won't be identical, because
   that run used all rows and this file is 80% of them (measured after the merge: 0.708 on `train.arff`, 0.731 on all
   cleaned rows).

**Done when:** `preprocess` matches the contract (41,176 rows × 20 attributes in total) and the sanity-check number is in the PR.
**PR:** a small table of rows, attributes, % yes and missing `pdays` for train and test, plus the J48 sanity number.

### N3 · Leakage-demo number in Weka · due **Fri Oct 24** · branch `docs/leakage-demo`
**Why:** the report's strongest Step 1 argument is "with `duration` the model looks brilliant, and that is fake". Right
now that number comes from the scikit-learn feasibility run, but the graded tool is Weka.
**Steps**
1. In the Weka Explorer, click Open file, choose `code/data/raw/bank-additional-full.csv`, and tick **Invoke options
   dialog**. Set `fieldSeparator` to `;` (the file is semicolon-separated). This raw data still contains `duration`.
2. Run J48 (defaults) with 10-fold CV and seed 1 twice: once with all attributes, and once with `duration` removed in the
   Preprocess tab. Write down ROC-AUC, PR-AUC and recall of `yes` for each run.
3. Add the Weka numbers to the evidence column of row #1 in `decisions.md`. Keep the old numbers and label them
   "scikit-learn feasibility".

**Expected:** without `duration`, ROC-AUC ≈ 0.70 (the same as the M1 screening). With it, much higher; the feasibility run
gave ≈ 0.94 for a pruned tree.
**Done when:** row #1 has both Weka numbers.

### N4 · Write `preprocessing.tex` · M3, draft due **Thu Nov 6** · branch `report/preprocessing`
**Why:** this chapter *is* the Step 1 grade. A grader can only reward what is written down.
**Steps:** follow the sections already in `report/chapters/preprocessing.tex`.
1. Change the "Source material" comment at the top. The analysis lives in `eda/02_m1_analysis.ipynb`, not `01`.
2. **Raw data overview:** a schema table taken from `data-contract.md`, and the class balance (11.27% yes; ZeroR 88.73%).
3. **Exploratory analysis:** use the existing figures in `report/figures/m1_*.pdf`:
   - unknown rates
   - `pdays` history
   - age and campaign
   - information gain
   - drift over time

   Explain one finding per figure, with its numbers.
4. **Leakage:** use the N3 Weka numbers and `m1_duration_leakage.pdf`.
5. **Cleaning rules:** cover **all 12 decisions**, including the ones that change nothing. A decision *not* to change
   something, backed by evidence, is still a decision (briefing §4, last bullet). Use one table plus a short paragraph for
   each of #4, #5, #6 and #11.
6. **Training and test sets:**
   - the split method and sizes;
   - why the split is random and not chronological (#8);
   - why learned preprocessing lives in `FilteredClassifier` (the leakage rule).

**Done when:** the chapter compiles inside `report/main.tex` with `latexmk -pdf main.tex`, and every number in it can be
found in `docs/decisions.md` or a figure.

### N5 · `DriftExperiment` (stretch) · M3, due **Sat Nov 8** · branch `feat/drift`
**Why:** this is the most interesting finding in the data: the yes-rate climbs from about 2% to about 50%. It also makes
the Discussion section strong. It's a stretch goal, so skip it if N4 is late.
**Files:** `code/src/main/java/vn/edu/hcmiu/bankmining/eval/DriftExperiment.java`, and a `drift` subcommand in `Main.java`.
`Main.java` belongs to Tin, so ask Tin first; Tin reviews that part.
**Steps**
1. Run the cleaning rules on the full raw file **without** splitting it (rows stay in date order).
2. Implement `chronologicalSplit`: the first 80% of rows train, the last 20% test.
3. Use Nhu's `Evaluator` to score J48 on (a) the random split and (b) the chronological split.
4. Try **one** fix, e.g. train only on the most recent part of the training rows. Report all three results.
5. Write `output/drift.csv` and one paragraph for the "Drift over time" section of `evaluation.tex`.

**Expected:** the first 80% of rows have 6.4% yes and the last 20% have 30.8%. The scikit-learn feasibility run dropped from ROC-AUC
0.78 (random) to 0.66 (chronological) for a pruned tree; expect the same direction in Weka, not the same numbers.

### N6 · Slides: template + Step 1 · M4, due **Wed Nov 12** · branch `slides/final`
1. Start from `slides/m1-kickoff/m1_kickoff.tex` (Beamer, metropolis). Copy it to `slides/final/` as the shared
   template, with one section per step. Tin, Nhu and you each fill in your own section.
2. Write the Step 1 slides: about 4 slides. Use the five things to remember (briefing §2), the duration demo, the
   cleaning-rules table and the split. Add one drift slide if N5 is done.

### N7 · Q&A practice · buffer
Be able to explain **the whole pipeline**, not only Step 1. Tin will quiz everyone, so read Nhu's Step 2/4 sections and
Tin's Step 3 section.

---

## 3. Nhu — Step 2 (J48) + Step 4 (evaluation), business view

### U0 · Catch up on M1 · due **Sun Oct 19** · no branch
**Why:** Step 2 and Step 4 together are most of the code. The spike already shows the pattern you will need.
**Steps**
1. Read Lecture 5 (evaluation) and Lectures 6–7 (decision trees).
2. Build the jar, then run the spike from the repo root:
   ```bash
   java -cp code/target/bankmining.jar spikes/CvSpike.java code/data/raw/bank-additional-full.csv
   ```
   Check that J48 gives ROC-AUC 0.698 and ZeroR gives 88.73% accuracy. Read the comments: they explain each step of
   10-fold CV.
3. Read `docs/screening.md`: why J48 is a fair Step 2 choice and what the significance markers mean.
4. Answer these for yourself:
   - Why does ZeroR get 88.7% accuracy but 0 recall?
   - Why is precision for ZeroR "NaN"?
   - Why does each fold need a *fresh copy* of the model?

**Done when:** you can explain the confusion matrix the spike prints.

### U1 · `Evaluator` + `evaluate` command · due **Wed Oct 22** · branch `feat/evaluator`
**Why:** Step 4 requires 10-fold CV plus build time and prediction time, measured separately. Every number in the report
comes out of this class.
**Files:**
- `code/src/main/java/vn/edu/hcmiu/bankmining/eval/Evaluator.java`
- `Main.evaluate` (it has a `TODO(Nhu)`)
- a new small result class (e.g. `eval/EvalResult.java`)
- a new `EvaluatorTest`

**Weka to look up:** `Evaluation` (`crossValidateModel`, `evaluateModel`, `precision`, `recall`, `fMeasure`,
`areaUnderROC`, `areaUnderPRC`, `toMatrixString`), `AbstractClassifier.makeCopy`, `weka.classifiers.rules.ZeroR`.
**Steps**
1. Replace `Object` with a small result class that holds the fields in the table below.
2. `crossValidate`: use the hand-written fold loop from the spike, so you get build and predict time per fold. Seed
   `Config.SEED`.
3. `evaluateOnTest`: build on the whole train file (`timeBuild`), then predict the test file (`timePredict`) and evaluate it.
4. `baseline`: the same for ZeroR.
5. `writeResults`: append one row per (model, setting) to `output/results.csv`. Write the header only when the file is
   new. Use **these columns** (proposed by Tin; confirm them in your PR, because the report tables are built from them):
   `model, setting, rows, accuracy, precision_yes, recall_yes, f1_yes, roc_auc, pr_auc, build_ms, predict_ms`
   - `setting` is `cv10` or `test`.
   - For `cv10`, `build_ms` and `predict_ms` are the mean per fold.
   - For `test`, they are the time to build on the whole train file and the time to predict the whole test file.
6. `Main.evaluate`:
   - load both ARFF files;
   - stop with a clear error if `!train.equalHeaders(test)`;
   - run CV, the test evaluation and the ZeroR baseline;
   - print a short summary and write `results.csv`.
7. `EvaluatorTest`: use a **small** stratified subset so the test stays fast. For example, keep one fold out of 10 with
   `weka.filters.supervised.instance.StratifiedRemoveFolds` and seed `Config.SEED`. Check that:
   - ZeroR accuracy equals the share of "no" rows;
   - ZeroR ROC-AUC is 0.5;
   - the J48 CV result has the right row count.

**Done when:** in `code/`:
```bash
run.bat evaluate --train data/processed/train.arff --test data/processed/test.arff --model DECISIONTREE
```
writes `output/results.csv` with 4 rows (J48 and ZeroR, each × `cv10` and `test`). ZeroR shows 88.7% accuracy and
ROC-AUC 0.5.

**Watch out:** until Nhi's N1 is merged, today's `train.arff` still contains `duration`, so J48 will look far too good
(ROC-AUC around 0.9). That is the leakage of decision #1 and not a bug in your code. Mention it in the PR. After N1 and
N2 are merged, J48's CV ROC-AUC on `train.arff` is 0.708 (0.731 on all cleaned rows; see the status update at the top).
**PR:** paste `results.csv`. Say which numbers changed once you re-ran on Nhi's cleaned files.

### U2 · Choose J48's options · due **Fri Oct 24** · branch `feat/j48-options`
**Why:** default J48 grows tiny leaves (min 2 rows), overfits and finds only 25% of subscribers. The M1 screening already
included `J48 -M 50` as a preview (`docs/screening.md`). Choosing and *justifying* the options is the core of Step 2.
**Steps**
1. Open the Weka **Experimenter** GUI:
   - Dataset: `train.arff` only (never `test.arff`).
   - Runs: 10 × 10-fold CV.
   - Algorithms: J48 with `-M` ∈ {2, 5, 10, 25, 50, 100} and `-C` ∈ {0.1, 0.25, 0.5}.
   - In Advanced mode, set `classForIRStatistics` = 2 so precision and recall are for `yes` (see the "How to reproduce"
     box in `docs/screening.md`).
   - Measures: `Area_under_ROC`, `Area_under_PRC` and `IR_recall`, plus the tree size via `measureNumLeaves`.
2. Analyse with the corrected paired t-test, using the default J48 (`-C 0.25 -M 2`) as the test base. Pick the setting
   with the best ROC-AUC. If several are **not significantly different** from it, take the **simpler tree** (larger
   `-M`, fewer leaves) and say why.
3. Set the chosen options in `ModelFactory.decisionTree()` and update its Javadoc. No `FilteredClassifier` is needed
   unless you add a learned step; if you do, ask Tin first.
4. Add a **"Step 2 decisions"** section to `docs/decisions.md` (rows #13 and up) in the same format as Step 1.
   Put the grid table in it.

**Expected:** a small, real gain, not a big jump. In the M1 screening (raw data), `-M 50` moved ROC-AUC from 0.706 to
0.715 (significant) and halved the build time. Ignore the 0.78 from the scikit-learn feasibility run: Weka's J48 behaves
differently. On the cleaned `train.arff` default J48 scores 0.708 ROC-AUC (0.731 on all rows, because of `pdays`). The point of U2 is a
**justified** choice, not a record score.
**Done when:** `evaluate` shows the tuned J48, and `decisions.md` has the grid and the choice.

### U3 · Before/after screening on cleaned data · due **Sat Oct 25** (after N2 is merged) · branch `docs/screening-after`
**Why:** this shows what cleaning changed for each algorithm, which is evidence for Step 1 and for Tin's Step 3 choice.
**Steps:**
1. In the Experimenter GUI, rerun the M1 screening setup on the cleaned `train.arff`. `docs/screening.md` has a "How to
   reproduce" box.
2. Add an "After cleaning" table to `docs/screening.md`, next to the M1 table.
3. Write 3–5 sentences on what moved. Watch NaiveBayes and Logistic, because `pdays = 999` affected them most.

**Note:** the M1 table used all 41,188 rows and this run uses 80% of them, so compare *rankings and significance*, not
the third decimal.

### U4 · `BusinessEval` · M3, due **Wed Nov 5** · branch `feat/business-eval`
**Why:** this is our story: "call the most promising first". A lift table makes it concrete, e.g. "calling the top 20%
finds X% of all subscribers".
**Files:** `code/src/main/java/vn/edu/hcmiu/bankmining/eval/BusinessEval.java`, plus a call from `Main.evaluate`. The Javadoc
of each method describes its output file.
**Depends on:** Tin's `CostConfig` (one place for the cost of a call and the value of a subscription). The numbers stay
placeholders until the M3 cost meeting.
**Steps**
0. Get the trained model and its probabilities from `Evaluator.evaluateOnTest(...)`: it returns a `HoldoutResult`
   with `.model` (already trained on the whole train file) and `.pYes` (one probability of "yes" per test row, in file
   order). Don't train the model again, so the curves use the same fit as `results.csv`.
1. `liftCurve`: write `output/lift_<MODEL>.csv` for k = 5%, 10%, …, 100%, with the share of all `yes` rows found and the
   lift.
2. `profitCurve`: write `output/profit_<MODEL>.csv` and print the best k.
3. `callList`: write `output/call_list_<MODEL>.csv` with the columns rank, row, p_yes and actual y.
4. Run it for J48 and for Tin's Step 3 models.

**Done when:** the three CSVs exist for every model. A sanity check: random ordering would give lift ≈ 1 at every k, so
for J48 the lift at 10% should be clearly above 1.

### U5 · Result figures · M3, due **Thu Nov 6** · branch `report/eval-figures`
Make a new notebook `eda/03_results.ipynb` (Python for charts only). It reads `output/results.csv` and `output/lift_*.csv`
and saves to `report/figures/eval_*.pdf`:
- a metric comparison bar chart (ROC-AUC, PR-AUC and recall of `yes` per model, with ZeroR shown);
- a build and prediction time chart;
- the cumulative-gain or lift curve;
- the profit curve.

Run **Restart & Run All** before committing.

### U6 · Write the Step 2 part of `models.tex`, and `evaluation.tex` · M3, draft due **Sat Nov 8** · branch `report/models-eval`
- **`models.tex` Step 2:**
  - how J48 builds a tree (gain ratio, pruning) in about half a page;
  - the options you chose, with the U2 table;
  - program design: CLI, ARFF input, model file `DECISIONTREE`, absolute or relative paths.
- **`evaluation.tex`:** follow its sections.
  - **Method:** 10-fold CV with seed 1, the separate test set, and why accuracy alone misleads (ZeroR).
  - **Results:** tables from `results.csv`.
  - **Run time:** build and prediction times.
  - **Business view:** the U4 outputs.
  - **Discussion.** Mention the natural ceiling: 237 input patterns occur with both answers (decisions.md #6).

### U7 · Slides: Step 2 + Step 4 · M4, due **Wed Nov 12** · in Nhi's `slides/final` template
Make about 5 slides:
- how J48 works;
- the chosen options;
- 10-fold CV;
- the results table;
- the lift chart ("who to call first").

### U8 · Q&A practice · buffer
Same as N7: know the whole pipeline. Expect questions on why we don't use accuracy, what a fold is, and how build time
differs from prediction time.

---

## 4. Tin — for context (what the others wait for)

| When | Task | Who needs it |
|---|---|---|
| Oct 18 | Merge the M1 PR (decisions, contract, screening, spike, this plan) | everyone |
| Oct 23 | Step 3: the second classifier, chosen from `docs/screening.md`; `CostSensitiveClassifier`; `CostConfig` with placeholder costs; final `ModelName` values | Nhu (U4) |
| Oct 25 | Let `train`/`evaluate` also accept a raw CSV (same cleaning rules) so the program runs on the grader's own files; full integration run | everyone |
| Nov 2–8 | Cost-number meeting (record it in `decisions.md`); freeze results in `output/`; write `intro.tex` and the Step 3 part of `models.tex` | Nhu (U4–U6) |
| Nov 9–15 | `conclusion.tex` with the team contributions table; final edit of the report; slide storyline; `make_submission` dry run | everyone |
| Buffer | Quiz each member; rehearsals; submit on Blackboard | — |

Tin reviews every PR within 24 h. When Tin opens a PR, Nhu reads it through (infrastructure and Step 3, as in
the README ownership table) and leaves at least one question.

## 5. Everyone
- Log every meeting in `docs/meetings.md`: decisions plus action items with owner and due date.
- A short weekly sync each Sunday to check this plan, move dates if needed and update the file.
- Before the presentation, each person can explain every step, not only their own.
