# M1 briefing — Step 1 (preprocessing + data analysis)

Presenter: Tin · For: the kick-off with Nhi and Nhu · Date: 2026-10-16
Everything below is a **proposal**. The team agrees, changes or rejects each row of `docs/decisions.md` at the kick-off.

Material: `eda/02_m1_analysis.ipynb` (all evidence, runs top to bottom) · `docs/decisions.md` (#1–#12) ·
`docs/data-contract.md` (proposed cleaned schema) · figures `report/figures/m1_*.pdf|png` · Weka checks `eda/m1_weka_check.py`.

---

## 1. What the project asks of Step 1

| Source | Requirement | How M1 covers it |
|---|---|---|
| Brief, Step 1 | *Identify attributes for data mining, make training and testing datasets* | Leakage audit of all 21 columns, attribute ranking, cleaned schema, split rule |
| Brief, 15 pts | *Cleaning and preparing data* | Decisions #1–#6, #9–#11 (each with options, choice, evidence) |
| Brief, 5 pts | *Data analysis should be involved* | Notebook sections 1–9: class balance, unknowns, pdays inconsistency, outliers, χ², correlation, InfoGain, drift, Weka before/after |
| Brief, Step 2 | *Input data needs to be converted to the ARFF format* | Cleaned schema → `train.arff` / `test.arff` (implemented in Java in M2) |
| Instructor | Graded program in Java + Weka; Python only for exploration | Python only produced evidence and figures; the rules are implemented in `Preprocessor.java` in M2 |

M1 = **decide with evidence**. M2 = Nhi implements the agreed rules in `Preprocessor.java`; Nhu repeats the before/after check in Java.

## 2. Five things to remember about this dataset

1. **One column is cheating.** `duration` is only known after the call (calls < 1 min: 0% yes; > 16 min: 59%). Dropped.
2. **"Accuracy" lies here.** 88.7% of answers are "no", so "always no" scores 88.7% accuracy. We use ROC-AUC, PR-AUC, recall/precision of `yes`.
3. **"unknown" means something.** Clients with unknown credit-default status subscribe at 5.2% vs 12.9%. Keep it as a value.
4. **`pdays = 999` is disguised missing data**, and the documentation is wrong about it: 4,110 "never contacted" clients were contacted.
5. **The data drifts over time.** Yes-rate goes from 2% (2008) to 51% (2010). Our random split is fair to the rubric but optimistic for the future.

## 3. Each decision in one breath (what to say)

| # | Proposal | Say this |
|---|---|---|
| 1 | Drop `duration` | "Right before a call we can't know how long it will last. Using it would be predicting the answer from the answer." |
| 2 | Keep `unknown` as a category | "Deleting would lose 26% of rows, and they're different people (7.3% vs 12.7% yes). Filling with the mode would erase the default signal." |
| 3 | Keep `default` | "Its `yes` value is useless (3 rows), but `unknown` vs `no` is a strong split. Removing the column throws that away." |
| 4 | `pdays = 999` → missing | "999 isn't a day count, it means 'not recorded'. Marking it missing is honest, and Weka's J48 does better on all 5 seeds (ROC-AUC 0.705 → 0.731). Binning didn't help." |
| 5 | No extra "contacted before" flag | "`poutcome` already is that flag: `nonexistent` matches `previous = 0` on every single row." |
| 6 | Remove the 12 exact duplicates | "A row in both train and test is a free answer. 12 rows is nothing to lose." |
| 7 | Keep all 5 economic indicators for now | "They're nearly copies of each other (r up to 0.97), but picking which to drop is learning from data → Step 3, inside the fold." |
| 8 | Stratified random 80/20, seed 1 | "A date split would give 6% yes in train and 31% in test: it would test the 2008 crisis, not our model. We report the drift separately." |
| 9 | Keep `campaign` as is | "Real values, not errors. But careful: it's counted at the *last* call, and calling stops after a yes — part of the trend is how data was recorded." |
| 10 | Keep `age` outliers | "The 'outliers' are the over-60s, who subscribe at 40%. Removing them would remove the best customers." |
| 11 | Order: dedup → drop duration → pdays → split | "If we drop `duration` first, 1,784 different calls suddenly look like duplicates and we'd delete real data." |
| 12 | No rebalancing in Preprocessor | "Rebalancing learns from data, so it belongs inside the fold; Step 3 handles imbalance with cost-sensitive learning." |

## 4. Feedback on the original plan (what changed and why)

- **Plan row #4 (recode `pdays`):** my first idea was bins (`none / 0-6 / 7+`). Weka showed no gain for any model; 999 → missing
  gave J48 a gain on every seed. Lesson: test the options, don't pick the one that sounds cleverest.
- **Plan row #5 (contacted-before flag):** right question, but the answer is "the flag already exists" (`poutcome`). No new column.
- **`Preprocessor.java` hint was wrong:** it said dedup should run *after* rules that change values. Fixed in the comments (#11).
- **The worksheet hints that `default` might be dropped** because of its 3 `yes` values. The evidence says keep it (#3).
- **The worksheet's drift chart used two y-axes** (yes-rate and euribor on one plot). Two scales on one plot can suggest a link the
  data doesn't show, so the report figure uses two stacked panels instead.
- **`eda/01_eda.ipynb` was a stub** in the repo (the worksheet was written after the scaffold). It now holds the real guided
  worksheet, unfilled, for Nhi. `02_m1_analysis.ipynb` is the worked version — decide whether Nhi does the worksheet first.
- **Cleaning will look "light" to a grader** (3 rules change data). That is a strength if we *show* the decisions not to change
  things were tested — the report chapter should present all 12 rows, not only the 3 rules.

## 5. Findings that matter for later steps

- **Step 2 (Nhu):** default J48 ranks worse than Logistic (ROC-AUC 0.73 vs 0.79) and finds only 25% of subscribers. Its leaves
  are tiny (min 2 rows); test larger `-M` values (feasibility: leaves ≥ 50 → 0.78).
- **Step 3 (Tin):** the 5 economic indicators are the top 5 by information gain *and* act as a calendar (375 distinct
  combinations). `housing`, `loan`, `day_of_week` carry < 0.001 bits. Both are attribute-selection candidates — inside the fold.
- **Step 4 / report:** 237 input patterns occur with both answers, so no model can reach 100%. Mention it as a natural ceiling.
- **Drift experiment (Nhi, stretch):** first 80% of rows 6.4% yes vs last 20% 30.8%. The setup is ready.

## 6. Likely questions

- *"Why not just drop all rows with unknown? It's cleaner."* — 26% of data, and a biased 26% (7.3% vs 12.7% yes).
- *"Isn't making 999 missing the same as imputing?"* — No. We only *mark* it as missing (a fixed rule per row). Filling it with a
  value would be imputation, and that happens inside each fold (Weka's Logistic does it itself).
- *"Why didn't the cleaning improve the scores much?"* — Because J48 already copes with most of these problems. Cleaning is about
  a correct, honest dataset first. Only `pdays` changed a score, and that's why we chose that option.
- *"Can we use the economic indicators — aren't they from the future?"* — They're national statistics for that day/month/quarter,
  so mostly known. Caveat: quarterly figures may be published late. Note it in the report as a limitation.
- *"Why 80/20 and seed 1?"* — Common default, and one fixed seed (`Config.SEED`) makes every run reproducible.

## 7. To agree at the kick-off

1. Rows #2–#12 of `decisions.md`: agree / change / reject → mark DECIDED.
2. The cleaned schema in `data-contract.md` (Nhu builds on it).
3. Whether Nhi still completes `01_eda.ipynb` herself before reading `02` (recommended for learning; the presentation Q&A
   expects everyone to explain Step 1).
4. Still open from M1 (not Step 1): Nhu's five-classifier screening in the Weka Experimenter + the Java spike.
