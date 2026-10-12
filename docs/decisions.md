# Step 1 decision log

Owner: Nhi (Peer A) · Reviewer: Tin. This table feeds the preprocessing chapter of the report directly.

Rules:
- A row whose **Choice** is `OPEN — team to decide` must not be implemented in `Preprocessor.java` yet.
- When you decide, fill in Options considered, Choice and Justification, and cite the evidence (numbers).
- Anything that *learns* from the data (imputation, normalisation, attribute selection, rebalancing)
  cannot be done in `Preprocessor` — it goes inside a `FilteredClassifier` (see the leakage rule in README).

| # | Decision | Options considered | Choice | Justification | Evidence (numbers) |
|---|---|---|---|---|---|
| 1 | Drop `duration` | keep / drop | **Drop**; keep only for the leakage demo | Known only after the call, so it fails the leakage test. The dataset documentation says to discard it for a realistic model. | Calls < 60 s → 0.0% yes (4,286 calls); > 16 min → 59.2% yes; median 164 s ("no") vs 449 s ("yes"). Pruned tree ROC-AUC 0.78 without vs 0.94 with `duration`. |
| 2 | Treatment of `unknown` | keep as its own category / impute (only inside a FilteredClassifier) / delete rows | OPEN — team to decide | | `default` unknown → 5.2% yes vs 12.9% known; `education` unknown → 14.5% vs 11.1%; `housing` and `loan` are unknown on exactly the same 990 rows. |
| 3 | Keep or drop `default` | keep / drop / merge values | OPEN — team to decide | | Only 3 "yes" in 41,188 rows; 8,597 unknown. |
| 4 | Recode `pdays` | leave numeric / bin into categories / flag + missing value | OPEN — team to decide | | 999 is a code: raw mean 962.5 vs mean of real values 6.0 (range 0–27). Real `pdays` → 63.8% yes vs 9.3% for 999. |
| 5 | Source of a "contacted before" flag | `previous > 0` / `pdays != 999` / `poutcome != nonexistent` | OPEN — team to decide | | Docs say 999 = not previously contacted, but 4,110 rows have `pdays = 999` with `previous > 0` and `poutcome = failure`. `previous > 0`: 5,625 rows, 26.6% yes vs 8.8%. `poutcome = nonexistent` ⇔ `previous = 0` (35,563 rows). |
| 6 | Duplicates | keep / remove before splitting | OPEN — team to decide | | 12 exact duplicate rows (e.g. rows 1265/1266). Proposed: remove before splitting. |
| 7 | Economic indicators | keep all / drop correlated ones / attribute selection in Step 3 (inside FilteredClassifier) | OPEN — team to decide | | `euribor3m`–`emp.var.rate` r = 0.97, `euribor3m`–`nr.employed` r = 0.95; same value for everyone called on a given date. Candidate for attribute selection in Step 3. |
| 8 | Train/test split | stratified random / chronological | OPEN — team to decide (skeleton default: stratified random 80/20, seed 1) | | Rows are date-ordered with strong drift (yes-rate ~2–7% in 2008 rising to ~50% in 2010), so a chronological split is used only in the drift experiment. |
| 9 | `campaign` caveat | use as-is / cap / drop / just discuss | OPEN — team to decide | | Yes-rate 13.0% (1 call) → 3.1% (> 10 calls); the value is the count at the last call and calling stops after a "yes", so part of the pattern comes from how the data was recorded. |
