# Data contract

Owner: Nhi (Peer A) · Reviewer: Tin

Source: UCI Bank Marketing, `code/data/raw/bank-additional-full.csv` — 41,188 rows, 20 inputs + target `y`,
semicolon-separated, header row, rows **in date order** (May 2008 – Nov 2010).
Descriptions are from `code/data/raw/bank-additional-names.txt`; ranges were measured on the full file.

## Raw schema

| # | Name | Type | Allowed values / range | Description |
|---|---|---|---|---|
| 1 | `age` | numeric | 17 – 98 | Age of the client |
| 2 | `job` | nominal | admin., blue-collar, entrepreneur, housemaid, management, retired, self-employed, services, student, technician, unemployed, unknown | Type of job |
| 3 | `marital` | nominal | divorced, married, single, unknown | Marital status ("divorced" means divorced or widowed) |
| 4 | `education` | nominal | basic.4y, basic.6y, basic.9y, high.school, illiterate, professional.course, university.degree, unknown | Education level |
| 5 | `default` | nominal | no, yes, unknown | Has credit in default? |
| 6 | `housing` | nominal | no, yes, unknown | Has a housing loan? |
| 7 | `loan` | nominal | no, yes, unknown | Has a personal loan? |
| 8 | `contact` | nominal | cellular, telephone | Contact communication type (last contact) |
| 9 | `month` | nominal | mar, apr, may, jun, jul, aug, sep, oct, nov, dec (no jan/feb in the data) | Last contact month of year |
| 10 | `day_of_week` | nominal | mon, tue, wed, thu, fri | Last contact day of the week |
| 11 | `duration` | numeric | 0 – 4918 (seconds) | Last contact duration. **Known only after the call → leakage; benchmark use only** |
| 12 | `campaign` | numeric | 1 – 56 | Number of contacts during this campaign for this client (includes the last contact) |
| 13 | `pdays` | numeric | 0 – 27, or **999** | Days since the client was last contacted in a previous campaign; 999 = "not previously contacted" (a code, not a number) |
| 14 | `previous` | numeric | 0 – 7 | Number of contacts before this campaign for this client |
| 15 | `poutcome` | nominal | failure, nonexistent, success | Outcome of the previous marketing campaign |
| 16 | `emp.var.rate` | numeric | −3.4 – 1.4 | Employment variation rate, quarterly indicator |
| 17 | `cons.price.idx` | numeric | 92.201 – 94.767 | Consumer price index, monthly indicator |
| 18 | `cons.conf.idx` | numeric | −50.8 – −26.9 | Consumer confidence index, monthly indicator |
| 19 | `euribor3m` | numeric | 0.634 – 5.045 | Euribor 3-month rate, daily indicator |
| 20 | `nr.employed` | numeric | 4963.6 – 5228.1 | Number of employees, quarterly indicator (thousands) |
| 21 | `y` | nominal (class) | no, yes | Has the client subscribed to a term deposit? (~11.3% yes) |

Missing values: none as empty cells; categorical gaps are coded as the value `unknown` (see decisions.md #2).

Nominal value order: fixed in `code/src/main/java/vn/edu/hcmiu/bankmining/data/RawSchema.java`, in the first-appearance
order of the UCI file (the order in the frozen `train.arff`), so the ARFF header does not depend on the CSV's row order.
A value outside these lists (e.g. `month = jan`) stops `preprocess` and `drift` with an error naming the column and value.

## Cleaned schema (Preprocessor output)

> **AGREED at the kick-off (2026-10-18) — frozen.** Proposed by Tin (2026-10-16). Nhu's (Peer B) evaluation code depends
> on this table: attribute names, types and the class attribute `y` must not change without a team message and a PR.
> Implemented in `Preprocessor` (N1 + N2, merged 2026-11-23); `preprocess` output matches this table. Evidence: `docs/decisions.md`, `eda/02_m1_analysis.ipynb`.

Rules, in this order (decisions.md #11): (1) remove 12 exact duplicate rows on the raw data (#6) → (2) drop `duration` (#1)
→ (3) `pdays = 999` → missing `?` (#4) → (4) stratified 80/20 split, seed `Config.SEED` (#8).
Output: `train.arff` + `test.arff`, same header, **41,176 rows in total × 20 attributes**, ≈ 11.27% `yes` in each file
(≈ 32,941 / 8,235 rows).

| # | Name | Type | Allowed values / range | Derived from / rule (decisions.md #) |
|---|---|---|---|---|
| 1 | `age` | numeric | 17 – 98 | raw, unchanged (outliers kept, #10) |
| 2 | `job` | nominal | as raw, incl. `unknown` | raw, unchanged (#2) |
| 3 | `marital` | nominal | as raw, incl. `unknown` | raw, unchanged (#2) |
| 4 | `education` | nominal | as raw, incl. `unknown` | raw, unchanged (#2) |
| 5 | `default` | nominal | no, unknown, yes | raw, unchanged (#2, #3) |
| 6 | `housing` | nominal | no, unknown, yes | raw, unchanged (#2) |
| 7 | `loan` | nominal | no, unknown, yes | raw, unchanged (#2) |
| 8 | `contact` | nominal | cellular, telephone | raw, unchanged |
| 9 | `month` | nominal | mar … dec (10 values) | raw, unchanged |
| 10 | `day_of_week` | nominal | mon … fri | raw, unchanged |
| — | ~~`duration`~~ | — | — | **removed** (#1, leakage) |
| 11 | `campaign` | numeric | 1 – 56 | raw, unchanged (no cap, #9) |
| 12 | `pdays` | numeric | 0 – 27, or **missing `?`** (39,661 rows) | raw with `999 → ?` (#4) |
| 13 | `previous` | numeric | 0 – 7 | raw, unchanged |
| 14 | `poutcome` | nominal | failure, nonexistent, success | raw, unchanged; is the "contacted before" flag (#5) |
| 15 | `emp.var.rate` | numeric | −3.4 – 1.4 | raw, unchanged (#7) |
| 16 | `cons.price.idx` | numeric | 92.201 – 94.767 | raw, unchanged (#7) |
| 17 | `cons.conf.idx` | numeric | −50.8 – −26.9 | raw, unchanged (#7) |
| 18 | `euribor3m` | numeric | 0.634 – 5.045 | raw, unchanged (#7) |
| 19 | `nr.employed` | numeric | 4963.6 – 5228.1 | raw, unchanged (#7) |
| 20 | `y` | nominal (class) | no, yes | raw, unchanged; class attribute, looked up by name |

Nominal value lists must be the **full raw lists in both files** (one shared header), even if a value such as
`default = yes` (3 rows) happens to fall only in one file.
