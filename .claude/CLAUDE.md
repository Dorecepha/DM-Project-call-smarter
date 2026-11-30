# CLAUDE.md — call-smarter

## Working with Tin / dore (read this first, every session)
Cloud sessions start without the earlier chats. This file, `docs/decisions.md`, `docs/finish-plan.md` and the
improvement plan are the source of truth; don't redo or contradict them.

- **Work autonomously.** Make reasonable choices yourself, open one PR per change, and batch every question for
  Tin into one short message. Give copy-paste commands for **PowerShell** (`$env:X = "1"`, `cmd /c x.bat`;
  `set X=1` does nothing there).
- **Heavy compute goes to the strong PC**, never the cloud or the laptop: CV of RF / COSTSENSITIVE, ablations,
  null tests, timings, freeze re-runs. Strong PC = i9-12900K, 24 threads, 64 GB, Java 22 (the B3 freeze machine).
- **Hand-over format for the strong PC: one plain, ready-to-copy folder** — not a zip, no git, no build, no
  internet there. Top level `RUN_ME.bat` (double-click, ends with `ALL DONE`), prebuilt `bankmining.jar`, the data,
  the scripts, the reference results, a short `README.txt`; results land inside the folder. Build it yourself and
  put it in `dist\<name>\` (git-ignored) on the laptop with the device file tools. Example: `dist\plan-c\`.
- **Never make Tin build something to find it.** Anything Tin should run is either committed or delivered as that
  folder. (`run_C_all.bat` existed only after a bundle build, and could not be found.)
- **Machines.** The laptop "ah" (`D:\Projects\Assignments\DM\2026\Project\call-smarter`) is NOT the strong PC.
  Remote Control on it fails to start (2026-11-30): don't depend on it. The folder link works for reading and
  writing files; git there needs delete permission (lock files).
- **Frozen results must not move.** Every change keeps `train.arff` SHA-256 `9d9812f2…` (Windows: LF header,
  CRLF data rows; `test.arff` `f5545ac9…`) and the metrics in `eda/b3_freeze/` identical. Check before a PR.
- **Windows pitfalls already hit:** Weka's CSV reader must be closed (temp-file deletes fail); `.bat` files need
  CRLF (`.gitattributes` does it); the cloud can't run `.bat`, so say so when a script is untested on Windows.
- **Status 2026-11-30:** plan A (code fixes) and B (analysis) merged (#11–#19); C (strong-PC runs) in progress
  (`scripts/run_plan_c.bat`, folder `dist\plan-c`); next D = report chapters, then slides, dry run. Deadline about
  2026-12-17. Open: Nhi's and Nhu's full names for the cover; decision #18 awaits Tin's DECIDED.

## Context
IT160IU Data Mining programming project (IU, VNU-HCM, Fall 2026, 20% of the final mark). Team: Tin (leader, ITCSIU24086),
Nhi (Peer A, ITCSIU24064), Nhu (Peer B, ITCSIU24065) — CS students, new to data science, comfortable with Java
and LaTeX. Since 2026-11-30 Tin finishes the remaining work alone with AI (the ownership table below is historical).
Dataset: UCI Bank Marketing `code/data/raw/bank-additional-full.csv` (41,188 rows, 20 inputs, target `y`, `;`-separated).
Framing: *We predict, immediately before each call, whether the client will subscribe to a term deposit*, so
the bank can rank clients and call the most promising first.

## Hard requirements (assignment + instructor)
- Graded program = **Java 11 + Weka 3.8.6**, ARFF input. Python only in `eda/` (exploration, charts).
- Step 2 = J48; Step 3 = a second classifier + cost-sensitive learning; Step 4 = **10-fold CV** plus
  model build time and prediction time, measured separately.
- Write binary model files named after the method (`output/DECISIONTREE`) — names come from `ModelName`.
- Accept separate train and test files as absolute or relative paths; never assume files sit next to the jar.
- Submission: zip of `<IDs_Names>/{report.pdf, code/}` via `scripts/make_submission.*`.

## Teaching rule (important)
The teammates are learning data mining. When asked to implement a Step 1–4 decision, **explain the reasoning
and the options first**, and **do not silently make data-mining choices that `docs/decisions.md` lists as
OPEN**. Ask, or implement only what the decision log says.

## Leakage rule
```
Preprocessor.java (before the split)        FilteredClassifier (inside each CV fold)
fixed rules that treat each row alone       anything that LEARNS from the data
  • drop duration                             • impute with mode / mean
  • recode pdays / derive flags               • normalise / discretise
  • remove duplicates                         • attribute selection
  • merge or rename categories                • rebalancing (resampling, SMOTE)
```
Test for any column: "At the moment the bank decides whether to call (right before each call), would it know this value?"

## Key data facts
- Rows are date-ordered (May 2008 – Nov 2010) with strong drift (yes-rate ~2–7% → ~50%).
- `duration` must not be a model input (known only after the call) — only for the leakage demo.
- `pdays = 999` is a code: really "no day count recorded" (4,110 rows have `previous > 0`). Decided: 999 → missing.
- `poutcome = nonexistent` ⇔ `previous = 0` on every row. Remove the 12 exact duplicates BEFORE dropping `duration`.
- Step 1 evidence + decisions (all #1–#12 DECIDED at the kick-off, 2026-10-18): `eda/02_m1_analysis.ipynb`,
  `docs/decisions.md`, `docs/m1-briefing.md`. Task plan M2–M4: `docs/plan.md`.
- `unknown` is informative (e.g. `default` unknown → 5.2% yes vs 12.9%); don't assume it is noise.
- Class imbalance ~11.3% yes: accuracy alone is misleading (ZeroR ≈ 88.7%).

## Ownership
| Area | Owner | Reviewer |
|---|---|---|
| Repo, pom, run scripts, Main/CLI, ModelIO, submission | Tin | Nhu |
| eda/, Preprocessor, data-contract.md, decisions.md (Step 1) | Nhi | Tin |
| ModelFactory J48 (Step 2), Evaluator | Nhu | Nhi |
| Step 3 second classifier + cost-sensitive, cost config | Tin | Nhu |
| BusinessEval (lift/profit, call list) | Nhu | Tin |
| DriftExperiment (stretch, after Nov 1) | Nhi | Nhu |

## Conventions
- Java 11, package `vn.edu.hcmiu.bankmining`; build with `cd code && ./mvnw -q package` (`mvnw.cmd` on Windows).
- Seed: `Config.SEED` only. Class attribute looked up by name (`Config.CLASS_ATTRIBUTE`), never "last".
- All CLI paths go through `PathUtil`; model file names from `ModelName`; ModelIO for (de)serialisation.
- TODOs carry an owner: `TODO(Tin)`, `TODO(Nhi)`, `TODO(Nhu)`.
- Work via branches + PRs with one review; don't commit generated files (`target/`, `output/`, `data/processed/`).
