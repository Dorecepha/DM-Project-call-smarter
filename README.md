# Call Smarter

**IT160IU Data Mining — programming project, Fall 2026 · International University, VNU-HCM**
Team: Lê Thái Minh Tín (ITCSIU24086, leader) · Nhi (ITCSIU24064) · Nhu (ITCSIU24065)

> *We predict, immediately before each call, whether the client will subscribe to a term deposit*,
> so the bank can rank clients and call the most promising first.

Dataset: UCI Bank Marketing, `bank-additional-full.csv` (41,188 calls, 20 inputs, target `y`, ~11.3% "yes").
The graded program is **Java 11 + Weka 3.8.6** (ARFF input, 10-fold cross-validation, binary model files
named after the method, e.g. `DECISIONTREE`). Python is used **only** for exploration and charts in `eda/`.

## Build & run

Requirements: JDK 11 or newer on `PATH`. Maven is **not** needed — the Maven Wrapper downloads it on first use.

**Windows (cmd / PowerShell)**
```bat
cd code
mvnw.cmd -q package
run.bat preprocess --input data\raw\bank-additional-full.csv --out data\processed
run.bat train --train data\processed\train.arff --model DECISIONTREE
```

**macOS / Linux / Git Bash**
```sh
cd code
./mvnw -q package
./run.sh preprocess --input data/raw/bank-additional-full.csv --out data/processed
./run.sh train --train data/processed/train.arff --model DECISIONTREE
```

`mvnw package` compiles, runs the unit tests and produces the runnable jar `code/target/bankmining.jar`.
`run.bat` / `run.sh` just forward their arguments to `java -jar target/bankmining.jar`.

## CLI contract

```
java -jar bankmining.jar preprocess --input <raw.csv> --out <dir> [--test-ratio 0.2] [--seed 1]
java -jar bankmining.jar preprocess --input <raw.csv> --out <dir> --no-split
java -jar bankmining.jar train      --train <train.arff> --model DECISIONTREE [--out output]
java -jar bankmining.jar evaluate   --train <train.arff> --test <test.arff> --model DECISIONTREE [--out output]
java -jar bankmining.jar drift      --input <raw.csv> --model DECISIONTREE [--out output]
java -jar bankmining.jar predict    --model output/DECISIONTREE --test <file.arff> [--out output]
java -jar bankmining.jar --help
```

- All path arguments accept **absolute or relative** paths (relative to the current working directory).
- `preprocess` writes `<dir>/train.arff` and `<dir>/test.arff` (stratified, seed `Config.SEED`).
- `preprocess --no-split` applies the same cleaning rules to any raw CSV in the UCI format and writes one file,
  `<dir>/<csv name>.arff`, rows in file order, ready for `predict`. Exact duplicate rows are still removed (#6), so it
  can have fewer rows than the CSV (41,176 for the UCI file). To score your own test file:
  `preprocess --input my.csv --out data/new --no-split`, then `predict --model output/DECISIONTREE --test data/new/my.arff`.
- `--model` is one of `DECISIONTREE` (Step 2: J48 `-U -M 50`), `RANDOMFOREST` (Step 3: random forest `-M 100`) and
  `COSTSENSITIVE` (Step 3: the forest with cost-sensitive reweighting, missed subscriber : wasted call = 5 : 1). The
  choices and their evidence are in `docs/decisions.md` #13–#16.
- `train` writes the binary model file `<out>/<MODEL>`, e.g. `output/DECISIONTREE`. The file holds the trained
  classifier followed by the header of the training data (the Weka Explorer's layout, so the Explorer can load it).
- `predict` loads a saved model file (no training) and scores every row of an ARFF file. It writes
  `<out>/predictions_<MODEL>.csv` (`row,p_yes,predicted,actual_y`; `actual_y` is empty when the file has no `y`
  column) and, when `y` is present, prints accuracy, precision and recall for "yes". If the file's columns or nominal
  values come in a different order from `train.arff`, the model is wrapped in Weka's `InputMappedClassifier`, which
  matches them by name and prints the mapping. `--model` also accepts a bare name such as `DECISIONTREE`, meaning
  `output/DECISIONTREE`.
- `evaluate` runs 10-fold CV on the train file and a train → test evaluation, for the chosen model and the ZeroR
  baseline, and writes `<out>/results.csv` (one row per model and setting; re-running replaces rows). Build and
  prediction times are measured separately. It also writes the business view of the test file (decisions.md #16):
  `lift_<MODEL>.csv`, `cost_<MODEL>.csv`, `call_list_<MODEL>.csv` and one row in `business.csv`.
- `drift` cleans the raw CSV without splitting it (rows stay in date order) and scores the model four ways: the random
  80/20 split, a chronological 80/20 split, and the rolling-window test of Moro et al. (2014) with a sliding and an
  expanding training window. Writes `<out>/drift.csv`.
- Exit codes: `0` ok, `1` error, `2` bad arguments, `3` not implemented yet.

## Repository map

```
call-smarter/
├── code/                  → becomes code/ in the submission zip
│   ├── pom.xml, mvnw, mvnw.cmd, run.bat, run.sh
│   ├── data/raw/          bank-additional-full.csv + attribute documentation
│   ├── data/processed/    train.arff / test.arff (generated, git-ignored)
│   ├── output/            model files, results.csv (generated, git-ignored)
│   └── src/main/java/vn/edu/hcmiu/bankmining/
│       ├── Main.java, Config.java, util/PathUtil.java
│       ├── data/          DataLoader, Preprocessor (Step 1)
│       ├── model/         ModelName, ModelFactory (Steps 2–3), ModelIO
│       └── eval/          Evaluator (Step 4), BusinessEval, DriftExperiment
├── eda/                   Jupyter exploration + report charts (Python, not graded code)
├── docs/                  plan.md (tasks), decisions.md, data-contract.md, screening.md, meetings.md
├── spikes/                throwaway Weka API examples (not graded, not in the zip)
├── slides/                presentation decks (LaTeX Beamer)
├── report/                LaTeX report (main.tex, one chapter per owner)
└── scripts/               make_submission.sh / .bat → dist/<IDs_Names>.zip; run_plan_c.bat (plan C experiments → eda/)
```

## The leakage rule

```
Preprocessor.java (before the split)        FilteredClassifier (inside each CV fold)
fixed rules that treat each row alone       anything that LEARNS from the data
  • drop duration                             • impute with mode / mean
  • recode pdays / derive flags               • normalise / discretise
  • remove duplicates                         • attribute selection
  • merge or rename categories                • rebalancing (resampling, SMOTE)
```

Leakage test for any column: *"At the moment the bank decides whether to call (right before each call),
would it know this value?"*

## Ownership

| Area | Owner | Reviewer |
|---|---|---|
| Repo, `pom.xml`, run scripts, `Main`/CLI, `ModelIO`, submission script | Tin | Nhu |
| `eda/`, `Preprocessor`, `data-contract.md`, `decisions.md` (Step 1) | Nhi | Tin |
| `ModelFactory` with J48 (Step 2), `Evaluator` | Nhu | Nhi |
| Step 3: second classifier + cost-sensitive learning, shared cost config | Tin | Nhu |
| `BusinessEval`: lift/profit curve, call list | Nhu | Tin |
| `DriftExperiment` (stretch, after Nov 1) | Nhi | Nhu |
| Report chapters | each owner writes their step; Tin writes intro/conclusion and final edit | — |

Every `TODO` in the code carries its owner, e.g. `// TODO(Nhi): ...`. Find yours with
`git grep "TODO(Nhi)"`.

## Workflow rules

- `main` only changes through **pull requests with one approving review** (CODEOWNERS requests the reviewer).
- One branch per task (`feat/...`, `fix/...`); keep PRs small.
- Everyone commits from their **own GitHub account**.
- Only a notebook's owner edits it, and runs **Restart & Run All** before committing.
- One fixed seed: `Config.SEED`. Never hard-code another.
- Step 1 decisions are recorded in `docs/decisions.md` before they are implemented.

## Milestones

| | Date | Goal |
|---|---|---|
| **M1** | Oct 18 | Skeleton + Step 1 |
| **M2** | Oct 25 | Code feature-complete |
| — | Oct 26 – Nov 1 | Midterm week, no project work |
| **M3** | Nov 8 | Report draft |
| **M4** | Nov 15 | Done (submission zip on Blackboard) |

**Who does what, task by task (M2–M4): [`docs/plan.md`](docs/plan.md).** Step 1 decisions: `docs/decisions.md` ·
classifier screening: `docs/screening.md` · meeting log: `docs/meetings.md`.

## Submission

```sh
scripts/make_submission.sh      # or scripts\make_submission.bat
```
Builds the jar (tests included), regenerates `train.arff`/`test.arff`, trains the three model files, compiles the report
and zips `dist/<IDs_Names>/{report.pdf, code/}`. Set the folder name (real IDs) at the top of the script; it refuses
to build while the placeholder IDs are still there.

The zip holds `report.pdf` and `code/` with the jar, `src/`, the build files (`pom.xml`, `mvnw`, `.mvn/`), `run.sh` /
`run.bat`, `data/raw/` (UCI CSV + attribute notes), `data/processed/train.arff` + `test.arff` only (no `m1_check/` or
other scratch files) and `output/DECISIONTREE`, `RANDOMFOREST`, `COSTSENSITIVE`. The script stops if the zip contains
`m1_check` or is over 20 MB (it is about 16 MB). The jar leaves out netlib's native maths libraries (about 45 MB for
7 platforms); Weka then uses its pure-Java version, and J48 and the random forest do no matrix maths anyway.

## References

- S. Moro, P. Cortez, P. Rita (2014). A data-driven approach to predict the success of bank telemarketing.
  *Decision Support Systems* 62, 22–31. doi:10.1016/j.dss.2014.03.001
- UCI Bank Marketing dataset: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Weka in your Java code: https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/
