#!/usr/bin/env sh
# Builds dist/strong-pc/: everything needed to run the long experiments (docs/finish-plan.md §5b)
# on another PC that only has Java 11+ installed. Copy the whole folder, run the .bat files there,
# and bring back the results/ folder. Run from anywhere: scripts/make_strongpc_bundle.sh
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CODE="$ROOT/code"
OUT="$ROOT/dist/strong-pc"

echo "== 1/3 Build jar (runs the unit tests) and the cleaned data"
(cd "$CODE" && ./mvnw -q package)
(cd "$CODE" && java -jar target/bankmining.jar preprocess \
    --input data/raw/bank-additional-full.csv --out data/processed)

echo "== 2/3 Assemble $OUT"
rm -rf "$OUT"
mkdir -p "$OUT/data" "$OUT/spikes" "$OUT/results"
cp "$CODE/target/bankmining.jar" "$OUT/"
cp "$CODE/data/processed/train.arff" "$CODE/data/processed/test.arff" "$OUT/data/"
cp "$CODE/data/raw/bank-additional-full.csv" "$OUT/data/"
cp "$ROOT/spikes/NestedCv.java" "$ROOT/spikes/ExperimenterCheck.java" "$OUT/spikes/"

# One .bat per experiment. THREADS and HEAP can be overridden before running, e.g.
#   set THREADS=12 & set HEAP=24g & run_E3_neural_net.bat
write_bat() {   # $1 file, $2 title, $3 java arguments, $4 result name
  cat > "$OUT/$1" <<EOF
@echo off
rem $2
setlocal
cd /d "%~dp0"
if not defined THREADS set THREADS=%NUMBER_OF_PROCESSORS%
if not defined HEAP set HEAP=12g
if not exist results mkdir results
java -version >nul 2>&1 || (echo Java 11 or newer is required: https://adoptium.net & exit /b 1)
echo Running: $2   threads=%THREADS%  heap=%HEAP%
echo Progress is written to results\\$4.log
echo Started %DATE% %TIME% > results\\$4.time
java -Xmx%HEAP% -cp bankmining.jar $3 > results\\$4.csv 2> results\\$4.log
if errorlevel 1 (echo FAILED - see results\\$4.log & exit /b 1)
echo Finished %DATE% %TIME% >> results\\$4.time
echo Done: results\\$4.csv
EOF
}
write_bat run_0_smoke_test.bat "Smoke test, about 1 min: checks that Java and the scripts work on this PC" \
  "spikes\\NestedCv.java data\\train.arff %THREADS% sample=20" smoke_nested_cv
write_bat run_E1_nested_cv.bat "E1 nested cross-validation, about 30-60 min" \
  "spikes\\NestedCv.java data\\train.arff %THREADS%" m3_nested_cv
write_bat run_E3_neural_net.bat "E3 neural network vs random forest, 10x10-fold CV: several hours, run overnight" \
  "spikes\\ExperimenterCheck.java data\\train.arff %THREADS% nn" m3_nn_check

cat > "$OUT/run_E2_drift.bat" <<'BATEOF'
@echo off
rem E2 drift over time (random vs chronological split vs the paper's rolling window), all three models
setlocal
cd /d "%~dp0"
if not exist results mkdir results
java -version >nul 2>&1 || (echo Java 11 or newer is required: https://adoptium.net & exit /b 1)
if not defined HEAP set HEAP=12g
echo Started %DATE% %TIME% > results\m3_drift.time
for %%M in (DECISIONTREE RANDOMFOREST COSTSENSITIVE) do (
  echo Running drift for %%M ... see results\m3_drift_%%M.log
  java -Xmx%HEAP% -jar bankmining.jar drift --input data\bank-additional-full.csv --model %%M --out results > results\m3_drift_%%M.log 2>&1
  if errorlevel 1 (echo FAILED - see results\m3_drift_%%M.log & exit /b 1)
)
echo Finished %DATE% %TIME% >> results\m3_drift.time
echo Done: results\drift.csv
BATEOF

SHA="$(sha256sum "$OUT/data/train.arff" | cut -d' ' -f1)"
COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
if [ -n "$(git -C "$ROOT" status --porcelain)" ]; then
  COMMIT="$COMMIT (with uncommitted changes: do not use this bundle for B3)"
  echo "WARNING: uncommitted changes; the B3 freeze run must come from a clean commit"
fi

# B3 freeze run (finish-plan §5): the report's final numbers and run times, all from one machine and one commit.
# Starts from the raw CSV, so it also checks that preprocess gives the same train.arff as on the laptop.
cat > "$OUT/run_B3_freeze.bat" <<'BATEOF'
@echo off
rem B3 freeze run: preprocess, then train + evaluate + drift for every model, from one commit on one PC
setlocal
cd /d "%~dp0"
java -version >nul 2>&1 || (echo Java 11 or newer is required: https://adoptium.net & exit /b 1)
if not defined HEAP set HEAP=12g
set OUT=results\freeze
if exist %OUT% (echo %OUT% already exists: rename or delete it first & exit /b 1)
mkdir %OUT%
echo Close other programs: the run times in this run go into the report.
echo bundle commit: @COMMIT@> %OUT%\machine.txt
java -version 2>> %OUT%\machine.txt
powershell -NoProfile -Command "Get-CimInstance Win32_Processor | ForEach-Object Name; 'logical processors: ' + $env:NUMBER_OF_PROCESSORS; 'RAM GB: ' + [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)" >> %OUT%\machine.txt
echo heap: %HEAP%>> %OUT%\machine.txt
echo Started %DATE% %TIME% > %OUT%\freeze.time
echo [1/4] preprocess
java -Xmx%HEAP% -jar bankmining.jar preprocess --input data\bank-additional-full.csv --out %OUT%\data > %OUT%\preprocess.log 2>&1
if errorlevel 1 (echo FAILED - see %OUT%\preprocess.log & exit /b 1)
certutil -hashfile %OUT%\data\train.arff SHA256 >> %OUT%\machine.txt
for %%M in (DECISIONTREE RANDOMFOREST COSTSENSITIVE) do (
  echo [2/4] train %%M
  java -Xmx%HEAP% -jar bankmining.jar train --train %OUT%\data\train.arff --model %%M --out %OUT% > %OUT%\train_%%M.log 2>&1
  if errorlevel 1 (echo FAILED - see %OUT%\train_%%M.log & exit /b 1)
)
for %%M in (DECISIONTREE RANDOMFOREST COSTSENSITIVE) do (
  echo [3/4] evaluate %%M
  java -Xmx%HEAP% -jar bankmining.jar evaluate --train %OUT%\data\train.arff --test %OUT%\data\test.arff --model %%M --out %OUT% > %OUT%\evaluate_%%M.log 2>&1
  if errorlevel 1 (echo FAILED - see %OUT%\evaluate_%%M.log & exit /b 1)
)
for %%M in (DECISIONTREE RANDOMFOREST COSTSENSITIVE) do (
  echo [4/4] drift %%M
  java -Xmx%HEAP% -jar bankmining.jar drift --input data\bank-additional-full.csv --model %%M --out %OUT% > %OUT%\drift_%%M.log 2>&1
  if errorlevel 1 (echo FAILED - see %OUT%\drift_%%M.log & exit /b 1)
)
echo Finished %DATE% %TIME% >> %OUT%\freeze.time
echo Done: bring back the whole %OUT% folder
BATEOF
sed -i "s|@COMMIT@|$COMMIT|" "$OUT/run_B3_freeze.bat"
cat > "$OUT/README.txt" <<EOF
Call Smarter - long experiments for the strong PC (docs/finish-plan.md, section 5b)
Built from git commit $COMMIT on $(date +%Y-%m-%d).

Needs: a JDK 11 or newer, not just a JRE: the E1/E3 scripts run .java files directly
(check: java -version, and  java --list-modules | findstr jdk.compiler  must print a line).
Nothing else; Weka is inside bankmining.jar.

Steps (Windows, double-click or run in a terminal in this folder):
  1. run_0_smoke_test.bat     ~1 min. If it ends with "Done", the PC is ready.
  2. run_E3_neural_net.bat    the long one (several hours): start it first, e.g. overnight.
  3. run_E1_nested_cv.bat     ~30-60 min. Can run after E3, or at the same time if the PC has
                              many cores (then set THREADS to half the cores for each).
  4. run_E2_drift.bat         ~30-90 min (the forests retrain 260 times each). Writes
                              results\drift.csv. Can run next to E1 or E3.
  Each run uses all cores (THREADS = number of processors) and 12 GB of memory (HEAP).
  To change: in the terminal, e.g.  set THREADS=8  and  set HEAP=24g  before running the .bat.
  If a run stops with "OutOfMemoryError", raise HEAP; if the PC becomes unusable, lower THREADS.

While it runs: results\\<name>.log shows a "done ..." line for every finished setting / fold.
When it is done: copy the whole results\\ folder back to the laptop (the .csv files go to eda\\
in the repo; the .time files tell how long each run took).

Data check: SHA-256 of data\\train.arff = $SHA
(must be the same as on the laptop, so both PCs evaluate exactly the same rows).
Do not use the E1-E3 run times in the report: report times come from the final freeze run (task B3).

B3 freeze run (only from a bundle built on the final, committed code; see the commit at the top):
  run_B3_freeze.bat           ~30-60 min. Run it ALONE, with other programs closed: its build and
                              predict times go into the report. Writes results\\freeze\\ (results.csv,
                              lift/cost/call-list CSVs, business.csv, drift.csv, the three model files,
                              machine.txt with the CPU, Java version and the train.arff SHA-256).
                              Bring back the whole results\\freeze\\ folder.
EOF

# Windows tools expect CRLF line endings in .bat and .txt files.
for f in "$OUT"/*.bat "$OUT/README.txt"; do sed -i 's/\r*$/\r/' "$f"; done

echo "== 3/3 Done: $OUT"
ls -la "$OUT"
