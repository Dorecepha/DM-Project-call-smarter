#!/usr/bin/env sh
# Builds dist/<SUBMISSION_NAME>/{report.pdf, code/} and dist/<SUBMISSION_NAME>.zip.
# Run from anywhere: scripts/make_submission.sh
set -eu

# TODO(Tin): real IDs and names once known, e.g. ITCSIU24086_ITxxxxxxx_ITyyyyyyy_Tin_Nhi_Nhu
SUBMISSION_NAME="ITCSIU24086_IDNHI_IDNHU_Tin_Nhi_Nhu"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CODE="$ROOT/code"
REPORT="$ROOT/report"
OUT="$ROOT/dist/$SUBMISSION_NAME"

echo "== 1/4 Build jar and run tests"
(cd "$CODE" && ./mvnw -q package)

echo "== 2/4 Generate train/test ARFF"
(cd "$CODE" && java -jar target/bankmining.jar preprocess \
    --input data/raw/bank-additional-full.csv --out data/processed)

echo "== 3/4 Compile report"
if command -v latexmk >/dev/null 2>&1; then
  (cd "$REPORT" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
elif [ -f "$REPORT/main.pdf" ]; then
  echo "latexmk not found - using existing report/main.pdf (make sure it is up to date)"
else
  echo "latexmk not found and report/main.pdf missing - install a TeX distribution or" >&2
  echo "compile the report elsewhere (e.g. Overleaf) and save it as report/main.pdf" >&2
  exit 1
fi

echo "== 4/4 Assemble $OUT"
rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/code/data"
cp "$REPORT/main.pdf" "$OUT/report.pdf"
cp "$CODE/target/bankmining.jar" "$CODE/run.sh" "$CODE/run.bat" "$CODE/pom.xml" \
   "$CODE/mvnw" "$CODE/mvnw.cmd" "$OUT/code/"
cp -r "$CODE/.mvn" "$CODE/src" "$OUT/code/"
cp -r "$CODE/data/raw" "$CODE/data/processed" "$OUT/code/data/"

# The JDK's jar tool writes a standard zip, so no zip utility is needed.
(cd "$ROOT/dist" && jar --create --no-manifest --file "$SUBMISSION_NAME.zip" "$SUBMISSION_NAME")
echo "Done: $ROOT/dist/$SUBMISSION_NAME.zip"
