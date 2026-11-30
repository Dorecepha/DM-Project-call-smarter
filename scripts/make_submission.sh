#!/usr/bin/env sh
# Builds dist/<SUBMISSION_NAME>/{report.pdf, code/} and dist/<SUBMISSION_NAME>.zip.
# Run from anywhere: scripts/make_submission.sh
# The zip holds only what the brief asks for: the report, the program (jar, sources, build
# files), the raw CSV, train.arff + test.arff, and the three model files. Scratch output in
# data/processed (e.g. m1_check/) and output/ (CSV results) is left out on purpose.
set -eu

# TODO(Tin): real IDs and names, e.g. ITCSIU24086_ITxxxxxxx_ITyyyyyyy_Tin_Nhi_Nhu.
# Can also be set from outside: SUBMISSION_NAME=... scripts/make_submission.sh
SUBMISSION_NAME="${SUBMISSION_NAME:-ITCSIU24086_IDNHI_IDNHU_Tin_Nhi_Nhu}"
MODELS="DECISIONTREE RANDOMFOREST COSTSENSITIVE"
MAX_ZIP_MB=20

case "$SUBMISSION_NAME" in
  *IDNHI*|*IDNHU*)
    if [ "${ALLOW_PLACEHOLDER_NAME:-0}" != 1 ]; then
      echo "SUBMISSION_NAME still has placeholder IDs: $SUBMISSION_NAME" >&2
      echo "Set the real IDs at the top of this script (or ALLOW_PLACEHOLDER_NAME=1 for a test build)." >&2
      exit 1
    fi
    echo "WARNING: placeholder IDs in $SUBMISSION_NAME (test build only)" ;;
esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CODE="$ROOT/code"
REPORT="$ROOT/report"
OUT="$ROOT/dist/$SUBMISSION_NAME"

echo "== 1/5 Build jar and run tests"
(cd "$CODE" && sh ./mvnw -q package)

echo "== 2/5 Generate train/test ARFF"
(cd "$CODE" && java -jar target/bankmining.jar preprocess \
    --input data/raw/bank-additional-full.csv --out data/processed)

echo "== 3/5 Train the model files ($MODELS)"
MODEL_DIR="$ROOT/dist/models"
rm -rf "$MODEL_DIR"
for m in $MODELS; do
  (cd "$CODE" && java -jar target/bankmining.jar train \
      --train data/processed/train.arff --model "$m" --out "$MODEL_DIR")
done

echo "== 4/5 Compile report"
if command -v latexmk >/dev/null 2>&1; then
  (cd "$REPORT" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
elif [ -f "$REPORT/main.pdf" ]; then
  echo "latexmk not found - using existing report/main.pdf (make sure it is up to date)"
else
  echo "latexmk not found and report/main.pdf missing - install a TeX distribution or" >&2
  echo "compile the report elsewhere (e.g. Overleaf) and save it as report/main.pdf" >&2
  exit 1
fi

echo "== 5/5 Assemble $OUT"
rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/code/data/raw" "$OUT/code/data/processed" "$OUT/code/output"
cp "$REPORT/main.pdf" "$OUT/report.pdf"
cp "$CODE/target/bankmining.jar" "$CODE/run.sh" "$CODE/run.bat" "$CODE/pom.xml" \
   "$CODE/mvnw" "$CODE/mvnw.cmd" "$OUT/code/"
cp -r "$CODE/.mvn" "$CODE/src" "$OUT/code/"
cp "$CODE/data/raw/bank-additional-full.csv" "$CODE/data/raw/bank-additional-names.txt" "$OUT/code/data/raw/"
cp "$CODE/data/processed/train.arff" "$CODE/data/processed/test.arff" "$OUT/code/data/processed/"
for m in $MODELS; do
  cp "$MODEL_DIR/$m" "$OUT/code/output/"
done

# The JDK's jar tool writes a standard zip, so no zip utility is needed.
(cd "$ROOT/dist" && jar --create --no-manifest --file "$SUBMISSION_NAME.zip" "$SUBMISSION_NAME")

# Checks: nothing unexpected inside, and a sensible size.
if jar --list --file "$ROOT/dist/$SUBMISSION_NAME.zip" | grep -q "m1_check"; then
  echo "ERROR: the zip contains m1_check/ scratch files" >&2
  exit 1
fi
BYTES=$(wc -c < "$ROOT/dist/$SUBMISSION_NAME.zip")
MB=$(( (BYTES + 1048575) / 1048576 ))
echo "Contents:"
(cd "$ROOT/dist" && find "$SUBMISSION_NAME" -type f ! -path "*/src/*" ! -path "*/.mvn/*" | sort | sed 's/^/  /')
echo "  + code/src/ ($(find "$OUT/code/src" -type f | wc -l | tr -d ' ') files), code/.mvn/"
if [ "$MB" -gt "$MAX_ZIP_MB" ]; then
  echo "ERROR: zip is about $MB MB (limit $MAX_ZIP_MB MB) - check what was copied" >&2
  exit 1
fi
echo "Done: $ROOT/dist/$SUBMISSION_NAME.zip (about $MB MB)"
