@echo off
rem Builds dist\<SUBMISSION_NAME>\{report.pdf, code\} and dist\<SUBMISSION_NAME>.zip.
rem Run from anywhere: scripts\make_submission.bat
rem The zip holds only what the brief asks for: the report, the program (jar, sources, build
rem files), the raw CSV, train.arff + test.arff, and the three model files. Scratch output in
rem data\processed (e.g. m1_check\) and output\ (CSV results) is left out on purpose.
setlocal

rem TODO(Tin): real IDs and names, e.g. ITCSIU24086_ITxxxxxxx_ITyyyyyyy_Tin_Nhi_Nhu.
rem Can also be set from outside: set SUBMISSION_NAME=... before running.
if not defined SUBMISSION_NAME set "SUBMISSION_NAME=ITCSIU24086_IDNHI_IDNHU_Tin_Nhi_Nhu"
set "MODELS=DECISIONTREE RANDOMFOREST COSTSENSITIVE"
set "MAX_ZIP_MB=20"

echo %SUBMISSION_NAME% | findstr /c:"IDNHI" /c:"IDNHU" >nul
if %ERRORLEVEL%==0 (
  if not "%ALLOW_PLACEHOLDER_NAME%"=="1" (
    echo SUBMISSION_NAME still has placeholder IDs: %SUBMISSION_NAME% 1>&2
    echo Set the real IDs at the top of this script ^(or set ALLOW_PLACEHOLDER_NAME=1 for a test build^). 1>&2
    exit /b 1
  )
  echo WARNING: placeholder IDs in %SUBMISSION_NAME% ^(test build only^)
)

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "CODE=%ROOT%\code"
set "REPORT=%ROOT%\report"
set "OUT=%ROOT%\dist\%SUBMISSION_NAME%"

echo == 1/5 Build jar and run tests
pushd "%CODE%" || exit /b 1
call "%CODE%\mvnw.cmd" -q package || (popd & exit /b 1)

echo == 2/5 Generate train/test ARFF
java -jar target\bankmining.jar preprocess --input data\raw\bank-additional-full.csv --out data\processed || (popd & exit /b 1)

echo == 3/5 Train the model files (%MODELS%)
set "MODEL_DIR=%ROOT%\dist\models"
if exist "%MODEL_DIR%" rmdir /s /q "%MODEL_DIR%"
for %%M in (%MODELS%) do (
  java -jar target\bankmining.jar train --train data\processed\train.arff --model %%M --out "%MODEL_DIR%" || (popd & exit /b 1)
)
popd

echo == 4/5 Compile report
where latexmk >nul 2>nul
if %ERRORLEVEL%==0 (
  pushd "%REPORT%"
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex || (popd & exit /b 1)
  popd
) else if exist "%REPORT%\main.pdf" (
  echo latexmk not found - using existing report\main.pdf ^(make sure it is up to date^)
) else (
  echo latexmk not found and report\main.pdf missing - install a TeX distribution or 1>&2
  echo compile the report elsewhere ^(e.g. Overleaf^) and save it as report\main.pdf 1>&2
  exit /b 1
)

echo == 5/5 Assemble %OUT%
if exist "%OUT%" rmdir /s /q "%OUT%"
if exist "%OUT%.zip" del /q "%OUT%.zip"
mkdir "%OUT%\code\data\raw" "%OUT%\code\data\processed" "%OUT%\code\output"
copy /y "%REPORT%\main.pdf" "%OUT%\report.pdf" >nul
for %%F in (target\bankmining.jar run.sh run.bat pom.xml mvnw mvnw.cmd) do copy /y "%CODE%\%%F" "%OUT%\code\" >nul
xcopy /e /i /q /y "%CODE%\.mvn" "%OUT%\code\.mvn" >nul
xcopy /e /i /q /y "%CODE%\src" "%OUT%\code\src" >nul
for %%F in (bank-additional-full.csv bank-additional-names.txt) do copy /y "%CODE%\data\raw\%%F" "%OUT%\code\data\raw\" >nul
for %%F in (train.arff test.arff) do copy /y "%CODE%\data\processed\%%F" "%OUT%\code\data\processed\" >nul
for %%M in (%MODELS%) do copy /y "%MODEL_DIR%\%%M" "%OUT%\code\output\" >nul

rem The JDK's jar tool writes a standard zip, so no zip utility is needed.
pushd "%ROOT%\dist"
jar --create --no-manifest --file "%SUBMISSION_NAME%.zip" "%SUBMISSION_NAME%" || (popd & exit /b 1)

rem Checks: nothing unexpected inside, and a sensible size.
jar --list --file "%SUBMISSION_NAME%.zip" | findstr /c:"m1_check" >nul
if %ERRORLEVEL%==0 (
  echo ERROR: the zip contains m1_check\ scratch files 1>&2
  popd & exit /b 1
)
for %%Z in ("%SUBMISSION_NAME%.zip") do set "BYTES=%%~zZ"
popd
set /a MB=(%BYTES% + 1048575) / 1048576
echo Contents:
dir /s /b "%OUT%" | findstr /v /c:"\src\" /c:"\.mvn\"
if %MB% GTR %MAX_ZIP_MB% (
  echo ERROR: zip is about %MB% MB ^(limit %MAX_ZIP_MB% MB^) - check what was copied 1>&2
  exit /b 1
)
echo Done: %ROOT%\dist\%SUBMISSION_NAME%.zip ^(about %MB% MB^)
