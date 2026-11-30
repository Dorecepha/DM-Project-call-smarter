@echo off
rem Improvement plan part C, straight from the repo: no bundle to build or copy.
rem   PowerShell or cmd, from the repo folder:   scripts\run_plan_c.bat
rem   Only some steps:                           scripts\run_plan_c.bat C1 C2
rem Needs only a JDK 11+ (Maven comes via mvnw). About 1 hour on the strong PC; close other
rem programs first, because C3 and C4 measure run times.
rem
rem   C4  freeze re-run from this commit, compared with eda\b3_freeze  -> eda\m4_c4_freeze_check.txt
rem   C3  build + predict timings, 1 warm-up + 5 repeats per model      -> eda\m4_c3_timings.csv
rem   C2  label-permutation null test (ROC-AUC must be about 0.5)       -> eda\m4_c2_null_test.csv
rem   C1  who-vs-when ablation (no macro columns / no macro + month)    -> eda\m4_c1_ablation.csv
rem
rem Results go to eda\ only when a step succeeds. Logs and scratch files: dist\plan_c\ (git-ignored).
rem THREADS (default: all logical processors) and HEAP (default 12g) can be set before running,
rem in PowerShell e.g.  $env:HEAP = "8g"   or in cmd  set HEAP=8g
setlocal

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "CODE=%ROOT%\code"
set "EDA=%ROOT%\eda"
set "WORK=%ROOT%\dist\plan_c"
set "JAR=%CODE%\target\bankmining.jar"
set "RAW=%CODE%\data\raw\bank-additional-full.csv"
set "PLANC=%ROOT%\spikes\PlanC.java"
set "FROZEN_TRAIN_SHA=9d9812f2860306582ee921df57b4570babce1d097dfc6c581ae724a09322e631"
set "MODELS=DECISIONTREE RANDOMFOREST COSTSENSITIVE"
if not defined THREADS set "THREADS=%NUMBER_OF_PROCESSORS%"
if not defined HEAP set "HEAP=12g"
set "STEPS=%*"
if "%STEPS%"=="" set "STEPS=C4 C3 C2 C1"
set "FAILED="

echo == Plan C: steps %STEPS%   threads=%THREADS%  heap=%HEAP%
echo    logs: %WORK%

rem ---- Checks: a JDK (not just a JRE), because PlanC.java is run as a source file.
java -version >nul 2>&1
if errorlevel 1 (
  echo Java not found. Install a JDK 11 or newer, e.g. https://adoptium.net 1>&2
  exit /b 1
)
java --list-modules 2>nul | findstr /b /c:"jdk.compiler" >nul
if errorlevel 1 (
  echo This Java has no compiler ^(a JRE^). Install a JDK 11 or newer, e.g. https://adoptium.net 1>&2
  exit /b 1
)

if not exist "%WORK%" mkdir "%WORK%"

rem ---- 1. Build the jar (also runs the unit tests). Set SKIP_BUILD=1 to reuse an existing jar.
if "%SKIP_BUILD%"=="1" if exist "%JAR%" goto built
rem A copied folder without the sources (no mvnw.cmd) uses the jar that came with it.
if not exist "%CODE%\mvnw.cmd" if exist "%JAR%" goto built
echo == Build the jar and run the unit tests (1-2 min)
pushd "%CODE%" || exit /b 1
call "%CODE%\mvnw.cmd" -q package
if errorlevel 1 (
  popd
  echo FAILED: the build or a unit test failed - see the lines above 1>&2
  exit /b 1
)
popd
:built

rem ---- 2. The cleaned data, and the check that it is byte-identical to the frozen train.arff.
echo == Preprocess the raw CSV into %WORK%\data
if exist "%WORK%\data" rmdir /s /q "%WORK%\data"
java -Xmx%HEAP% -jar "%JAR%" preprocess --input "%RAW%" --out "%WORK%\data" > "%WORK%\preprocess.log" 2>&1
if errorlevel 1 (
  echo FAILED: preprocess - see %WORK%\preprocess.log 1>&2
  exit /b 1
)
certutil -hashfile "%WORK%\data\train.arff" SHA256 | findstr /i /c:"%FROZEN_TRAIN_SHA%" >nul
if errorlevel 1 (
  echo WARNING: train.arff is NOT byte-identical to the frozen one ^(SHA-256 %FROZEN_TRAIN_SHA%^).
  echo          The steps still run, but C4 will report it.
  set "TRAIN_SAME=0"
) else (
  echo    train.arff SHA-256 matches the freeze
  set "TRAIN_SAME=1"
)

rem ---- 3. The steps, in the order given.
for %%S in (%STEPS%) do call :step %%S

echo.
echo ================================================================
if defined FAILED (
  echo FINISHED WITH ERRORS in:%FAILED%
  echo See the .log files in %WORK%
  exit /b 1
)
echo ALL DONE. New or updated files in eda\:
for %%S in (%STEPS%) do call :result_name %%S
echo Next: commit them, or attach them in the Claude thread.
exit /b 0


rem ================================================================ subroutines
:step
if /i "%~1"=="C1" goto c1
if /i "%~1"=="C2" goto c2
if /i "%~1"=="C3" goto c3
if /i "%~1"=="C4" goto c4
echo Unknown step "%~1" - use C1, C2, C3 or C4 1>&2
set "FAILED=%FAILED% %~1"
goto :eof

:c1
echo.
echo == C1 ablation, about 15-30 min. Progress: %WORK%\m4_c1_ablation.log
call :java_csv m4_c1_ablation ablation "%WORK%\data\train.arff" "%RAW%" %THREADS%
goto :eof

:c2
echo.
echo == C2 null test, a few min. Progress: %WORK%\m4_c2_null_test.log
call :java_csv m4_c2_null_test null "%WORK%\data\train.arff" %THREADS%
goto :eof

:c3
echo.
echo == C3 timings, a few min. Progress: %WORK%\m4_c3_timings.log
call :java_csv m4_c3_timings timing "%WORK%\data\train.arff" "%WORK%\data\test.arff"
goto :eof

rem Runs PlanC with the given mode; the CSV goes to dist\plan_c\<name>.csv and, on success, to eda\.
:java_csv
set "NAME=%~1"
shift
echo Started %DATE% %TIME% > "%WORK%\%NAME%.time"
java -Xmx%HEAP% -cp "%JAR%" "%PLANC%" %1 %2 %3 %4 > "%WORK%\%NAME%.csv" 2> "%WORK%\%NAME%.log"
if errorlevel 1 (
  echo FAILED - see %WORK%\%NAME%.log
  set "FAILED=%FAILED% %NAME%"
  goto :eof
)
echo Finished %DATE% %TIME% >> "%WORK%\%NAME%.time"
copy /y "%WORK%\%NAME%.csv" "%EDA%\%NAME%.csv" >nul
echo    done: eda\%NAME%.csv
goto :eof

rem C4: the B3 freeze run again (train, evaluate, drift for every model) from the same data,
rem then a comparison with eda\b3_freeze. Every metric must be identical; only times may differ.
:c4
echo.
echo == C4 freeze check, about 20-30 min. Logs: %WORK%\freeze_c4\
set "FRZ=%WORK%\freeze_c4"
if exist "%FRZ%" rmdir /s /q "%FRZ%"
mkdir "%FRZ%"
echo Started %DATE% %TIME% > "%FRZ%\freeze.time"
for %%M in (%MODELS%) do call :c4_run train %%M --train "%WORK%\data\train.arff"
for %%M in (%MODELS%) do call :c4_run evaluate %%M --train "%WORK%\data\train.arff" --test "%WORK%\data\test.arff"
for %%M in (%MODELS%) do call :c4_run drift %%M --input "%RAW%"
echo Finished %DATE% %TIME% >> "%FRZ%\freeze.time"
set "CHECK=%WORK%\m4_c4_freeze_check.txt"
echo C4 freeze check, %DATE% %TIME% > "%CHECK%"
if "%TRAIN_SAME%"=="1" (
  echo SAME      train.arff SHA-256 %FROZEN_TRAIN_SHA%>> "%CHECK%"
) else (
  echo NOT OK: train.arff differs from the frozen one>> "%CHECK%"
)
java -cp "%JAR%" "%PLANC%" compare "%EDA%\b3_freeze" "%FRZ%" >> "%CHECK%" 2>&1
type "%CHECK%"
copy /y "%CHECK%" "%EDA%\m4_c4_freeze_check.txt" >nul
findstr /c:"NOT OK" /c:"MISSING" /c:"DIFFERENT" "%CHECK%" >nul
if not errorlevel 1 (
  echo C4: NOT identical to the freeze - send eda\m4_c4_freeze_check.txt to Claude
  set "FAILED=%FAILED% C4"
  goto :eof
)
echo    done: eda\m4_c4_freeze_check.txt
goto :eof

rem %1 command, %2 model, then the input arguments
:c4_run
echo    %1 %2
java -Xmx%HEAP% -jar "%JAR%" %1 --model %2 %3 %4 %5 %6 --out "%FRZ%" > "%FRZ%\%1_%2.log" 2>&1
if errorlevel 1 (
  echo    FAILED - see %FRZ%\%1_%2.log
  set "FAILED=%FAILED% C4-%1-%2"
)
goto :eof

:result_name
if /i "%~1"=="C1" echo    eda\m4_c1_ablation.csv
if /i "%~1"=="C2" echo    eda\m4_c2_null_test.csv
if /i "%~1"=="C3" echo    eda\m4_c3_timings.csv
if /i "%~1"=="C4" echo    eda\m4_c4_freeze_check.txt
goto :eof
