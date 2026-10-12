@echo off
rem Builds dist\<SUBMISSION_NAME>\{report.pdf, code\} and dist\<SUBMISSION_NAME>.zip.
rem Run from anywhere: scripts\make_submission.bat
setlocal

rem TODO(Tin): real IDs and names once known, e.g. ITCSIU24086_ITxxxxxxx_ITyyyyyyy_Tin_Nhi_Nhu
set "SUBMISSION_NAME=ITCSIU24086_IDNHI_IDNHU_Tin_Nhi_Nhu"

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "CODE=%ROOT%\code"
set "REPORT=%ROOT%\report"
set "OUT=%ROOT%\dist\%SUBMISSION_NAME%"

echo == 1/4 Build jar and run tests
pushd "%CODE%" || exit /b 1
call "%CODE%\mvnw.cmd" -q package || (popd & exit /b 1)

echo == 2/4 Generate train/test ARFF
java -jar target\bankmining.jar preprocess --input data\raw\bank-additional-full.csv --out data\processed || (popd & exit /b 1)
popd

echo == 3/4 Compile report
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

echo == 4/4 Assemble %OUT%
if exist "%OUT%" rmdir /s /q "%OUT%"
if exist "%OUT%.zip" del /q "%OUT%.zip"
mkdir "%OUT%\code\data"
copy /y "%REPORT%\main.pdf" "%OUT%\report.pdf" >nul
for %%F in (target\bankmining.jar run.sh run.bat pom.xml mvnw mvnw.cmd) do copy /y "%CODE%\%%F" "%OUT%\code\" >nul
xcopy /e /i /q /y "%CODE%\.mvn" "%OUT%\code\.mvn" >nul
xcopy /e /i /q /y "%CODE%\src" "%OUT%\code\src" >nul
xcopy /e /i /q /y "%CODE%\data\raw" "%OUT%\code\data\raw" >nul
xcopy /e /i /q /y "%CODE%\data\processed" "%OUT%\code\data\processed" >nul

rem The JDK's jar tool writes a standard zip, so no zip utility is needed.
pushd "%ROOT%\dist"
jar --create --no-manifest --file "%SUBMISSION_NAME%.zip" "%SUBMISSION_NAME%" || (popd & exit /b 1)
popd
echo Done: %ROOT%\dist\%SUBMISSION_NAME%.zip
