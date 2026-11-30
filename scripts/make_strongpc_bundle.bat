@echo off
rem Windows wrapper for scripts/make_strongpc_bundle.sh (needs Git for Windows, which brings sh.exe).
rem Run from anywhere, also from PowerShell:  cmd /c scripts\make_strongpc_bundle.bat
setlocal
set "SH="
for %%P in ("%ProgramFiles%\Git\bin\sh.exe" "%ProgramFiles(x86)%\Git\bin\sh.exe" "%LocalAppData%\Programs\Git\bin\sh.exe") do (
  if not defined SH if exist %%P set "SH=%%~P"
)
if not defined SH for /f "delims=" %%S in ('where sh 2^>nul') do if not defined SH set "SH=%%S"
if not defined SH (
  echo sh.exe not found. Install Git for Windows, or run  sh scripts/make_strongpc_bundle.sh  in Git Bash. 1>&2
  exit /b 1
)
rem Forward slashes: sh treats a backslash path as one file name (dirname would give ".").
set "SCRIPT=%~dp0make_strongpc_bundle.sh"
"%SH%" "%SCRIPT:\=/%"
exit /b %ERRORLEVEL%
