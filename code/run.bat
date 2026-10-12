@echo off
rem Forwards all arguments to the runnable jar. Paths you pass are resolved against YOUR
rem current directory, not this script's directory.
rem Build first: mvnw.cmd -q package   (the submission zip ships the jar next to this script)
setlocal
set "JAR=%~dp0bankmining.jar"
if not exist "%JAR%" set "JAR=%~dp0target\bankmining.jar"
if not exist "%JAR%" (
  echo Jar not found in %~dp0 or %~dp0target - build it first with: cd /d "%~dp0" ^&^& mvnw.cmd -q package 1>&2
  exit /b 1
)
java -jar "%JAR%" %*
exit /b %ERRORLEVEL%
