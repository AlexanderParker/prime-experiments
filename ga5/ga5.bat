@echo off
rem Start the ga5 terminal UI on the data in this folder (seeds.csv and the logs).
rem Anything after the name is passed on, for example: ga5.bat --help
setlocal
set "EXE=%~dp0rust\target\release\ga5.exe"
if not exist "%EXE%" cargo build --release --manifest-path "%~dp0rust\Cargo.toml"
"%EXE%" --data-dir "%~dp0." %*
if errorlevel 1 pause
