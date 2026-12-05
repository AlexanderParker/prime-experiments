@echo off
rem Open the plotter on this folder's seeds.csv, on the best seed unless --seed n is given:
rem its value at each n beside the n-th prime, with the matches marked.
setlocal
set "EXE=%~dp0rust\target\release\ga5-plot.exe"
if not exist "%EXE%" cargo build --release --manifest-path "%~dp0rust\Cargo.toml" -p ga5-plot
if not exist "%EXE%" (
  echo ga5-plot.exe is not there and could not be built.
  pause
  exit /b 1
)
rem The plotter is a window of its own, so this console does not wait for it.
start "" "%EXE%" --data-dir "%~dp0." %*
