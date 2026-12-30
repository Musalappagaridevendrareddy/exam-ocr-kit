@echo off
rem Double-click on the Halo: gets the newest paper list and reader, then reads every paper not done yet.
rem It leaves run.ps1 and RUN.cmd alone (the antivirus there blocks run.ps1), so do not use "git pull".
cd /d "%~dp0"
git fetch origin && git checkout origin/main -- colab seed backend papers.json download_papers.py README.txt
if errorlevel 1 echo COULD NOT UPDATE (see the message above). Going on with the files already here.
if not exist run-ocr.ps1 git show origin/main:run.ps1 > run-ocr.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-ocr.ps1" %*
pause
