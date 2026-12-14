@echo off
rem A.R.G.U.S. PC check: lists everything ARGUS needs on this PC (files, Bangla voice, models, packages,
rem speakers, microphone, internet) and what to copy or install. Changes nothing.
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%tools\check_argus.py" goto wrongfolder

rem Find the project's Python environment: the usual folder names first, then any folder here
rem that is one. Its python.exe is started directly, so a moved or renamed environment works too.
set "PY="
set "ENVDIR="
set "BROKEN="
for %%V in (.ARGUS_venv ARGUS_venv .venv venv) do if not defined PY call :tryenv "%ROOT%%%V"
pushd "%ROOT%"
for /d %%D in (*) do if not defined PY call :tryenv "%ROOT%%%D"
popd
if defined ENVDIR set "VIRTUAL_ENV=%ENVDIR%"
if defined ENVDIR set "PATH=%ENVDIR%\Scripts;%ENVDIR%;%ENVDIR%\Library\bin;%PATH%"

rem No environment folder here: use the Python that is already active (a terminal with yours on).
if defined PY goto run
python -c "pass" >nul 2>nul
if not errorlevel 1 set PY=python
if defined PY goto run
py -3 -c "pass" >nul 2>nul
if not errorlevel 1 set PY=py -3
if not defined PY goto nopython

:run
cd /d "%ROOT%"
%PY% tools\check_argus.py %*
echo.
echo The list above is also saved in this folder as ARGUS_check_%COMPUTERNAME%.txt
pause
goto done

:tryenv
rem %1 = a folder. Sets PY and ENVDIR when it is a Python environment whose python.exe starts.
set "CAND="
if exist "%~1\Scripts\python.exe" set "CAND=%~1\Scripts\python.exe"
if not defined CAND if exist "%~1\conda-meta" if exist "%~1\python.exe" set "CAND=%~1\python.exe"
if not defined CAND goto :eof
"%CAND%" -c "pass" >nul 2>nul
if errorlevel 1 goto tryenvbad
set PY="%CAND%"
set "ENVDIR=%~1"
goto :eof
:tryenvbad
if not defined BROKEN set "BROKEN=%CAND%"
goto :eof

:wrongfolder
echo.
echo CHECK_ARGUS.bat must be in the ARGUS folder, next to ARGUS.bat and the tools folder.
echo.
pause
goto done

:nopython
echo.
echo No Python environment was found in  %ROOT%
echo Turn your ARGUS venv on in a terminal and run:  python tools\check_argus.py
echo.
pause

:done
endlocal
