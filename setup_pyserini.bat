@echo off
setlocal enabledelayedexpansion

rem ============================================================
rem  Pyserini environment setup (Windows)
rem  - Installs Temurin JDK 21 if no JDK 21 is found
rem  - Sets JAVA_HOME (user level)
rem  - Sets PYSERINI_CACHE (user level)
rem  - Verifies Java
rem ============================================================

rem ---- 1. Look for an existing Temurin JDK 21 ----
set "JDK_DIR="
for /d %%D in ("%ProgramFiles%\Eclipse Adoptium\jdk-21*") do set "JDK_DIR=%%~fD"

rem ---- 2. Install it if missing ----
if not defined JDK_DIR (
    echo JDK 21 not found. Installing Temurin 21 via winget...
    winget install --id EclipseAdoptium.Temurin.21.JDK -e --accept-package-agreements --accept-source-agreements
    for /d %%D in ("%ProgramFiles%\Eclipse Adoptium\jdk-21*") do set "JDK_DIR=%%~fD"
)

if not defined JDK_DIR (
    echo.
    echo ERROR: Could not find a JDK under "%ProgramFiles%\Eclipse Adoptium".
    echo Install one manually from https://adoptium.net and re-run this script,
    echo or set JDK_DIR in this file to your JDK folder.
    pause
    exit /b 1
)

echo Using JDK: !JDK_DIR!

rem ---- 3. Set JAVA_HOME (persistent for new terminals) ----
setx JAVA_HOME "!JDK_DIR!" >nul
set "JAVA_HOME=!JDK_DIR!"

rem ---- 4. Set PYSERINI_CACHE (persistent for new terminals) ----
rem CACHE_DIR was never defined, so PYSERINI_CACHE was set to an empty value; default it here
if not defined CACHE_DIR set "CACHE_DIR=%USERPROFILE%\.cache\pyserini"
if not exist "%CACHE_DIR%" mkdir "%CACHE_DIR%"
setx PYSERINI_CACHE "%CACHE_DIR%" >nul
set "PYSERINI_CACHE=%CACHE_DIR%"

rem ---- 5. Verify ----
echo.
echo JAVA_HOME       = !JAVA_HOME!
echo PYSERINI_CACHE  = !PYSERINI_CACHE!
echo.
"!JAVA_HOME!\bin\java.exe" -version

echo.
echo Done. Close and reopen your terminal / IDE (VS Code, PyCharm)
echo so it picks up the new environment variables.
echo Note: existing files in ~\.cache\pyserini are not moved automatically.
pause
endlocal