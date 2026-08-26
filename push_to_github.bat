@echo off
setlocal

cd /d "%~dp0"

if "%~1"=="" (
    set "COMMIT_MESSAGE=Update microplastic detection project"
) else (
    set "COMMIT_MESSAGE=%~1"
)

echo Staging changes...
git add -A
if errorlevel 1 goto :error

git diff --cached --quiet
if errorlevel 2 goto :error
if not errorlevel 1 (
    echo No changes to commit.
    exit /b 0
)

echo Creating commit: %COMMIT_MESSAGE%
git commit -m "%COMMIT_MESSAGE%"
if errorlevel 1 goto :error

echo Pushing to GitHub...
git push
if errorlevel 1 goto :error

echo.
echo Push completed successfully.
exit /b 0

:error
echo.
echo Push failed. Review the Git message above and try again.
exit /b 1
