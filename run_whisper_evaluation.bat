@echo off
REM Double-clickable launcher (Windows) for the Whisper evaluation lab.
cd /d "%~dp0"
echo ==============================================
echo  Whisper STT Evaluation
echo ==============================================
echo.
where ffmpeg >nul 2>&1
if not %errorlevel%==0 ( echo ERROR: ffmpeg is not installed. Install it: choco install ffmpeg & echo. & pause & exit /b 1 )
if not exist .env ( echo ERROR: no .env file found. Copy .env.example to .env and paste your OpenAI key. & echo. & pause & exit /b 1 )
where conda >nul 2>&1
if %errorlevel%==0 ( conda run --no-capture-output -n bootcamp-env python whisper_evaluation.py %* ) else ( python whisper_evaluation.py %* )
echo.
pause
