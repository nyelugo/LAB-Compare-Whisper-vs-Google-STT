#!/bin/bash
# Double-clickable launcher (macOS) for the Whisper evaluation lab.
cd "$(dirname "$0")" || exit 1
echo "=============================================="
echo " Whisper STT Evaluation"
echo "=============================================="
echo
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ERROR: ffmpeg is not installed. Install it:  brew install ffmpeg"; echo
    read -r -p "Press Enter to close..."; exit 1
fi
if [ ! -f .env ]; then
    echo "ERROR: no .env file found. Copy .env.example to .env and paste your OpenAI key."; echo
    read -r -p "Press Enter to close..."; exit 1
fi
if command -v conda >/dev/null 2>&1 && conda env list | grep -q bootcamp-env; then
    conda run --no-capture-output -n bootcamp-env python whisper_evaluation.py "$@"
else
    python3 whisper_evaluation.py "$@"
fi
echo
read -r -p "Press Enter to close..."
