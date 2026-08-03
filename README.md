# LAB | Compare Whisper vs Google STT

Evaluate OpenAI **Whisper** for a client considering it for meeting transcription: transcribe audio,
build a ground-truth reference, measure **Word Error Rate (WER)**, analyse **cost at scale**, and
produce an evaluation report plus a two-voice **pair comparison**.

**Author:** Nnanyelugo Ahukannah

> **About the title.** The Ironhack unit is called *"Compare Whisper vs Google STT"*, but the lab
> instructions contain **no Google STT step** — the actual assignment is a Whisper *evaluation*
> (WER + cost + recommendation). This repo implements the real assignment. A genuine Google
> Speech-to-Text comparison would need Google Cloud credentials (happy to add it if required).
>
> **Synthetic demo.** Recording a human voice can't be automated, so two macOS `say` voices stand
> in for a pair of students — **Speaker A** (clean, British) and **Speaker B** (faster + light noise,
> Australian). Because the audio is generated from known scripts, those scripts *are* the
> human-verified ground truth, which lets us measure WER exactly. Swap in real recordings any time.

## Results (this run)

| | Speaker A (clean) | Speaker B (faster + noisy) |
|---|---|---|
| **WER** | **7.3%** | **11.3%** |
| Accuracy | 92.7% | 88.7% |

The gap tracks the deliberate differences (pace + noise). Most errors were **number formatting**
("four hundred" → "400") and **hyphenation** ("speech to text" → "speech-to-text"). Full write-ups in
**[REPORT.md](REPORT.md)** and **[PAIR_COMPARISON.md](PAIR_COMPARISON.md)**.

## Setup

```bash
pip install -r requirements.txt   # openai, pydub, jiwer, python-dotenv
brew install ffmpeg               # pydub needs it (Windows: choco install ffmpeg)
cp .env.example .env              # then paste your OpenAI key into .env
```

`.env` is git-ignored and must never be committed.

## Running it

```bash
python whisper_evaluation.py                # full evaluation for both voices (paid Whisper calls)
python whisper_evaluation.py --make-audio   # only generate the sample audio (free, no API calls)
```

Or double-click `run_whisper_evaluation.command` (macOS) / `run_whisper_evaluation.bat` (Windows).

> **Cost note:** each full run makes a few Whisper API calls (~$0.006/audio-minute) — a fraction of a
> cent for these short clips.

## What's here

| File | |
|---|---|
| `whisper_evaluation.py` | **Main deliverable** — audio, transcription, WER, cost, reports. |
| `REPORT.md` | 1-page evaluation report (accuracy, cost, insights, recommendation). |
| `PAIR_COMPARISON.md` | 1-page pair comparison of the two voices. |
| `output/*_transcription.json` | Whisper text + ground truth per speaker. |
| `output/*_wer.json` | WER metrics + error breakdown per speaker. |
| `output/*_cost.json` | Cost analysis per speaker. |
| `output/evaluation_results.json` | Combined results. |
| `output/run_output.txt` | Console output of a successful run. |
| `audio/` | Generated `.wav` samples (git-ignored). |

## How it works (the 7 steps)

1. **Record** — synthesise two voices with `say` (Speaker B is faster + noisier on purpose).
2. **Transcribe** — Whisper (`whisper-1`) on each clip.
3. **Ground truth** — the TTS script is the exact reference (no manual correction needed here).
4. **WER** — `jiwer.process_words` after lower-casing + de-punctuating; numbers left as-is so
   digit-vs-word mismatches show up as the real errors they are.
5. **Cost** — per-minute pricing projected to the client's monthly volumes (100 / 400 / 1000 hrs).
6. **Report** — a 1-page evaluation with a deploy recommendation.
7. **Pair comparison** — Speaker A vs Speaker B, with patterns and joint recommendation.

### Note vs the lab's code template

The lab template uses `jiwer.compute_measures`, which is **deprecated** in current jiwer. This repo
uses the supported `jiwer.process_words` API instead — same metrics, no deprecation warnings.
