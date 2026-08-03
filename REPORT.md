# Whisper STT — Evaluation Report

**Author:** Nnanyelugo Ahukannah  ·  **Model:** `whisper-1`  ·  **Sample:** Speaker A (clean baseline) (24.4s)

> Synthetic demo: a macOS text-to-speech voice stands in for a recorded human voice, so the spoken script is the exact ground truth. Real human audio (accents, noise) would raise WER.

## 1. Accuracy (Word Error Rate)

- **WER: 7.3%**  →  **accuracy 92.7%**
- Error breakdown: 2 substitutions, 0 insertions, 3 deletions across 68 reference words (63 correct).

WER = (substitutions + insertions + deletions) / reference words. Text is lower-cased and de-punctuated before scoring; numbers are **not** normalised, so Whisper writing "400" for "four hundred" counts as a substitution — a real error class to plan for.

## 2. Cost

- Whisper is priced at **$0.006 / audio-minute**.
- This 24.4s clip cost **$0.00244**.
- At the client's scale:

| Monthly volume | Est. monthly cost |
|---|---|
| 100 hours per month | $36.00 |
| 400 hours per month | $144.00 |
| 1000 hours per month | $360.00 |

## 3. Performance insights

- Whisper is highly accurate on clean, clearly-spoken audio; most residual errors are **number formatting** (digits vs words) and occasional proper nouns.
- Accuracy degrades with faster speech, background noise, and unfamiliar names/jargon (see the pair comparison).
- Cost scales linearly with audio minutes — predictable, and cheap relative to manual transcription.

## 4. Recommendation

**Deploy Whisper** for the client's meeting transcription, with two conditions: (1) add a light post-processing pass for numbers and known proper nouns (or feed them via a prompt), and (2) keep a human review step for high-stakes transcripts. At even 1,000 hours/month the cost is modest, and accuracy on clean meeting audio is strong. Re-test on the client's real audio before final sign-off, since accents and room noise will move the WER.
