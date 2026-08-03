# Pair Comparison Summary

**Author:** Nnanyelugo Ahukannah

Two synthetic voices stand in for a pair of students, deliberately differing in voice, speaking pace, and audio quality — the variables that drive real-world STT accuracy.

## Side by side

| | Speaker A (clean) | Speaker B (faster + noisy) |
|---|---|---|
| Voice | Daniel (en-GB) | Karen (en-AU) |
| Duration | 24.4s | 20.1s |
| **WER** | **7.3%** | **11.3%** |
| Accuracy | 92.7% | 88.7% |
| Sub / Ins / Del | 2 / 0 / 3 | 4 / 0 / 4 |

## Patterns & insights

- **Speaker A (clean baseline)** scored the lower WER (7.3% vs 11.3%). The gap tracks the deliberate differences: faster speech + background noise make transcription harder.
- **Numbers** were the most common error: spoken number-words often come back as digits, counting as substitutions unless you normalise them.
- **Proper nouns / jargon** (e.g. names, product names) are error-prone — a prompt with the expected vocabulary would help (the guided-transcription trick from the Whisper lab).

## Joint recommendation

Whisper is production-viable for meeting transcription, but budget for a post-processing / human-review layer on numbers and names, and always evaluate on the client's *own* audio: voice, accent, pace, and room noise move the WER more than the model choice does.
