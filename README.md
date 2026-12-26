# EDITH v2.7.0 — Accuracy listener

Offline Windows task assistant with a personalized NEX wake detector
(pronounced NEXT) and optional local multilingual Whisper ASR.

## Installation / update

See UPDATE-VOICE.md. Stop EDITH and extract this ZIP into your existing
project; preserve data/, .venv/, models/speech/ and other model folders.
Run setup-accuracy.bat once with an Internet connection, then
start-edith.bat. The setup downloads public model weights to
models/whisper-base rather than bundling them in the ZIP.
For a fresh installation, Python 3.11 64-bit is recommended; run
setup-edith.bat, which calls the accuracy setup. The former Vosk model
is only required for optional start-lite.bat or Vosk wake compatibility.
The normal launcher requires Whisper, and makes no silent fallback.

## Usage

Open http://127.0.0.1:8765; use your existing token if required. Enable
listening. Say NEXT, then your task. Begin within 15 seconds. The
adjustable pause setting is 2.5, 4 or 6 seconds. Active speech refreshes
the idle window; the two-minute capture safety limit discards incomplete
audio. The accuracy engine runs once when you stop speaking, not during
idle background conversation. While it transcribes, microphone input is
drained without accepting another wake. Wait for it to finish before
issuing the next task. No real-time draft is produced by the accuracy
engine. The optional Vosk mode retains live drafts.

Recognized confident tasks save automatically. Uncertain transcriptions
and unresolved apparent deadlines enter the review inbox for correction
or dismissal. Confidence is heuristic; a confidently wrong transcript
can still be saved, so review the results. User-approved speech
corrections remain in SQLite and are applied before task extraction.

## Model and efficiency

Two compact trained wake profiles: quiet-room and noise-augmented,
with an adaptive microphone noise floor. Both use normalized acoustic
features and bounded inference only around speech onset; no general ASR
runs before activation. The command stage uses faster-whisper 1.2.1,
multilingual Whisper base, CPU int8, 1 worker and at most 4 threads
(configurable via EDITH_ASR_THREADS). Language is auto-detected by default;
EDITH_ASR_LANGUAGE may be auto, en or hi. Model loading consumes resident
RAM while listening; actual laptop latency, RAM and battery have not
been measured. Command audio is bounded to ~2 minutes in RAM and discarded.
No cloud inference, no permanent audio recordings, no biometric
speaker authentication or acoustic self-training.

One-time model sources:
- https://github.com/SYSTRAN/faster-whisper (MIT)
- https://huggingface.co/Systran/faster-whisper-base (MIT)

The public model download and installed native packages are necessary
for actual ASR; tests in this source delivery use mocks, not native
Whisper decoding.

## Check and tests

Stop EDITH and run check-nex.bat for actual microphone/wake/command
verification, with results printed rather than saved. Run
.\.venv\Scripts\python.exe -m unittest discover -s tests -v for
software tests. See TRAINING-REPORT.md for scoped acoustic wake replay
results and known limitations. Windows sleep and native mobile
background listening remain outside this desktop release.
