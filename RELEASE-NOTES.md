# EDITH 2.7 — Accuracy listener

- New noise-augmented, locally trained wake network combined with the
  unchanged quiet-mic profile. Adaptive ambient gate, flexible boundary
  and faster re-arm on natural pauses. Same NEX wake word.
- Stronger command-only multilingual Whisper base, CPU INT8 via
  faster-whisper 1.2.1. Official public model downloaded during one-time
  setup; not included in ZIP.
- Single bounded asynchronous decoding worker drains the microphone while
  recognizing; no full speech inference before activation. No second ASR
  decoder in the new default path. Vosk available explicitly via start-lite.
- Confidence-based task review, uncertain deadline-word review, and
  unresolved apparent deadline review. Approve or discard pending tasks;
  no unapproved task/reminder is created.
- Existing local task database, token, pause settings and speech learning
  rules preserved. No raw recordings saved.
- 122 software tests passed (native Whisper calls mocked), including
  asynchronous audio draining, confidence-based review and DB approval.
  Native CPU/Windows speech recognition must be verified after setup.
