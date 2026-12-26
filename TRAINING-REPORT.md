# EDITH v2.5.0 — Personalized NEX training results

Training used the owner's 116.76-second recording with the owner-confirmed
order: standalone NEX repetitions, NEX + commands, then ordinary speech.
Approximate boundaries were estimated from the waveform. Training included
14 isolated positive utterances and 3 command-leading keywords, with
synthetic speed/gain/noise variation, and ordinary speech/command-tail
negative windows. The final fit used 30,620 derived windows, including
4,232 positive windows. These are augmented windows, not independent
recordings. A compact 24-hidden-unit neural classifier (6,793 parameters)
uses normalized time-frequency features, plus a short quiet-boundary check.

## Results measured on supplied recordings

| Check | Result |
| --- | --- |
| Positive utterances excluded from fitting (7 isolated, 2 full command clips) | 9/9 detected |
| Same 9 recordings with digital gain reduced by 6 dB | 9/9 detected |
| Ordinary speech development clips | 0/11 triggered |
| Entire ordinary-speech section (~45 seconds) | 0 wakes |
| Earlier 6-second laptop microphone WAV, excluded from fitting | NEX detected |
| Earlier laptop WAV with gain reduced 6 dB | NEX detected |
| Estimated acoustic endpoint-to-detection delay in nine positive examples | 45–75 ms |
| Model on disk | 26,413 bytes |
| Wake-side replay of ~46 s negative section | 73 ms processing time on build host |
| Automated project tests | 95 passed |

The negatives are **development** samples, some were used for fitting/hard
negative mining. They are not independent false-activation validation.
The held-out positive evaluations use a single training session, and
the earlier laptop sample is only one distinct recording. Gains are
digital simulation, not a real noise or distance benchmark. The estimated
delay is relative to the detector's estimated end boundary and excludes
dashboard polling and speech transcription. Host replay performance excludes
microphone, real Vosk decoding, server, and OS overhead. Windows CPU,
RAM and battery use have not been measured. Tasks and Vosk transcription
could not be verified against the actual installed native Windows models
here. Use the live check to confirm both parts separately.

Privacy: no original audio or private task database included. The trained
weights encode acoustic characteristics. They are not identity verification,
and the common word NEXT can still trigger EDITH unexpectedly.

## v2.6 regression check

The v2.5 trained wake model is byte-for-byte unchanged. Its nine held-out
positive clips still triggered 9/9; the eleven development negatives
triggered 0/11, the continuous ordinary section triggered 0 wakes, and the
earlier separate microphone WAV still triggered NEX. The v2.6 software
suite has 110 passing tests. The new simulated tests cover a deadline
spoken after a 1.8-second pause, 3.2-second pause after an incomplete
phrase, a command longer than 35 seconds, configurable 6-second pauses,
discard-on-120-second-limit, Vosk internal-segment accumulation, local
correction persistence and authenticated API access. These do not
measure actual Windows acoustic recognition accuracy.

## v2.7 wake robustness and accuracy listener

The original 26,413-byte quiet-room profile is unchanged. A second
noise-augmented 24-hidden-unit profile was trained using the existing
owner-labeled recording; 138,608 augmented feature windows, including
11,826 positive windows, are derived from the same training utterances,
not new independent recordings. It uses gain/speed/noise/reverb augmentation,
an adaptive energy onset gate, a noise-relative endpoint check and a
stronger score requirement when there is no quiet gap. The earlier
profile is permitted in quiet pre-roll, preserving the separate laptop
sample that the new profile alone missed. Both models total ~53 KB.

Wake regression on supplied clips: 9/9 positive held-out examples, 0/11
ordinary development clips; earlier separate laptop WAV detected.
Continuous ~45-second ordinary development section: zero wakes.
A controlled stress comparison using the same 9 positive and 11
negative clips (deterministic digital modifications, not new acoustic
recordings):

| Condition | Old positive hits | New positive hits | Old false wakes | New false wakes |
|---|---:|---:|---:|---:|
| Clean | 9/9 | 9/9 | 0/11 | 0/11 |
| Gain reduced 12 dB | 9/9 | 9/9 | 0/11 | 0/11 |
| Added synthetic white noise (~18 dB speech/noise ratio) | 0/9 | 7/9 | 0/11 | 0/11 |
| Simulated reverb | 9/9 | 9/9 | 0/11 | 0/11 |
| Faster speech (time-resampled) | 9/9 | 9/9 | 1/11 | 1/11 |
| Slower speech (time-resampled) | 9/9 | 9/9 | 0/11 | 0/11 |

The negative clips are development data and some were used in training.
Synthetic conditions are not an independent real-world accuracy benchmark.
The noise stress result is improved but not perfect; one fast-speech
negative still activates. Real-world user reported 50% detection on v2.6,
so a fresh microphone test is necessary. The two profiles together replayed
the ordinary section in ~275 ms on the build host, excluding real
microphone, ASR and dashboard.

The replacement command engine, Whisper base (multilingual CTranslate2
CPU INT8), is wired to an asynchronous worker and word confidence review.
122 project tests passed, including mock-native-ASR integration. Native
Whisper dependencies and weights are not available in the build host.
Actual transcript accuracy, latency, CPU/RAM/battery, and Windows setup
must be verified after the one-time public model download.
