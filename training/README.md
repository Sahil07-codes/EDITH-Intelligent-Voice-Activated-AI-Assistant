# Reproducibility

The original recording and the earlier microphone WAV are **not included**.
The trainer uses their owner-provided recording order and manually estimated
utterance boundaries. It fits an acoustic classifier on time-normalized
speech features with speed/gain/noise augmentation, negative speech windows,
and additional onset-focused hard examples. It is not speaker verification.

Runtime uses NumPy only for the trained wake classifier. Optional retraining
requires ffmpeg on PATH and numpy, scipy, scikit-learn. Run:

    python training/fit_recording.py "Recording.m4a" --mic-test "mic-test.wav" --output nex-candidate.npz

The timestamps are specific to the original 116.76-second recording. The
script will not overwrite an existing output, and creates a new model for
review rather than changing the deployed model. The already trained model
is in models/nex-personal.npz. Do not retrain using an unrelated recording
without changing labels and boundaries.

## Noise-adaptive model (v2.7)

The second training script applies stronger realistic gain, speed,
colored/white noise and reverb augmentations to the same confirmed
recording and calibrates with clean/noisy development clips. Run only
if you want to reproduce the experiment:

    python training/fit_robust.py "Recording.m4a" --mic-test "mic-test.wav" --output nex-robust-candidate.npz

The deployed dual detector is in nex_model.py; the robust candidate
alone misses the previous independent microphone sample, hence the
quiet-profile fallback. The original audio is not bundled.
