# EDITH v2.7 — Accuracy listener

## Update your existing Windows installation

1. Stop EDITH with Ctrl+C.
2. Extract this ZIP directly into your existing task-assistant directory.
   Replace code and static files and merge models/. Keep data/, .venv/,
   models/speech/ and other installed model folders.
3. In the existing project directory, run:

       .\setup-accuracy.bat

   This is a one-time online installation of faster-whisper and its
   dependencies, and a download of the public Systran multilingual
   Whisper base model (~148 MB for model files; Python dependencies
   add disk space). It validates local CPU INT8 model loading. No
   microphone audio is sent anywhere. Python 3.11 64-bit is recommended
   if existing Python's native package installation is incompatible.
4. After setup succeeds, run:

       .\start-edith.bat

5. Refresh http://127.0.0.1:8765 with Ctrl+F5. Enable listening. The
   dashboard should show Dual-profile NEX (noise-adaptive) and
   Whisper base multilingual · CPU INT8.
6. Say NEXT, pause briefly, then speak a full English or Hindi/Hinglish
   task. Use 2.5 or 4 seconds silence setting. Wait for the "Recognizing
   your full command" status to finish before issuing another command.

The new recognizer is local, and receives only the activated command.
No ongoing idle speech decoding. Whisper accuracy may still vary,
particularly with mixed-language speech and background voices.

## Handling uncertain recognition

Clear recognized tasks are saved automatically. Low-confidence voice
results or unresolved apparent deadlines go into the Voice tasks needing
review panel instead. Review and add lets you correct the task title,
deadline and priority before saving it. Discard removes the pending item.
The original recognized text is retained as the task source. No audio
file is stored. Confidence is heuristic and can miss confidently wrong
transcriptions; check saved tasks.

Speech learning from v2.6 is unchanged and applies explicitly approved
phrase corrections. The new speech engine does not self-train on voice.

## Troubleshooting

- Run .\check-nex.bat after stopping EDITH. It checks three deliberate wake
  commands (including Hinglish) and one ordinary phrase, prints actual
  wake hits, transcripts, would-save tasks and review decisions. It
  creates no tasks and saves no raw audio.
- To force English rather than automatic language selection (optional):

       $env:EDITH_ASR_LANGUAGE="en"
       .\start-edith.bat

  Set "hi" for Hindi, or "auto" to restore language detection. Mixed
  English/Hindi transcription can remain imperfect.
- The Whisper worker uses up to four CPU threads by default. Set
  EDITH_ASR_THREADS to 2 if responsiveness or power use is a concern.
- If you want the old Vosk ASR with the improved wake detector, run
  .\start-lite.bat. This deliberately sacrifices accuracy potential
  to avoid the new model; the default launcher does not silently fall
  back when the accuracy engine is missing.

The earlier trained wake model remains intact and has a second
noise-augmented profile. No new enrollment is required. See
TRAINING-REPORT.md for measured wake-only regression results. Native
Windows Whisper accuracy and speed have not been measured in the build
environment.
