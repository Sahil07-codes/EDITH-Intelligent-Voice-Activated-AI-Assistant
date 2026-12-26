"""Run inside the EDITH v2.2 project using its existing Python environment.

Tests one user-spoken sample using the exact installed wake engine, with
and without VAD and with a lower threshold, and runs Vosk once on the
same sample. No audio files, task writes, network calls or setup changes.
"""
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "kws.py").is_file() or not (HERE / "fast_voice.py").is_file():
    sys.exit("Place this diagnostic script beside voice.py in your EDITH project folder.")

from audio import RATE, FRAME_BYTES, make_detector, peak_level
from kws import SherpaWake, MODEL
from fast_voice import FastPipeline, VoskCommand
from voice import load_models, input_device
from wake import WakeSession

def frames(pcm):
    return [pcm[i:i+FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)
            if len(pcm[i:i+FRAME_BYTES]) == FRAME_BYTES]

def native_probe(wake, blocks):
    """Use the same engine and report any native keyword, including unexpected labels."""
    wake.reset()
    found = []
    elapsed = 0.0
    for block in blocks:
        elapsed += len(block) / (RATE * 2)
        samples = wake.np.frombuffer(block, dtype="<i2").astype(wake.np.float32)
        samples *= 1 / 32768
        wake.stream.accept_waveform(RATE, samples)
        while wake.engine.is_ready(wake.stream):
            wake.engine.decode_stream(wake.stream)
            native = getattr(wake.engine, "keyword_spotter", None)
            word = (native.get_result(wake.stream).keyword if native is not None
                    else wake.engine.get_result(wake.stream)).strip()
            if word:
                found.append((word, round(elapsed, 2)))
                wake.reset()
                break
    return found

def full_pipeline(wake, model, blocks):
    hits, commands, tasks = [], [], []
    detector, _ = make_detector()
    gate = WakeSession()
    def on_wake(hit, lag):
        gate.activate()
        hits.append((hit.keyword, lag))
    def on_command(text):
        commands.append(text)
        result = gate.process(text, allow_wake=False)
        if result["kind"] == "task":
            task = result["task"]
            tasks.append((task["title"], task["due"]))
        return gate.remaining() > 0
    pipe = FastPipeline(wake, lambda: VoskCommand(model), detector, on_wake,
                        on_command, gate.clear)
    for block in blocks:
        pipe.feed(block)
    return hits, commands, tasks, round(pipe.kws_seconds, 2), pipe.ignored

def main():
    import sounddevice as sd
    import numpy as np

    print("\nEDITH v2.2 wake diagnostics (no task or audio will be saved)", flush=True)
    device = input_device()
    print("Input device:", sd.query_devices(device, "input")["name"], flush=True)
    wake = SherpaWake()
    model = load_models()
    threshold = os.environ.get("EDITH_WAKE_THRESHOLD", "0.25")
    print("Configured wake threshold:", threshold)
    print("Keyword tokens:", (MODEL / "edith-keywords.txt").read_text(encoding="utf-8").strip())
    input("\nPress Enter. Say ONLY: EDITH, today I need to submit my assignment. Then stay quiet.")
    print("RECORDING 8 seconds - speak now.", flush=True)
    chunks = []
    overflow_count = 0
    with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                           blocksize=RATE//25, device=device) as stream:
        for _ in range(8 * 25):
            data, overflow = stream.read(RATE//25)
            chunks.append(bytes(data))
            overflow_count += int(overflow)
    pcm = b"".join(chunks)
    recorded = frames(pcm)
    # Extra silence ensures the native streaming decoder can finish its lookahead.
    blocks = recorded + [b"\0"*FRAME_BYTES] * 75
    detector, vad_name = make_detector()
    voiced = sum(bool(detector(f)) for f in recorded)
    signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    rms = float(np.sqrt(np.mean(signal * signal)))
    rms_db = 20 * np.log10(max(rms, 1/32768))
    print("\n--- EDITH WAKE REPORT ---", flush=True)
    print("Microphone peak dBFS:", peak_level(pcm))
    print("Recording RMS dBFS:", round(float(rms_db), 1))
    print("Audio overflow blocks:", overflow_count)
    print("VAD:", vad_name, "| speech seconds:", round(voiced*0.02, 2))
    print("Testing standard EDITH pipeline...", flush=True)
    hits, commands, tasks, checked, ignored = full_pipeline(wake, model, blocks)
    print("Pipeline wake hits:", hits)
    print("Pipeline recognized task text:", commands)
    print("Would save (nothing written):", tasks)
    print("Keyword-check audio seconds:", checked, "| ignored segments:", ignored)
    print("Testing same recording without VAD...", flush=True)
    raw = native_probe(wake, blocks)
    print("Native KWS at configured threshold, without VAD:", raw)
    print("Testing same recording with normal Vosk transcription...", flush=True)
    cmd = VoskCommand(model)
    for block in blocks:
        cmd.feed(block)
    transcription = cmd.finish().get("text", "")
    print("Independent Vosk transcription:", transcription or "(no speech)")
    del cmd, wake

    low = []
    if not raw and float(threshold) > 0.15:
        print("Testing same recording at lower threshold 0.15...", flush=True)
        previous = os.environ.get("EDITH_WAKE_THRESHOLD")
        try:
            os.environ["EDITH_WAKE_THRESHOLD"] = "0.15"
            low_wake = SherpaWake()
            low = native_probe(low_wake, blocks)
            del low_wake
        finally:
            if previous is None:
                os.environ.pop("EDITH_WAKE_THRESHOLD", None)
            else:
                os.environ["EDITH_WAKE_THRESHOLD"] = previous
        print("Native KWS at threshold 0.15, without VAD:", low)
    if tasks:
        verdict = "This recording passed the wake and task interpretation pipeline. Live failure may be intermittent."
    elif hits:
        verdict = "Wake succeeded; inspect command transcription / task parsing next."
    elif raw:
        verdict = "Native keyword spotted but pipeline did not arm. Investigate VAD/stream reset/keyword gating or result label."
    elif low:
        verdict = "Only the more sensitive keyword engine detected this recording. Wake threshold is implicated."
    elif voiced == 0 or not transcription:
        verdict = "Audio/VAD or speech intelligibility may be the problem. Inspect mic level, device, and transcription."
    else:
        verdict = "Vosk heard speech but the keyword spotter missed this sample even at tested sensitivity. Investigate keyword pronunciation/model matching."
    print("Verdict:", verdict)
    print("--- END REPORT ---")
    print("No tasks or audio recordings were written. Share only this test output if you want help.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDiagnostic cancelled.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
