"""Explicit one-time model setup; no microphone or user audio accessed."""
from accuracy_asr import MODEL, model_available, load_whisper

def main():
    from faster_whisper.utils import download_model
    print("Preparing the public multilingual Whisper base model (about 148 MB)...",flush=True)
    if not model_available():
        MODEL.mkdir(parents=True,exist_ok=True)
        download_model("base",output_dir=str(MODEL))
    if not model_available():raise RuntimeError("Incomplete model download. Re-run setup-accuracy.bat.")
    print("Validating local CPU INT8 model. No recognition or microphone access.",flush=True)
    model=load_whisper()
    print("Whisper ready. The app will use the local directory:",MODEL,flush=True)
if __name__=="__main__":main()
