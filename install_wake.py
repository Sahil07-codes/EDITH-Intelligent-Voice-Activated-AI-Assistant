"""Download the official tiny English KWS model; retain only INT8 inference assets."""
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen, Request
from kws import MODEL, MODEL_FILES, SherpaWake
from wake_config import KEYWORDS_FILE

NAME="sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"+NAME+".tar.bz2"
LIMIT=64*1024*1024

def extract_model(archive,staging):
    with tarfile.open(archive,"r:bz2") as tar:
        members={}
        for member in tar:
            path=member.name.removeprefix("./")
            if path.startswith(NAME+"/") and path.count("/")==1:
                filename=Path(path).name
                if filename in MODEL_FILES:
                    if filename in members or not member.isfile() or not 0<member.size<=LIMIT:
                        raise RuntimeError("Unexpected wake model archive member: "+filename)
                    members[filename]=member
        if set(members)!=set(MODEL_FILES):raise RuntimeError("Official model archive is incomplete")
        for name,member in members.items():
            source=tar.extractfile(member)
            if source is None:raise RuntimeError("Invalid model file")
            with source,(staging/name).open("wb") as target:shutil.copyfileobj(source,target)

def install():
    if all((MODEL/f).is_file() for f in MODEL_FILES):
        SherpaWake(MODEL)
        print("Fast wake model already installed and loads successfully.")
        return
    MODEL.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        root=Path(tmp)
        archive=root/"wake.tar.bz2"
        staging=root/"wake"
        staging.mkdir()
        print("Downloading official 3.3M-parameter English wake model...",flush=True)
        total=0
        with urlopen(Request(URL,headers={"User-Agent":"EDITH/2.2"}),timeout=60) as response,archive.open("wb") as handle:
            while True:
                block=response.read(128*1024)
                if not block:break
                total+=len(block)
                if total>LIMIT:raise RuntimeError("Model download exceeded size limit")
                handle.write(block)
        print(f"Downloaded {total/1024/1024:.1f} MiB.",flush=True)
        extract_model(archive,staging)
        # Build the actual native engine before replacing existing model files.
        engine=SherpaWake(staging)
        del engine
        MODEL.mkdir(exist_ok=True)
        for name in (*MODEL_FILES,KEYWORDS_FILE):
            (staging/name).replace(MODEL/name)
        print("Fast wake engine installed and initialized successfully.",flush=True)

if __name__=="__main__":install()
