"""Download the public verified release asset at build time."""
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
URL="https://github.com/PushpaSamunuru/modelforge-ai/releases/download/v0.2.0/"
DEST=ROOT/"artifacts/deployment"
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/"modelforge-deployment.tar.gz"
        with urllib.request.urlopen(URL+archive.name,timeout=180) as response, archive.open("wb") as f:
            shutil.copyfileobj(response,f)
        expected=urllib.request.urlopen(URL+"deployment-sha256.txt",timeout=30).read().decode().split()[0]
        with archive.open("rb") as f:
            observed=hashlib.file_digest(f,"sha256").hexdigest()
        if observed!=expected:
            raise RuntimeError("Deployment archive SHA-256 mismatch")
        allowed={"scorer_int8.onnx","deployment_manifest.json","tokenizer/tokenizer.json",
                 "tokenizer/tokenizer_config.json","UPSTREAM-APACHE-2.0.txt","tokenizer/special_tokens_map.json","tokenizer/merges.txt","tokenizer/vocab.json"}
        with tarfile.open(archive,"r:gz") as tf:
            for member in tf.getmembers():
                name=member.name.removeprefix("./")
                if member.isfile() and name in allowed:
                    dest=DEST/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with tf.extractfile(member) as src,dest.open("wb") as out:
                        shutil.copyfileobj(src,out)
        for required in ("scorer_int8.onnx","deployment_manifest.json","tokenizer/tokenizer.json","tokenizer/tokenizer_config.json"):
            if not (DEST/required).is_file():raise RuntimeError("Required model file missing: "+required)
    print("Verified deployment asset downloaded and extracted.")
if __name__=="__main__":main()
