"""固定リビジョンの ONNX モデルをダウンロードして SHA-256 を検証する。"""

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

URL = (
    "https://huggingface.co/onnx-community/"
    "mobilenet_v2_1.0_224-plant-disease-identification-ONNX/"
    "resolve/95110a1ffcc188d1b5a36524d52e303e40c2403d/onnx/model.onnx"
)
SHA256 = "c209f96f0a87a265b0ff6765c2e84d48038a7d8b8692d7629445b4513c344eb7"
TARGET = Path(__file__).resolve().parent / "model.onnx"


def ensure_model() -> Path:
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        return TARGET

    with tempfile.TemporaryDirectory(dir=TARGET.parent) as temporary:
        candidate = Path(temporary) / TARGET.name
        digest = hashlib.sha256()
        with urlopen(URL, timeout=60) as response, candidate.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("モデルのSHA-256が一致しません。")
        os.replace(candidate, TARGET)
    return TARGET


if __name__ == "__main__":
    print(f"モデルを確認しました: {ensure_model()}")
