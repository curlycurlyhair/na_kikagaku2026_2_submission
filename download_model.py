"""公開モデルの固定ファイルを取得するセットアップ処理。"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

MODEL_DIR = Path(__file__).resolve().parent / "plantvillage-mobilenetv2"
BASE_URL = (
    "https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
    "/resolve/c1861579a670fb6232258805b801cd4137cb7176"
)
FILES = {
    "config.json": "242939b8cc423d371f13a29f606e6cd4e880e89982ba30020742bc86fc438692",
    "preprocessor_config.json": "da177c827eb07a2cd6e3fa34e2351ab8ef668939d824d9c242b0cc7a1dfc740a",
    "pytorch_model.bin": "19fc22d6533c797c4a190a9f1cbbb2297ae62087d9958f2df65b0d9da4e4c917",
}


def ensure_model() -> Path:
    MODEL_DIR.mkdir(exist_ok=True)
    for filename, expected in FILES.items():
        target = MODEL_DIR / filename
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        with TemporaryDirectory(dir=MODEL_DIR) as temporary:
            candidate = Path(temporary) / filename
            with urlopen(f"{BASE_URL}/{filename}", timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"モデルファイルのSHA-256が一致しません。{filename}")
            candidate.write_bytes(payload)
            candidate.replace(target)
    return MODEL_DIR


if __name__ == "__main__":
    print(f"モデルを確認しました: {ensure_model()}")
