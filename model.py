"""PyTorch と Transformers によるサーバー内の画像分類。"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

from download_model import MODEL_DIR, ensure_model


TRAINING_DATASET = "New Plant Diseases Dataset（PlantVillageのKaggle版）"
MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
INFERENCE_METHOD = "Transformersで画像を前処理し、PyTorchでサーバーのCPU上で推論"


class Classifier:
    def __init__(self):
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_DIR, local_files_only=True, use_fast=False, trust_remote_code=False
        )
        self.model = AutoModelForImageClassification.from_pretrained(
            MODEL_DIR, local_files_only=True, trust_remote_code=False
        )
        self.model.eval()
        label_file = Path(__file__).with_name("labels_ja.json")
        self.labels_ja = json.loads(label_file.read_text(encoding="utf-8"))
        self.labels = self.model.config.id2label
        if set(self.labels) != set(range(len(self.labels_ja))):
            raise ValueError("モデルと日本語ラベルの番号が一致しません。")

    def predict(self, image: Image.Image) -> list[tuple[str, str, float]]:
        if max(image.size) > 32 * min(image.size):
            raise ValueError("画像の縦横比が大きすぎます。葉の周囲を切り取ってください。")
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            scores, indices = logits.softmax(dim=-1).topk(3)
        return [
            (self.labels_ja[index], self.labels[index], score)
            for index, score in zip(indices.tolist(), scores.tolist())
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="葉の画像を分類し、モデルと推論方法を表示します。")
    parser.add_argument("image", type=Path, help="葉の画像ファイル")
    args = parser.parse_args()

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    ensure_model()
    classifier = Classifier()
    print(f"学習データセット: {TRAINING_DATASET}")
    print(f"学習済みモデル: {MODEL_ID}")
    print(f"モデル構造: MobileNetV2 / {len(classifier.labels)}クラス")
    print(f"推論方法: {INFERENCE_METHOD}")
    print("推論処理: model.eval()、torch.no_grad()、model(**inputs)、softmax、Top-3")
    print("推論入力: 指定した葉画像1枚")
    for rank, (japanese, english, score) in enumerate(classifier.predict(image), start=1):
        print(f"{rank}. {japanese} / {english}: {score:.2%}")


if __name__ == "__main__":
    main()
