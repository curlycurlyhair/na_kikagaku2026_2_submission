"""PyTorch と Transformers によるサーバー内の画像分類。"""

import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from download_model import MODEL_DIR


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
