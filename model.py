"""PlantVillage MobileNetV2 の画像前処理と ONNX 推論。"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent


class Classifier:
    def __init__(self):
        self.preprocessor = json.loads(
            (MODEL_DIR / "preprocessor_config.json").read_text(encoding="utf-8")
        )
        config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        self.labels = config["id2label"]
        self.labels_ja = json.loads((MODEL_DIR / "labels_ja.json").read_text(encoding="utf-8"))
        if len(self.labels_ja) != len(self.labels):
            raise ValueError("モデルと日本語ラベルの件数が一致しません。")

        self.session = ort.InferenceSession(
            str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image: Image.Image) -> np.ndarray:
        config = self.preprocessor
        short_edge = config["size"]["shortest_edge"]
        width, height = image.size
        short_side = min(width, height)
        width = width * short_edge // short_side
        height = height * short_edge // short_side
        if max(width, height) > 8192:
            raise ValueError("画像の縦横比が大きすぎます。葉の周囲を切り取ってください。")
        resized = image.convert("RGB").resize(
            (width, height), Image.Resampling(config["resample"])
        )

        crop_width = config["crop_size"]["width"]
        crop_height = config["crop_size"]["height"]
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        cropped = resized.crop((left, top, left + crop_width, top + crop_height))
        pixels = np.asarray(cropped, dtype=np.float32) * config["rescale_factor"]
        mean = np.asarray(config["image_mean"], dtype=np.float32)
        std = np.asarray(config["image_std"], dtype=np.float32)
        return np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1)[None])

    def predict(self, image: Image.Image) -> list[tuple[str, str, float]]:
        logits = self.session.run(None, {self.input_name: self.preprocess(image)})[0][0]
        if logits.shape != (len(self.labels),) or not np.isfinite(logits).all():
            raise ValueError("モデルの出力を読み取れませんでした。")
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        indices = np.argsort(probabilities)[-3:][::-1]
        return [
            (self.labels_ja[index], self.labels[str(index)], float(probabilities[index]))
            for index in indices
        ]
