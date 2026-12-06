"""農作物の葉の画像を分類する Streamlit アプリ。"""

import hashlib
from urllib.error import URLError

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from download_model import ensure_model
from model import Classifier, INFERENCE_METHOD, MODEL_ID, TRAINING_DATASET

st.set_page_config(page_title="農作物の健康チェック", page_icon="🌿", layout="wide")


@st.cache_resource
def load_classifier() -> Classifier:
    ensure_model()
    return Classifier()


st.title("農作物の健康チェック")
st.write("農作物の葉の写真を1枚選ぶと、健全・病害などの候補を表示します。")

with st.sidebar:
    st.header("対応作物")
    st.write(
        "リンゴ、ブルーベリー、サクランボ、トウモロコシ、ブドウ、オレンジ、"
        "モモ、ピーマン、ジャガイモ、ラズベリー、ダイズ、カボチャ、イチゴ、トマト"
    )
    st.caption("PlantVillage MobileNetV2｜PyTorch・Transformers｜14作物・38クラス")

with st.expander("学習データセット・モデル・推論方法"):
    st.write(f"**学習データセット**　{TRAINING_DATASET}")
    st.write(f"**学習済みモデル**　{MODEL_ID}")
    st.write(f"**推論方法**　{INFERENCE_METHOD}")
    st.write("推論の入力はアップロードした画像1枚です。上位3候補を表示します。")

image_column, result_column = st.columns(2, gap="large")
with image_column:
    st.subheader("葉の写真")
    uploaded = st.file_uploader("画像を選択", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.caption("葉を1枚、明るい場所で中央に大きく写してください。")
        st.session_state.pop("prediction", None)
        st.stop()

    image_id = hashlib.sha256(uploaded.getbuffer()).hexdigest()
    if st.session_state.get("prediction", (None,))[0] != image_id:
        st.session_state.pop("prediction", None)

    try:
        with Image.open(uploaded) as original:
            if original.width * original.height > 25_000_000:
                st.error("画像は2,500万画素以下に縮小してください。")
                st.stop()
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("画像を読み込めませんでした。別の画像を選んでください。")
        st.stop()
    preview = image.copy()
    preview.thumbnail((850, 650))
    st.image(preview)
    analyze = st.button("葉を分析", type="primary")

with result_column:
    st.subheader("分類結果")
    if analyze:
        st.session_state.pop("prediction", None)
        try:
            with st.spinner("葉の画像を分析しています…"):
                predictions = load_classifier().predict(image)
            st.session_state.prediction = (image_id, predictions)
        except (URLError, OSError):
            st.error("モデルを準備できませんでした。時間をおいてもう一度お試しください。")
        except ValueError as error:
            st.error(str(error))
    result = st.session_state.get("prediction")
    if result:
        predictions = result[1]
        st.success(f"第一候補　{predictions[0][0]}")
        for japanese, english, score in predictions:
            st.progress(score, text=f"{japanese}　{score:.1%}")
            st.caption(english)
        st.caption(
            "スコアは38クラス内でのモデルの出力です。対象外の作物や、"
            "背景が複雑な圃場写真でも候補が出ます。現物の症状と合わせて確認してください。"
        )
    elif not analyze:
        st.caption("「葉を分析」を押すと、上位3候補が表示されます。")
