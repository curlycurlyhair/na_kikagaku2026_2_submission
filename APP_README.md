# 農作物の健康チェック

葉の写真を1枚アップロードすると、PlantVillage由来のデータで学習した
MobileNetV2が14作物・38クラスの中から上位3候補を表示します。
推論はアプリを動かしているPCのCPUで行います。

## 起動方法

プロジェクトフォルダをターミナルで開き、次のコマンドを実行します。
Python 3.10〜3.13を想定し、Apple Silicon MacのPython 3.10で確認しています。
初回は依存関係とモデルの取得にインターネット接続が必要です。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python -m streamlit run app.py --server.address 127.0.0.1
```

Windows PowerShellでは、最初の2行を
`py -m venv .venv` と `.\.venv\Scripts\Activate.ps1` に置き換えます。
起動後は [http://localhost:8501](http://localhost:8501) を開いてください。
停止はターミナルで Ctrl+C です。

## ファイル構成

| ファイル | 役割 |
| --- | --- |
| `requirements.txt` | Pythonパッケージとバージョン |
| `.streamlit/config.toml` | 画像サイズ上限、画面テーマ |
| `app.py` | 写真のアップロード、プレビュー、分類結果 |
| `model.py` | 画像の前処理、ONNX推論、上位3候補 |
| `download_model.py` | 固定リビジョンからモデル取得とSHA-256検証 |
| `config.json` | モデル構成と出力インデックスに対応する英語クラス名 |
| `preprocessor_config.json` | 短辺リサイズ、中央クロップ、正規化の設定 |
| `labels_ja.json` | 出力インデックス順の日本語表示名 |

`model.onnx` はモデル取得時に保存されます。
添付の講義資料からは、仮想環境、モデルを保存して読み込む構成、
Streamlitで入力から結果を表示する流れを参照しました。

## モデルと利用範囲

[元モデル](https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification)は、
PlantVillageのKaggle版で追加学習されたMobileNetV2です。
アプリは[ONNX変換版](https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX/tree/95110a1ffcc188d1b5a36524d52e303e40c2403d)を使用します。
モデルの利用条件は元モデルの配布ページを参照してください。

スコアは既知クラス内でのモデル出力です。対象外の症状や作物の判定、病害の確定、圃場での精度評価には対応していません。
葉を画像の中央に大きく収めると、前処理で葉の主要部分が残りやすくなります。

## 学習と推論の実装範囲

本プロジェクトは公開学習済みモデルを再利用しています。追加学習は実施していないため、
本プロジェクトで学習に使用したスクリプトやノートブックはありません。
元モデルの学習データとハイパーパラメータは上記のモデルカードに記載されています。
このアプリでは、公開済みの重みを取得し、`model.py` の画像前処理と
ONNX Runtimeによる推論をStreamlitの実行環境内で行います。
写真の分類には外部の推論APIを使用しません。

## Streamlit Community Cloudへのデプロイ

1. このフォルダのソース一式をGitHubリポジトリのルートに配置します。
   `.streamlit/config.toml` とルートのJSONも含めてください。
2. [Streamlit Community Cloud](https://share.streamlit.io/) の「Create app」で
   対象リポジトリとブランチを指定します。エントリーポイントは `app.py`、
   Advanced settingsのPythonは `3.12` を指定します。
3. デプロイ後、発行されたURLにログアウト状態でアクセスします。
   葉の画像をアップロードして「葉を分析」を押し、上位3候補が表示されることを確認します。
   初回の分析ではサーバーがモデルを取得します。
