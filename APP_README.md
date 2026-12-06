# 農作物の健康チェック

葉の写真を1枚選ぶと、PlantVillage由来のデータで学習済みのMobileNetV2が
14作物・38クラスから上位3候補を日本語で表示します。

## 推論の流れ

1. `download_model.py` が公開モデルの固定リビジョンのファイルを取得し、SHA-256を検証して
   `plantvillage-mobilenetv2/` に保存します。
2. `model.py` が `AutoImageProcessor` と `AutoModelForImageClassification` を
   `local_files_only=True` で読み込み、`model.eval()` を実行します。
3. Pillowで開いた葉の画像を前処理し、`torch.no_grad()` 内で
   `model(**inputs)` を実行します。スコアから上位3クラスを選びます。

推論はStreamlitを実行するサーバーのCPU内で完結します。外部の推論APIや独自のAPIエンドポイントは使用しません。
初回起動後の最初の分析に限り、サーバーにモデルが未配置なら公開ファイルをHTTPSで取得します。
この取得リクエストに葉の画像や推論入力は含まれません。

## 起動

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python -m streamlit run app.py --server.address 127.0.0.1
```

依存関係とモデルを準備したあとは、ネットワークなしでローカル推論を実行できます。

## モデルの出典

[公開学習済みMobileNetV2](https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification)
を再利用しています。本プロジェクトでの追加学習は行っていません。
学習データと学習条件はモデルカードに記載されています。圃場での分類精度は未検証です。

## 画像1枚をコマンドで分類

```sh
python model.py leaf.jpg
```

元モデルの学習データセット、モデル名、推論方法、上位3候補を表示します。
`leaf.jpg` を手元の葉画像のパスに置き換えてください。
