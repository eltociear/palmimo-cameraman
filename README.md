# 📸 カメラマン Palmimo

Palmimo が集合写真のカメラマンになる [Palmimo Portal](https://github.com/Jizai-inc/palmimo-app-template) 用アプリです。

1. **呼び込み**: 誰もいないときは、見回しながら「記念写真いかがですかー！」と手を振ります
2. **見渡す**: 人が 1.5 秒以上映り続けたら、首を左右に振ってグループ全体を見渡し、人数と広がりを数えます。画面の端で見切れた人も取りこぼしません
3. **構図合わせ**: 全員が入るまで後ろに下がり、首（足りなければ体ごと）で真ん中に合わせます。端の 1 人が離れていれば「向かって左の方」、全員がばらけていれば「みなさん、ぎゅっと」と声をかけます
4. **撮影**: 表情を変えながら「さん、にー、いち」とカウントダウンし、全員が笑って目を開けるのを待ちます。「はい、チーズ！」と言っている間も撮り続け、**全員写っている → 誰も目をつぶっていない → 笑顔 → ブレていない** の順で一番良い 1 枚を選びます
5. **撮り直し**: 目をつぶった人や写らなかった人がいれば「もう一枚！」と撮り直します
6. **片付け**: 写真をギャラリーに出して拍手し、回った向きと下がった距離を元に戻します。撮った組がいなくなるまで次の撮影は始めません

## 写真の見方

同じ Wi-Fi のスマホで、Portal のアプリ画面のリンク（`http://<PalmimoのIP>:8080/`）を開きます。

- 最新の 1 枚が大きく出て、新しい写真は自動で足されます（ページの再読み込みはしないので、拡大して見ている途中でも戻されません）
- ページ右上の **QR コード** を見せれば、ほかの人もそのまま開けます
- 長押し（PC は右クリック）か「保存」で写真を保存できます

## はじめに 1 回：キャリブレーション

カメラの画角や、首・体を回したときに視野がどちらへ動くかは、実機ごとに測ります。

1. Portal のパラメーター `mode` を **calibrate** にして起動します
2. 1 人が Palmimo の正面に立ちます。Palmimo が首を上下左右に振り、体を少し回して測ります
3. 「測れました！ 画角は横○度…」と言ったら完了です。`mode` を **run** に戻して起動します

測っていなくても推測値で動きますが、構図合わせが行き過ぎたり、逆に回ったりすることがあります。
結果は `~/.local/share/<アプリID>/calibration.json` に保存されます。

## パラメーター

| 名前 | 既定 | 意味 |
|---|---|---|
| `mode` | run | run = 撮影、calibrate = キャリブレーション |
| `max_back_steps` | 3 | 後ろへ下がる最大回数（1 回約 1 秒）。**机から落ちない回数にしてください** |
| `min_people` | 1 | この人数以上で撮影を始める |
| `smile_threshold` | 0.5 | 笑っているのにシャッターが切れなければ下げる |
| `smile_timeout` | 8 | 笑顔を待つ最大秒数 |
| `max_retakes` | 1 | 目つぶりや見切れで撮り直す最大回数 |
| `barker_interval` | 40 | 呼び込みの間隔（秒）。0 で呼び込まない |
| `resolution` | full | full = 2592x1944。動きが重いときは half |
| `stamp` | オン | 写真の右下に日付を入れる |

## ファイル

| ファイル | 役割 |
|---|---|
| `palmimo.toml` | Portal 用のマニフェスト |
| `main.py` | 起動、モードの切り替え、片付け |
| `cameraman.py` | ふるまい（呼び込み、見渡し、構図合わせ、撮影、キャリブレーション） |
| `vision.py` | 顔検出（OpenCV YuNet）と、笑顔・目つぶり（MediaPipe FaceLandmarker の blendshapes） |
| `photo.py` | 写真の採点（人数・目つぶり・笑顔・ブレ）と保存 |
| `feed.py` | 動き終わった後のフレームだけを返すカメラのラッパー |
| `gallery.py` | 写真一覧の配信（QR コード付き、読み取り専用） |
| `calibration.py` | キャリブレーション値の読み書き |
| `models/` | 2 つのモデル。会場のネットにつながらなくても動くように同梱しています |
| `tests/` | ロボットとカメラを模した世界でふるまいを確かめるテスト |

## 開発

```bash
uv sync
uv run pytest            # ふるまい・採点・ギャラリー・マニフェストのテスト（モデルもハードも不要）
uv run python main.py --local   # Mac の Web カメラで顔検出と流れを確認（ロボットは動かない）
```

CI では、テストに加えて、Palmimo（Raspberry Pi 5, aarch64, Python 3.13）に依存パッケージがソースからのビルドなしで入るかも確かめています。

## 注意

- 写真は同じ LAN の誰でも見られます（認証なし）。イベントが終わったら `~/.local/share/<アプリID>/photos/` を消してください
- 動かす前に Palmimo DevKit の[安全上の注意](https://github.com/Jizai-inc/palmimo-devkit#-safety)を読んでください。特に、後ろに下がるので机の端に注意してください

## ライセンスとモデル

- `models/face_detection_yunet_2023mar.onnx`: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)（MIT）
- `models/face_landmarker.task`: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)（Apache-2.0）
