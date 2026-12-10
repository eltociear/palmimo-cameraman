# 📸 カメラマン Palmimo

Palmimo が集合写真のカメラマンになる [Palmimo Portal](https://github.com/Jizai-inc/palmimo-app-template) 用アプリです。

1. **待機**: カメラに人が映るのを待ちます
2. **見渡す**: 首を左右に振ってグループ全体の広がりを測ります。見切れている人を取りこぼさないためです
3. **構図合わせ**: 全員が入るまで後ろに下がり、首で真ん中に合わせます。離れている人には「向かって左の方、寄ってください」と声をかけます
4. **撮影**: 「さん、にー、いち」に合わせて表情を変えながらカウントダウンし、全員が笑ったら（笑わなければ時間切れで）シャッターを切ります。3 枚連写して、一番笑顔の 1 枚を残します
5. **片付け**: 写真をギャラリーに出して拍手し、下がった分だけ前に戻ります

写真は同じ Wi-Fi のスマホから `http://<Palmimo>:8080/` で見られます。Portal のアプリ画面のリンクからも開けます。

## ファイル

| ファイル | 役割 |
|---|---|
| `palmimo.toml` | Portal 用のマニフェスト（パラメーターとデバイス） |
| `main.py` | 待機、見渡し、構図合わせ、撮影の流れ |
| `vision.py` | 顔検出（OpenCV YuNet）と笑顔度（MediaPipe FaceLandmarker の blendshapes） |
| `gallery.py` | 写真一覧を配信する、読み取り専用の Web サーバー |
| `models/` | 上の 2 つのモデル。会場のネットにつながらなくても動くように同梱しています |

## 手元で試す

```bash
uv sync
uv run python main.py --local      # Mac の Web カメラで顔検出と流れを確認（ロボットは動かない）
```

## 実機で最初に確かめること

- **画角**: `main.py` の `HFOV_DEG` と `VFOV_DEG` は仮の値です。1 枚撮って合わせると、首の振り方が正確になります
- **後ろに下がれる距離**: パラメーター `max_back_steps`（1 回約 1 秒）を、**机の端から落ちない回数**にしてください
- **笑顔の判定**: 笑っているのにシャッターが切れないときは `smile_threshold` を下げます

## 注意

- 写真は同じ LAN の誰でも見られます（認証なし）。イベントが終わったら `~/.local/share/<アプリID>/photos/` を消してください
- 動かす前に Palmimo DevKit の[安全上の注意](https://github.com/Jizai-inc/palmimo-devkit#-safety)を読んでください

## ライセンスとモデル

- `models/face_detection_yunet_2023mar.onnx`: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)（MIT）
- `models/face_landmarker.task`: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)（Apache-2.0）
