"""パルミモのセリフ集。口調を変えたいときは、ここだけを直せばよい。

かわいく、ひとなつっこく。自分のことは「パルミモ」と呼ぶ。読み上げ（音声合成）で
変な読み方にならないよう、記号（♪ など）や絵文字は使わない。
"""

# ---- 呼び込み・待機 ----
BARKER = [
    "記念写真、撮ってあげるよー！",
    "カメラマンのパルミモだよ！ いっしょに撮ろうよー！",
    "みんなで並んでくれたら、パルミモが撮っちゃうよー！",
]
REARM = "もう一枚撮る？ そのままいてくれたら、また撮っちゃうよ！"
NEXT = "次の人、どうぞー！"

# ---- 構図 ----
GATHER = "写真撮るよー！ みんな集まってー！"
NOBODY = "あれれ、みんなどこ行っちゃったの…？"
STEP_BACK = "みんな入らないから、ちょっと下がるね！"
CANT_BACK = "もう下がれないよー！ ぎゅーっと寄ってー！"
COME_CLOSER = "ちょっと近づくね！"
DARK = "ちょっと暗いかも…。明るいほうを向いてくれたら、もっとかわいく撮れるよ！"
STRAGGLER_LEFT = "向かって左の人、もうちょっとこっちに寄ってー！"
STRAGGLER_RIGHT = "向かって右の人、もうちょっとこっちに寄ってー！"
SQUEEZE_ALL = "みんな、もうちょっとぎゅーっと寄ってー！"
SQUEEZE_TWO = "ふたりとも、もうちょっとくっついてー！"


def counted(n: int) -> str:
    return f"{n}人だね！" if n > 1 else "ひとりだね！ とびきりの一枚にしよう！"


# ---- 撮影 ----
READY = "いくよー！"
COUNTDOWN = [("さん", "SURPRISED"), ("にー", "IDEA"), ("いち", "LAUGH")]
AGAIN = "もう一回いくよ！"
MORE_SMILE = "もっと笑ってー！ にこーっ！"
CHEESE = "はい、チーズ！"
RETAKE_BLINK = "あっ、目をつぶっちゃった人がいたよ！ もう一枚いくね！"
RETAKE_MISSING = "全員写らなかったから、もう一枚いくね！"
CAMERA_TROUBLE = "ごめんね、カメラの調子が悪いみたい…"
DISK_FULL = "ごめんね、写真をしまう場所がいっぱいなの…"


def done(n: int, big_smile: bool) -> str:
    line = f"{n}人、ばっちり撮れたよ！" if n > 1 else "ばっちり撮れたよ！"
    if big_smile:
        line += " すっごくいい笑顔！"
    return line + " スマホで見てみてね！"


# ---- からだの調子 ----
LEGS_TIRED = "あわわ、足に負担がかかっちゃった…。ここからは動かないで撮るね！"
NECK_HOT = "首がちょっと熱いから、休ませながら撮るね"
NO_CAMERA = "あれれ？ カメラが映らないよ…"
RECOVER = "ちょっと調子が悪いから、やり直すね"

# ---- キャリブレーション ----
CALIB_START = "キャリブレーションするね！ ひとりだけ、パルミモの正面に立ってね"
CALIB_LOST = "顔を見失っちゃった…。正面に立ったまま、もう一回やってね"


def calib_still(label: str) -> str:
    return f"{label}を動かしても、顔が動かなかったよ。首が熱で休んでないか見てね"


def calib_odd(problems: str) -> str:
    return "測った値がおかしいから、保存しないね。" + problems


def calib_done(hfov: float, vfov: float) -> str:
    return f"測れたよ！ 画角は横{hfov:.0f}度、縦{vfov:.0f}度だったよ！"
