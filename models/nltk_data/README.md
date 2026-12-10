# NLTK データ（同梱）

Palmimo SDK 0.1.5 の日本語の声（piper-plus の多言語モデル `ja_JP-css10-6lang`）は、文中の英語を読むために
NLTK のデータを要求し、無ければ起動時（`robot.connect()`）に GitHub からダウンロードする。
会場のネットワークや Palmimo からそれが取れないと起動に失敗するので、SDK が固定しているのと同じファイルを同梱し、
`main.py` が `NLTK_DATA` でここを指す。

| ファイル | 元 | SHA-256（SDK の `_NLTK_RESOURCES` と同じ） | ライセンス |
|---|---|---|---|
| `taggers/averaged_perceptron_tagger.zip` | nltk/nltk_data@550b662 `packages/taggers/` | `e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9` | MIT License |
| `taggers/averaged_perceptron_tagger_eng.zip` | nltk/nltk_data@550b662 `packages/taggers/` | `6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b` | MIT License |
| `corpora/cmudict.zip` | nltk/nltk_data@550b662 `packages/corpora/` | `d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6` | CMU Pronouncing Dictionary（利用・再配布は自由。出典の明記を推奨: Carnegie Mellon University） |

ライセンスは nltk_data の `index.xml` の記載による。
