# Legacy examples（本線外）

ここは **3 階層 Application 本線より前の書き方** や旧 API 寄りのデモです。  
学習・オンボーディングには使いません。現行の入口は次を優先してください。

- 使い方: Sphinx `guides/`
- 実行サンプルの地図: [`../README.md`](../README.md)
- 本線: [`../maxcut_application.py`](../maxcut_application.py) / [`../showcase/`](../showcase/)

| パス | 内容 |
|------|------|
| [`maxcut_compare.py`](maxcut_compare.py) | 文字列 ID / `AlgorithmPackage` 寄りの最小比較 |
| [`fmqa/`](fmqa/) | Pipeline 時代の FMQA 長めデモ |
| [`vqe/`](vqe/) | 自前 Step + Artifact 変換の VQE デモ |
| [`qsvm-gate/`](qsvm-gate/) | ゲート上のカーネル SVM 実験ノート |

現行の FMQA / VQE / QuantumKernel は Sphinx Application 章と `../showcase/` を参照してください。
