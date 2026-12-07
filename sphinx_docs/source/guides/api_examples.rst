API 使用例の読み方
==================

クラスや関数の詳しい呼び出し例は、各 API ページの docstring（``Examples``）にあります。
Sphinx は autodoc 経由でそれを表示します。

書き方の方針
------------

- 短い実行可能例を docstring に置く（Qiskit に近いスタイル）
- コア依存だけで動く例を優先する
- optional SDK（Qiskit / PennyLane など）が必要な例は明示し、doctest では SKIP する場合がある
- 用途横断の説明は :doc:`index` 配下のガイド（短い見本＋期待出力）、呼び出し契約は API ページ
- クラス概要の例に加え、重要メソッド（``execute`` / ``solve`` / ``save`` / ``best`` /
  ``evaluate_metrics`` など）にも引数パターン付きの例を置く
- Result / Metrics / QuData / Conversion も同じ方針。Gate・Annealing Executor は
  最小例＋ Algorithm 誘導に留める
- ガイドと docstring に長い同一コードを二重メンテしない

関連
----

- :doc:`when_to_use`
- :doc:`install`
- :doc:`start_from_problem`
- :doc:`compare_algorithms`
- :doc:`build_pipeline`
- :doc:`save_pipeline`
- :doc:`switch_sdk`
- :doc:`roadmap_v04`
- :doc:`../application/index`
- :doc:`../algorithm/index`
- :doc:`../framework/index`
- :doc:`../result/index`
- :doc:`../result/compare_visualize`
