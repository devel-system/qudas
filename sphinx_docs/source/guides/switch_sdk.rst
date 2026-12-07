SDK を切り替える
================

目的
----

Application Input を保ったまま、Gate 系 Algorithm の ``backend=`` だけを切り替えます。

考え方
------

- 高レベル ``solve``: ``app.solve(backend="pennylane", ...)`` のように kwargs で渡す
- または Algorithm インスタンスを明示: ``app.solve(AmplitudeAmplification(backend=...))``
- Adapter ``execute``: ``adapter.execute(app_input, "qaoa.qiskit", backend="pennylane")``

詳細な呼び出し例は各 Application / Algorithm の docstring を正本とします。

境界
----

- Gate ↔ Annealing の任意変換は unsupported です
- 未導入の SDK を指定した場合は、曖昧に成功せず明示エラーになります
- 移植が容易であることと、有限ショット最適化の数値一致は別問題です

形式変換だけなら ``qudas.exchange.check_conversion`` /
:doc:`../framework/conversion` と :doc:`../qudata/index` を参照してください。

関連: :doc:`../framework/index` / :doc:`../algorithm/gate` / :doc:`api_examples`
