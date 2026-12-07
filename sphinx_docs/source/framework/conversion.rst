Conversion Graph と意味保存
============================

いつ使うか
----------

形式間の変換経路を探し、lossless / approximate / unsupported を明示したまま変換したいとき。

流れ
----

1. ``check_conversion(source, target)`` で経路と保証レベルを確認する
2. 必要なら ``safe_convert`` / ``convert`` で実行する（近似・定数欠落は opt-in）
3. Gate ↔ Annealing の任意相互変換は unsupported

呼び出し例は ``qudas.exchange.check_conversion`` の docstring を正本とします。

要点
----

- 経路のどこかに近似変換があれば、全体を無損失とは報告しません
- 定数項ドロップなど意味が変わる変換は、既定で安全側に拒否できます
- Gate ↔ Annealing の任意相互変換は unsupported です

詳細はリポジトリ内 ``docs/guides/conversion-graph.md`` と
``docs/architecture/interoperability.md`` を参照してください。

関連実装: ``qudas.model.graph`` / ``qudas.exchange``

関連: :doc:`../guides/switch_sdk` / :doc:`../guides/api_examples`
