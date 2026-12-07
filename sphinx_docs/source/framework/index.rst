Framework・相互運用
====================

Gate / Annealing / 各 SDK との境界です。Qudas は SDK を置き換えず、Domain IR と変換・実行スタックで Hub になります。

読み方
------

- 変換だけ（QUBO など）: :doc:`../qudata/index` と :doc:`conversion`
- Gate / Annealing 実行スタック: :doc:`../gate/index` / :doc:`../annealing/index`
- SDK 切替の物語: :doc:`../guides/switch_sdk`
- 高レベル比較は Algorithm / Application 側の ``backend=`` を優先

ガイド: :doc:`../guides/switch_sdk` / :doc:`../guides/three_layer` / :doc:`../guides/api_examples`

.. toctree::
   :maxdepth: 2

   conversion
   ../gate/index
   ../annealing/index
   ../qudata/index
   ../core/index
   pennylane
