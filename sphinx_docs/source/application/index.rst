Application
===========

業務データから始め、SDK 非依存の Application Output を返す層です。
内部では共通の Problem / Algorithm / Pipeline を再利用します。

ガイド: :doc:`../guides/start_from_problem` / :doc:`../guides/catalog`

代表例（MaxCut）
----------------

.. code-block:: python

   from qudas.application import MaxCutNetworkPartitionAdapter

   out = MaxCutNetworkPartitionAdapter().execute(
       {
           "nodes": ["a", "b", "c"],
           "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}, {"u": "c", "v": "a"}],
       },
       "classical.exact",
   )
   print(out["cut_value"], out["groups"])

実行結果の例::

   2.0 {'group_a': ['b', 'c'], 'group_b': ['a']}

各ページの autodoc ``Examples`` にも、存在確認の ``True`` ではなく実値を載せています。

.. toctree::
   :maxdepth: 1

   combinatorial
   probability
   kernel
   vqe
   fmqa
   boolean
   catalog
