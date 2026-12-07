独自 Algorithm / Application を足す
====================================

目的
----

既存の 3 階層 Contract・Catalog・Pipeline 保存を共有したまま、独自成分を追加します。

独自 Algorithm
--------------

``QdAlgorithm`` を継承し、パラメータ検証と ``execute`` を定義して登録します。

.. code-block:: python

   from typing import Any, Dict

   from qudas.algorithms import QdAlgorithm, register_custom_algorithm
   from qudas.problem import MaxCutProblem
   from qudas.result import QdExperimentResult, TimingBreakdown

   @register_custom_algorithm
   class AlternatingCut(QdAlgorithm):
       algorithm_id = "custom.guide_alternating_cut"
       name = "Alternating Cut"
       compatible_problems = ("maxcut",)

       def __init__(self, start_bit: int = 0) -> None:
           super().__init__(start_bit=start_bit)

       @classmethod
       def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
           super().validate_parameters(params)
           if params.get("start_bit", 0) not in (0, 1):
               raise ValueError("start_bit must be 0 or 1")
           return {"start_bit": params.get("start_bit", 0)}

       def execute(self, problem: MaxCutProblem) -> QdExperimentResult:
           b = self._parameters["start_bit"]
           sol = {
               f"x{n}": (b if i % 2 == 0 else 1 - b)
               for i, n in enumerate(problem.nodes)
           }
           obj = problem.evaluate(sol)
           return QdExperimentResult(
               solution=sol,
               objective_value=obj,
               problem_objective=obj,
               feasibility=True,
               timing=TimingBreakdown(total_s=0.0),
               backend="classical",
               algorithm=self.algorithm_id,
               parameters=self.get_parameters(),
               sense=problem.sense,
               provenance={"problem_id": problem.problem_id},
           )

独自 Application
----------------

``ApplicationAdapter`` を継承し、入力スキーマ・Problem 変換・出力組み立てを定義します。
詳細は :doc:`../application/index` と ``ApplicationAdapter`` の docstring を参照してください。

関連: :doc:`../algorithm/index`
