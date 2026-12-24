独自 Algorithm / Application を足す
====================================

目的
----

既存の 3 階層 Contract・Catalog・Pipeline 保存を共有したまま、独自成分を追加します。
定義だけでなく、登録後に ``solve`` / ``execute`` で使うところまでがポイントです。

独自 Algorithm
--------------

``QdAlgorithm`` を継承し、パラメータ検証と ``execute`` を定義して登録します。

.. code-block:: python

   from typing import Any, Dict

   from qudas.algorithms import QdAlgorithm, register_custom_algorithm
   from qudas.api import solve, catalog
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

   problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])
   result = solve(problem, "custom.guide_alternating_cut")
   print(result.status, result.problem_objective, result.algorithm)
   print(
       any(
           a["algorithm_id"] == "custom.guide_alternating_cut"
           for a in catalog()["algorithm_catalog"]
       )
   )

実行結果の例::

   ok 2.0 custom.guide_alternating_cut
   True

クラスインスタンスを渡す ``solve(problem, AlternatingCut(start_bit=1))`` や、
``compare_experiments`` への混在もできます。

独自 Application
----------------

``ApplicationAdapter`` を継承し、入力スキーマ・Problem 変換・出力組み立てを定義します。

.. code-block:: python

   from qudas.algorithms import ClassicalExact
   from qudas.application import (
       ApplicationAdapter,
       list_application_adapters,
       register_application_adapter,
   )
   from qudas.problem import KnapsackProblem

   @register_application_adapter("custom.knapsack.budget_guide")
   class BudgetAdapter(ApplicationAdapter):
       problem_id = "knapsack"
       schema_version = "1.0.0"

       @property
       def input_schema(self):
           return {
               "type": "object",
               "required": ["items", "budget"],
               "properties": {
                   "items": {"type": "array", "minItems": 1},
                   "budget": {"type": "integer", "minimum": 1},
               },
           }

       @property
       def output_schema(self):
           return {
               "type": "object",
               "required": ["selected_items", "total_value", "feasible"],
               "properties": {
                   "selected_items": {"type": "array"},
                   "total_value": {"type": "number"},
                   "feasible": {"type": "boolean"},
               },
           }

       def _build_problem(self, app_input):
           values = [int(i["value"]) for i in app_input["items"]]
           weights = [int(i["cost"]) for i in app_input["items"]]
           return KnapsackProblem(
               values=values,
               weights=weights,
               capacity=int(app_input["budget"]),
           )

       def _build_output(self, result, problem, *, app_input=None):
           reeval = problem.reevaluate(result.solution)
           selected = reeval["solution"].get("selected_items", [])
           names = [app_input["items"][idx]["name"] for idx in selected]
           return {
               "selected_items": names,
               "total_value": float(reeval["objective"]),
               "feasible": bool(reeval["feasible"]),
           }

   out = BudgetAdapter().execute(
       {
           "items": [
               {"name": "A", "value": 10, "cost": 2},
               {"name": "B", "value": 15, "cost": 3},
               {"name": "C", "value": 20, "cost": 4},
           ],
           "budget": 5,
       },
       ClassicalExact(),
   )
   print(out)
   print(
       any(
           a["adapter_id"] == "custom.knapsack.budget_guide"
           for a in list_application_adapters()
       )
   )

実行結果の例::

   {'selected_items': ['A', 'B'], 'total_value': 25.0, 'feasible': True}
   True

詳細な Contract / Pipeline 保存は :doc:`../application/index` と
``ApplicationAdapter`` の docstring を参照してください。

関連: :doc:`../algorithm/index` / :doc:`catalog` / :doc:`api_examples`
