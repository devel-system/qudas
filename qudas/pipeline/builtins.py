"""シリアライズ可能な組み込み Step。

実行時は入力 X または context['problem'] から問題インスタンスを受け取る。
任意のユーザー定義 Python オブジェクトは保存しない。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from qudas.core.contract import (
    StepIOContract,
    make_experiment_result_contract,
    make_problem_input_contract,
)
from qudas.pipeline.artifacts import ArtifactBase
from qudas.pipeline.base import QdBaseStep, OptimizerStep
from qudas.pipeline.registry import register_builtin
from qudas.result.common import QdExperimentResult


def _unwrap_problem_candidate(X: Any, step: QdBaseStep) -> Any:
    candidate = X.data if isinstance(X, ArtifactBase) else X
    if candidate is not None:
        return candidate
    return _problem_from_context(step)


def _problem_from_context(step: QdBaseStep):
    ctx = step.get_context() if hasattr(step, "get_context") else {}
    problem = None
    if isinstance(ctx, dict):
        problem = ctx.get("problem")
        params = ctx.get("params") or {}
        if problem is None:
            problem = params.get("problem")
    if problem is None and hasattr(step, "global_params"):
        problem = (step.global_params or {}).get("problem")
    if problem is None:
        raise RuntimeError(
            "Built-in algorithm steps require context['problem'] "
            "(or params['problem']) to be set before run"
        )
    return problem


@register_builtin("qudas.algorithm.classical_exact")
class ClassicalExactStep(OptimizerStep):
    _contract = make_problem_input_contract(
        ["maxcut", "knapsack", "tsp", "binary_optimization"],
        required_attrs=("evaluate", "classical_brute_force"),
    )
    _output_contract = make_experiment_result_contract()
    io_contract = StepIOContract(
        input_contract=_contract,
        output_contract=_output_contract,
    )

    def __init__(self, **params: Any) -> None:
        super().__init__()
        self.params = dict(params)

    def optimize(self, X=None, y=None):
        from qudas.algorithm.runners import run_classical_exact

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if candidate is None:
            problem = _problem_from_context(self)
        elif hasattr(candidate, "classical_brute_force"):
            problem = candidate
        else:
            # 既存互換: X がダミー値で context['problem'] が設定されている場合はそちらを優先
            try:
                problem = _problem_from_context(self)
            except RuntimeError:
                self._contract.assert_valid(
                    candidate, context="qudas.algorithm.classical_exact"
                )
                problem = candidate
        self._contract.assert_valid(problem, context="qudas.algorithm.classical_exact")
        return run_classical_exact(problem, self.params)


@register_builtin("qudas.algorithm.annealing_dimod")
class AnnealingDimodStep(OptimizerStep):
    _contract = make_problem_input_contract(
        ["maxcut", "knapsack", "tsp", "binary_optimization"],
        required_attrs=("evaluate", "to_model", "reevaluate"),
    )
    _output_contract = make_experiment_result_contract()
    io_contract = StepIOContract(
        input_contract=_contract,
        output_contract=_output_contract,
    )

    def __init__(self, **params: Any) -> None:
        super().__init__()
        self.params = dict(params)

    def optimize(self, X=None, y=None):
        from qudas.algorithm.runners import run_annealing_dimod

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if candidate is None:
            problem = _problem_from_context(self)
        elif hasattr(candidate, "to_model"):
            problem = candidate
        else:
            try:
                problem = _problem_from_context(self)
            except RuntimeError:
                self._contract.assert_valid(
                    candidate, context="qudas.algorithm.annealing_dimod"
                )
                problem = candidate
        self._contract.assert_valid(problem, context="qudas.algorithm.annealing_dimod")
        return run_annealing_dimod(problem, self.params)


@register_builtin("qudas.algorithm.qaoa_qiskit")
class QaoaQiskitStep(OptimizerStep):
    _contract = make_problem_input_contract(
        ["maxcut"],
        required_attrs=("evaluate", "nodes", "edges", "cut_value"),
        semantics={"bit_order": "little_endian"},
    )
    _output_contract = make_experiment_result_contract()
    io_contract = StepIOContract(
        input_contract=_contract,
        output_contract=_output_contract,
    )

    def __init__(self, **params: Any) -> None:
        super().__init__()
        self.params = dict(params)

    def optimize(self, X=None, y=None):
        from qudas.algorithm.runners import run_qaoa_qiskit

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if candidate is None:
            problem = _problem_from_context(self)
        elif getattr(candidate, "problem_id", None) == "maxcut":
            problem = candidate
        else:
            try:
                problem = _problem_from_context(self)
            except RuntimeError:
                self._contract.assert_valid(
                    candidate, context="qudas.algorithm.qaoa_qiskit"
                )
                problem = candidate
        self._contract.assert_valid(problem, context="qudas.algorithm.qaoa_qiskit")
        return run_qaoa_qiskit(problem, self.params)


@register_builtin("qudas.algorithm.runner")
class RegisteredAlgorithmStep(OptimizerStep):
    """登録済み `algorithm_id` をディスパッチするシリアライズ可能 Step。"""

    def __init__(
        self,
        algorithm_id: str,
        algorithm_params: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        super().__init__()
        if not algorithm_id or not isinstance(algorithm_id, str):
            raise ValueError("algorithm_id must be a non-empty str")
        self.algorithm_id = algorithm_id
        merged = dict(algorithm_params or {})
        merged.update(extra)
        self.algorithm_params = merged

    @classmethod
    def resolve_io_contract(
        cls, params: Optional[Dict[str, Any]] = None
    ) -> Optional[StepIOContract]:
        if not params:
            return None
        alg_id = params.get("algorithm_id")
        if not alg_id:
            return None
        from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY

        if alg_id in ALGORITHM_CLASS_REGISTRY:
            alg_cls = ALGORITHM_CLASS_REGISTRY[alg_id]
            return alg_cls().io_contract
        from qudas.algorithm.registry import ALGORITHM_REGISTRY

        if alg_id in ALGORITHM_REGISTRY:
            spec = ALGORITHM_REGISTRY[alg_id]
            in_c = (
                make_problem_input_contract(spec.supported_problems)
                if spec.supported_problems
                else make_problem_input_contract([])
            )
            return StepIOContract(
                input_contract=in_c,
                output_contract=make_experiment_result_contract(),
            )
        return None

    @property
    def io_contract(self) -> Optional[StepIOContract]:
        return self.resolve_io_contract({"algorithm_id": self.algorithm_id})

    def optimize(self, X=None, y=None) -> QdExperimentResult:
        from qudas.algorithm.package import AlgorithmPackage
        from qudas.algorithm.registry import get_algorithm
        from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY

        problem = _unwrap_problem_candidate(X, self)
        if self.algorithm_id in ALGORITHM_CLASS_REGISTRY:
            alg_cls = ALGORITHM_CLASS_REGISTRY[self.algorithm_id]
            alg = alg_cls(**self.algorithm_params)
            return alg.run(problem)
        spec = get_algorithm(self.algorithm_id)
        pkg = AlgorithmPackage.from_spec(spec, parameters=self.algorithm_params)
        return pkg.run(problem)


@register_builtin("qudas.passthrough")
class PassthroughStep(QdBaseStep):
    """テスト用: 入力をそのまま返す。"""

    def __init__(self, **params: Any) -> None:
        super().__init__()
        self.params = dict(params)

    def fit(self, X=None, y=None):
        return self

    def transform(self, X):
        return X

    def optimize(self, X=None, y=None):
        return X
