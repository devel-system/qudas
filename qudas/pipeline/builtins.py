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
    _general_contract = make_problem_input_contract(
        ["maxcut", "knapsack", "tsp", "binary_optimization"],
        required_attrs=("evaluate", "to_model", "reevaluate"),
        semantics={"bit_order": "little_endian"},
    )
    _output_contract = make_experiment_result_contract()

    def __init__(self, **params: Any) -> None:
        super().__init__()
        self.params = dict(params)

    @classmethod
    def resolve_io_contract(
        cls, params: Optional[Dict[str, Any]] = None
    ) -> Optional[StepIOContract]:
        scope = str((params or {}).get("problem_scope", "maxcut")).lower()
        in_c = cls._general_contract if scope == "general_qubo" else cls._contract
        return StepIOContract(
            input_contract=in_c,
            output_contract=cls._output_contract,
        )

    @property
    def io_contract(self) -> StepIOContract:
        return self.resolve_io_contract(self.params)  # type: ignore[return-value]

    def optimize(self, X=None, y=None):
        from qudas.algorithm.runners import run_qaoa_qiskit

        scope = str(self.params.get("problem_scope", "maxcut")).lower()
        active_contract = (
            self._general_contract if scope == "general_qubo" else self._contract
        )
        allowed_ids = (
            ("maxcut", "knapsack", "tsp", "binary_optimization")
            if scope == "general_qubo"
            else ("maxcut",)
        )

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if candidate is None:
            problem = _problem_from_context(self)
        elif getattr(candidate, "problem_id", None) in allowed_ids:
            problem = candidate
        else:
            try:
                problem = _problem_from_context(self)
            except RuntimeError:
                active_contract.assert_valid(
                    candidate, context="qudas.algorithm.qaoa_qiskit"
                )
                problem = candidate
        active_contract.assert_valid(problem, context="qudas.algorithm.qaoa_qiskit")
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
            alg_params = dict(params.get("algorithm_params") or {})
            try:
                return alg_cls(**alg_params).io_contract
            except Exception:  # noqa: BLE001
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
        return self.resolve_io_contract(
            {
                "algorithm_id": self.algorithm_id,
                "algorithm_params": self.algorithm_params,
            }
        )

    def optimize(self, X=None, y=None) -> QdExperimentResult:
        from qudas.algorithm.package import AlgorithmPackage
        from qudas.algorithm.registry import get_algorithm
        from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY

        problem = _unwrap_problem_candidate(X, self)
        io_c = self.io_contract
        if io_c is not None:
            io_c.assert_valid_input(
                problem, context=f"step:RegisteredAlgorithmStep({self.algorithm_id})"
            )
        if self.algorithm_id in ALGORITHM_CLASS_REGISTRY:
            alg_cls = ALGORITHM_CLASS_REGISTRY[self.algorithm_id]
            alg = alg_cls(**self.algorithm_params)
            res = alg.run(problem)
        else:
            spec = get_algorithm(self.algorithm_id)
            pkg = AlgorithmPackage.from_spec(spec, parameters=self.algorithm_params)
            res = pkg.run(problem)
        if io_c is not None:
            io_c.assert_valid_output(
                res, context=f"step:RegisteredAlgorithmStep({self.algorithm_id})"
            )
        return res


@register_builtin("qudas.application.encode")
class ApplicationEncodeStep(OptimizerStep):
    """Application Input を Problem へ変換する型付き組み込み Step。"""

    def __init__(
        self,
        adapter_id: str,
        app_input: Optional[Dict[str, Any]] = None,
        adapter_params: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        super().__init__()
        if not adapter_id or not isinstance(adapter_id, str):
            raise ValueError("adapter_id must be a non-empty str")
        self.adapter_id = adapter_id
        self.app_input = app_input
        self.adapter_params = dict(adapter_params or {})
        self.extra = dict(extra)

    @classmethod
    def resolve_io_contract(
        cls, params: Optional[Dict[str, Any]] = None
    ) -> Optional[StepIOContract]:
        if not params or not params.get("adapter_id"):
            return None
        from qudas.application import get_application_adapter

        try:
            adapter = get_application_adapter(
                str(params["adapter_id"]),
                **dict(params.get("adapter_params") or {}),
            )
        except KeyError:
            return None
        return adapter.encode_io_contract

    @property
    def io_contract(self) -> Optional[StepIOContract]:
        return self.resolve_io_contract(
            {"adapter_id": self.adapter_id, "adapter_params": self.adapter_params}
        )

    def optimize(self, X=None, y=None):
        from qudas.application import get_application_adapter

        adapter = get_application_adapter(self.adapter_id, **self.adapter_params)
        ctx = self.get_context() if hasattr(self, "get_context") else {}
        if not isinstance(ctx, dict):
            ctx = getattr(self, "global_params", None)
            if not isinstance(ctx, dict):
                ctx = {}

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if candidate is None:
            params_dict = (
                ctx.get("params") if isinstance(ctx.get("params"), dict) else {}
            )
            candidate = (
                self.app_input
                if self.app_input is not None
                else (
                    ctx.get("application_input") or params_dict.get("application_input")
                )
            )
        problem = adapter.to_problem(candidate)
        app_state = ctx.setdefault("application_state", {})
        state_entry = {
            "app_input": candidate,
            "problem": problem,
        }
        app_state[self.adapter_id] = state_entry
        ctx["problem"] = problem
        if isinstance(ctx.get("params"), dict):
            ctx["params"].setdefault("application_state", {})[
                self.adapter_id
            ] = state_entry
            ctx["params"]["problem"] = problem
        return problem


@register_builtin("qudas.application.decode")
class ApplicationDecodeStep(OptimizerStep):
    """`QdExperimentResult` を Application Output へ復元する型付き組み込み Step。"""

    def __init__(
        self,
        adapter_id: str,
        app_input: Optional[Dict[str, Any]] = None,
        adapter_params: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        super().__init__()
        if not adapter_id or not isinstance(adapter_id, str):
            raise ValueError("adapter_id must be a non-empty str")
        self.adapter_id = adapter_id
        self.app_input = app_input
        self.adapter_params = dict(adapter_params or {})
        self.extra = dict(extra)

    @classmethod
    def resolve_io_contract(
        cls, params: Optional[Dict[str, Any]] = None
    ) -> Optional[StepIOContract]:
        if not params or not params.get("adapter_id"):
            return None
        from qudas.application import get_application_adapter

        try:
            adapter = get_application_adapter(
                str(params["adapter_id"]),
                **dict(params.get("adapter_params") or {}),
            )
        except KeyError:
            return None
        return adapter.decode_io_contract

    @property
    def io_contract(self) -> Optional[StepIOContract]:
        return self.resolve_io_contract(
            {"adapter_id": self.adapter_id, "adapter_params": self.adapter_params}
        )

    def optimize(self, X=None, y=None):
        from qudas.application import get_application_adapter

        adapter = get_application_adapter(self.adapter_id, **self.adapter_params)
        ctx = self.get_context() if hasattr(self, "get_context") else {}
        if not isinstance(ctx, dict):
            ctx = getattr(self, "global_params", None) or {}
        params_dict = ctx.get("params") if isinstance(ctx.get("params"), dict) else {}
        app_state = (
            (ctx.get("application_state") or {}).get(self.adapter_id)
            or (params_dict.get("application_state") or {}).get(self.adapter_id)
            or {}
        )
        problem = (
            app_state.get("problem") or ctx.get("problem") or params_dict.get("problem")
        )
        app_input = (
            app_state.get("app_input")
            if app_state.get("app_input") is not None
            else (
                self.app_input
                if self.app_input is not None
                else (
                    ctx.get("application_input") or params_dict.get("application_input")
                )
            )
        )
        return adapter.from_result(X, app_input=app_input, problem=problem)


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


@register_builtin("qudas.application.var_cvar")
class VarCVaRStep(OptimizerStep):
    """離散支持上の保証付き VaR/CVaR を宣言的パラメータで実行する Pipeline Step。"""

    def __init__(
        self,
        algorithm_id: str = "qae.iterative",
        algorithm_params: Optional[Dict[str, Any]] = None,
        alpha: float = 0.95,
        delta: float = 0.05,
        adapter_id: str = "probability.risk_estimation",
        **extra: Any,
    ) -> None:
        super().__init__()
        self.algorithm_id = str(algorithm_id)
        self.algorithm_params = dict(algorithm_params or {})
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.adapter_id = str(adapter_id)
        self.extra = dict(extra)

    def optimize(self, X=None, y=None):
        from qudas.application import get_application_adapter
        from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if not isinstance(candidate, dict):
            raise RuntimeError("var_cvar step expects an application input dict")
        app_input = dict(candidate)
        app_input["mode"] = "var_cvar"
        app_input.setdefault("domain", "var_cvar_risk")
        app_input["alpha"] = float(app_input.get("alpha", self.alpha))
        app_input["delta"] = float(app_input.get("delta", self.delta))
        adapter = get_application_adapter(self.adapter_id)
        alg_cls = ALGORITHM_CLASS_REGISTRY.get(self.algorithm_id)
        if alg_cls is None:
            return adapter.execute(
                app_input, algorithm=self.algorithm_id, **self.algorithm_params
            )
        alg = alg_cls(**self.algorithm_params)
        return adapter.execute(app_input, algorithm=alg)


@register_builtin("qudas.application.threshold_project")
class ThresholdProjectStep(OptimizerStep):
    """multi_threshold 入力から単一閾値 ``threshold_exceedance`` 入力へ射影する。

    宣言的パラメータ ``threshold`` / ``confidence`` のみを用い、任意 Callable は保存しない。
    """

    def __init__(
        self,
        threshold: float,
        confidence: Optional[float] = None,
        index: Optional[int] = None,
        **extra: Any,
    ) -> None:
        super().__init__()
        self.threshold = float(threshold)
        self.confidence = None if confidence is None else float(confidence)
        self.index = index
        self.extra = dict(extra)

    def optimize(self, X=None, y=None):
        candidate = X.data if isinstance(X, ArtifactBase) else X
        if not isinstance(candidate, dict):
            raise RuntimeError("threshold_project expects an application input dict")
        out = dict(candidate)
        out["mode"] = "threshold_exceedance"
        out["threshold"] = float(self.threshold)
        out.pop("thresholds", None)
        # domain は単一閾値評価として保持（multi_threshold_risk のままでも可）
        if out.get("domain") == "multi_threshold_risk":
            out["domain"] = "threshold_exceedance"
        if self.confidence is not None:
            out["_effective_confidence"] = float(self.confidence)
        if self.index is not None:
            out["_threshold_index"] = int(self.index)
        return out


@register_builtin("qudas.application.multi_threshold_aggregate")
class MultiThresholdAggregateStep(OptimizerStep):
    """Parallel Join 後の単一閾値出力リストを multi_threshold 共通 Result へ集約する。"""

    def __init__(
        self,
        domain: str = "multi_threshold_risk",
        thresholds: Optional[list] = None,
        alpha_allocation: str = "bonferroni",
        nominal_confidence: float = 0.95,
        effective_per_threshold_confidence: Optional[float] = None,
        simultaneous_coverage: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        super().__init__()
        self.domain = str(domain)
        self.thresholds = [float(t) for t in (thresholds or [])]
        self.alpha_allocation = str(alpha_allocation)
        self.nominal_confidence = float(nominal_confidence)
        self.effective_per_threshold_confidence = (
            None
            if effective_per_threshold_confidence is None
            else float(effective_per_threshold_confidence)
        )
        self.simultaneous_coverage = (
            dict(simultaneous_coverage) if simultaneous_coverage else None
        )
        self.extra = dict(extra)

    def optimize(self, X=None, y=None):
        from qudas.application.risk_multi_threshold import (
            allocate_simultaneous_confidence,
            aggregate_multi_threshold_results,
            failed_threshold_row,
            threshold_row_from_single_output,
        )

        candidate = X.data if isinstance(X, ArtifactBase) else X
        if isinstance(candidate, dict) and all(
            str(k).isdigit() for k in candidate.keys()
        ):
            items = [candidate[str(i)] for i in range(len(candidate))]
        elif isinstance(candidate, dict):
            items = list(candidate.values())
        elif isinstance(candidate, list):
            items = list(candidate)
        else:
            raise RuntimeError(
                "multi_threshold_aggregate expects a joined list/dict of "
                "per-threshold application outputs"
            )

        coverage = self.simultaneous_coverage
        if coverage is None:
            n = len(self.thresholds) if self.thresholds else len(items)
            coverage = allocate_simultaneous_confidence(
                self.nominal_confidence, max(n, 1), self.alpha_allocation
            )
            if self.effective_per_threshold_confidence is not None:
                coverage["effective_per_threshold_confidence"] = float(
                    self.effective_per_threshold_confidence
                )

        rows = []
        for idx, item in enumerate(items):
            thr = (
                float(self.thresholds[idx])
                if idx < len(self.thresholds)
                else float((item or {}).get("threshold", idx))
            )
            if not isinstance(item, dict):
                rows.append(
                    failed_threshold_row(
                        thr,
                        message=f"invalid per-threshold output type: {type(item).__name__}",
                        confidence_level=coverage.get(
                            "effective_per_threshold_confidence"
                        ),
                    )
                )
                continue
            if (
                item.get("status") == "error"
                or item.get("mode") is None
                and item.get("estimated_probability") is None
            ):
                rows.append(
                    failed_threshold_row(
                        thr,
                        message=str(
                            item.get("message") or "threshold evaluation failed"
                        ),
                        confidence_level=coverage.get(
                            "effective_per_threshold_confidence"
                        ),
                    )
                )
                continue
            rows.append(
                threshold_row_from_single_output(
                    item, threshold=thr, status=str(item.get("status", "ok"))
                )
            )

        return aggregate_multi_threshold_results(
            rows,
            domain=self.domain,
            simultaneous_coverage=coverage,
        )
