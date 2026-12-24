"""Application I/O 層: ApplicationAdapter 基底・検証・レジストリ。

業務データ (Application Input) を Qudas Problem へ変換し、
Algorithm Result (`QdExperimentResult`) を業務出力 (Application Output) へ復元する
共通インターフェースを提供する。

既存の Problem Library (`from_*`, `decode()`, `reevaluate()`) と
3階層 I/O Contract (`DataContract`, `StepIOContract`) を再利用する。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import sys
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    IOLayer,
    StepIOContract,
    make_experiment_result_contract,
    make_problem_input_contract,
    make_typed_problem_contract,
)
from qudas.problem.base import OptimizationProblem, QdProblem
from qudas.result.common import QdExperimentResult

COMMON_EVALUATION_REQUIRED: Tuple[str, ...] = (
    "algorithm",
    "backend",
    "timing",
    "resources",
)

COMMON_EVALUATION_PROPERTIES: Dict[str, Any] = {
    "algorithm": {"type": ["string", "null"]},
    "backend": {"type": ["string", "null"]},
    "timing": {"type": "object"},
    "resources": {"type": "object"},
}


def build_common_evaluation(result: QdExperimentResult) -> Dict[str, Any]:
    """全 Application Adapter で共通使用する評価メタ情報を既存 Result 正本から構築する。

    実行時間・資源情報は ``QdExperimentResult.timing`` / ``QdExperimentResult.resources`` を
    唯一の正本として参照し、未計測の項目は 0 で補完しない（省略／None を維持）。
    """
    return {
        "algorithm": result.algorithm,
        "backend": result.backend,
        "timing": result.timing.to_dict(),
        "resources": result.resources.to_dict(),
    }


class ApplicationValidationError(ContractViolationError):
    """Application 層の入力・制約・出力検証エラー。"""


APPLICATION_ADAPTER_REGISTRY: Dict[str, Type["ApplicationAdapter"]] = {}


def register_application_adapter(
    adapter_cls_or_id: Union[Type["ApplicationAdapter"], str],
    *,
    overwrite: bool = False,
):
    """``ApplicationAdapter`` サブクラスをグローバルレジストリへ登録する。

    デコレータとしても直接呼び出しとしても利用可能。
    """

    def _register(cls: Type["ApplicationAdapter"], aid: Optional[str] = None):
        if not issubclass(cls, ApplicationAdapter):
            raise TypeError(f"Expected ApplicationAdapter subclass, got {cls.__name__}")
        resolved_id = aid or getattr(cls, "adapter_id", None)
        if not resolved_id or not isinstance(resolved_id, str):
            raise ValueError(
                f"ApplicationAdapter {cls.__name__} must define non-empty 'adapter_id'"
            )
        if resolved_id in APPLICATION_ADAPTER_REGISTRY and not overwrite:
            existing = APPLICATION_ADAPTER_REGISTRY[resolved_id]
            if existing is not cls:
                raise ValueError(
                    f"ApplicationAdapter {resolved_id!r} is already registered "
                    f"to {existing.__name__}; pass overwrite=True to replace"
                )
        cls.adapter_id = resolved_id
        APPLICATION_ADAPTER_REGISTRY[resolved_id] = cls
        return cls

    if isinstance(adapter_cls_or_id, str):

        def deco(cls: Type["ApplicationAdapter"]) -> Type["ApplicationAdapter"]:
            return _register(cls, adapter_cls_or_id)

        return deco

    return _register(adapter_cls_or_id)


def get_application_adapter(adapter_id: str, **kwargs: Any) -> "ApplicationAdapter":
    """登録済み ``adapter_id`` から ``ApplicationAdapter`` インスタンスを生成する。"""
    if adapter_id not in APPLICATION_ADAPTER_REGISTRY:
        raise KeyError(
            f"Unknown application adapter {adapter_id!r}. "
            f"Available: {sorted(APPLICATION_ADAPTER_REGISTRY)}"
        )
    return APPLICATION_ADAPTER_REGISTRY[adapter_id](**kwargs)


def list_application_adapters() -> List[Dict[str, Any]]:
    """登録済み ``ApplicationAdapter`` 一覧を返す。"""
    items: List[Dict[str, Any]] = []
    for aid in sorted(APPLICATION_ADAPTER_REGISTRY):
        cls = APPLICATION_ADAPTER_REGISTRY[aid]
        items.append(
            {
                "adapter_id": aid,
                "problem_id": getattr(cls, "problem_id", ""),
                "schema_version": getattr(cls, "schema_version", "1.0.0"),
                "description": (
                    (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
                ),
            }
        )
    return items


class ApplicationAdapter(ABC):
    """Application 層 ↔ Algorithm 層 を結ぶ統一 Adapter 基底クラス。"""

    adapter_id: str = ""
    problem_id: str = ""
    schema_version: str = "1.0.0"
    category: str = "optimization"
    problem_data_kind: str = "optimization_problem"
    required_problem_attrs: Tuple[str, ...] = (
        "evaluate",
        "to_model",
        "decode",
        "reevaluate",
    )
    default_algorithm: str = "classical.exact"

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """Application Input の JSON Schema 定義。"""

    @property
    @abstractmethod
    def output_schema(self) -> Dict[str, Any]:
        """Application Output の機械可読な正本（JSON Schema）。

        ``execute`` / ``from_result`` が返す dict の必須キー・型はここに従う。
        カタログからは ``catalog()["application_catalog"][i]["io_schema"]["output_schema"]``
        でも参照できる。
        """

    @property
    def input_contract(self) -> DataContract:
        return DataContract(
            layer=IOLayer.APPLICATION,
            data_kind=f"application_input.{self.adapter_id}",
            python_types=(dict,),
            schema=self.input_schema,
            role="application_input",
            schema_version=self.schema_version,
            semantics={"adapter_id": self.adapter_id, "problem_id": self.problem_id},
        )

    @property
    def problem_contract(self) -> DataContract:
        pids = [self.problem_id] if self.problem_id else ["*"]
        if self.problem_data_kind == "optimization_problem":
            return make_problem_input_contract(
                pids,
                required_attrs=self.required_problem_attrs,
                semantics={"adapter_id": self.adapter_id},
            )
        return make_typed_problem_contract(
            pids,
            data_kind=self.problem_data_kind,
            required_attrs=self.required_problem_attrs,
            semantics={"adapter_id": self.adapter_id},
        )

    @property
    def result_contract(self) -> DataContract:
        return make_experiment_result_contract()

    @property
    def output_contract(self) -> DataContract:
        return DataContract(
            layer=IOLayer.APPLICATION,
            data_kind=f"application_output.{self.adapter_id}",
            python_types=(dict,),
            schema=self.output_schema,
            role="application_output",
            schema_version=self.schema_version,
            semantics={"adapter_id": self.adapter_id, "problem_id": self.problem_id},
        )

    @property
    def encode_io_contract(self) -> StepIOContract:
        return StepIOContract(
            input_contract=self.input_contract,
            output_contract=self.problem_contract,
        )

    @property
    def decode_io_contract(self) -> StepIOContract:
        return StepIOContract(
            input_contract=self.result_contract,
            output_contract=self.output_contract,
        )

    # ---- Validation --------------------------------------------------
    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        return []

    def _validate_business_output(
        self,
        app_output: Dict[str, Any],
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[OptimizationProblem] = None,
    ) -> List[str]:
        return []

    def validate_input(self, app_input: Any) -> List[str]:
        violations = self.input_contract.validate(app_input)
        if not violations and isinstance(app_input, dict):
            violations.extend(self._validate_business_input(app_input))
        return violations

    def assert_valid_input(self, app_input: Any) -> None:
        violations = self.validate_input(app_input)
        if violations:
            raise ApplicationValidationError(
                f"Invalid application input for {self.adapter_id!r}: "
                + "; ".join(violations),
                violations=violations,
                contract=self.input_contract,
                context=f"application:{self.adapter_id}:input",
            )

    def validate_output(
        self,
        app_output: Any,
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[OptimizationProblem] = None,
    ) -> List[str]:
        violations = self.output_contract.validate(app_output)
        if not violations and isinstance(app_output, dict):
            violations.extend(
                self._validate_business_output(
                    app_output, app_input=app_input, problem=problem
                )
            )
        return violations

    def assert_valid_output(
        self,
        app_output: Any,
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[OptimizationProblem] = None,
    ) -> None:
        violations = self.validate_output(
            app_output, app_input=app_input, problem=problem
        )
        if violations:
            raise ApplicationValidationError(
                f"Invalid application output for {self.adapter_id!r}: "
                + "; ".join(violations),
                violations=violations,
                contract=self.output_contract,
                context=f"application:{self.adapter_id}:output",
            )

    # ---- Conversion hooks -------------------------------------------
    @abstractmethod
    def _build_problem(self, app_input: Dict[str, Any]) -> OptimizationProblem:
        """検証済み `app_input` から既存 Problem クラスのインスタンスを生成する。"""

    @abstractmethod
    def _build_output(
        self,
        result: QdExperimentResult,
        problem: OptimizationProblem,
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """`QdExperimentResult` と `problem` から Application Output を構築する。"""

    def to_problem(self, app_input: Dict[str, Any]) -> OptimizationProblem:
        self.assert_valid_input(app_input)
        problem = self._build_problem(app_input)
        self.problem_contract.assert_valid(
            problem, context=f"application:{self.adapter_id}:problem"
        )
        return problem

    def from_result(
        self,
        result: QdExperimentResult,
        *,
        app_input: Optional[Dict[str, Any]] = None,
        problem: Optional[OptimizationProblem] = None,
    ) -> Dict[str, Any]:
        """``QdExperimentResult`` を Application Output dict へ復元する。

        Returns
        -------
        dict
            ``output_schema`` 準拠の Application Output（``execute`` と同じ契約）。
            必須キーの正本は具象 Adapter の ``output_schema``。
        """
        self.result_contract.assert_valid(
            result, context=f"application:{self.adapter_id}:result"
        )
        if getattr(result, "status", "ok") != "ok":
            raise ApplicationValidationError(
                f"Algorithm failed for {self.adapter_id!r}: "
                f"status={result.status!r}, message={result.message!r}",
                violations=[result.message or f"status={result.status}"],
                context=f"application:{self.adapter_id}:result",
            )
        if problem is None:
            if app_input is None:
                raise ApplicationValidationError(
                    f"from_result for {self.adapter_id!r} requires either 'problem' or 'app_input'",
                    violations=["missing problem and app_input"],
                )
            problem = self.to_problem(app_input)
        app_output = self._build_output(result, problem, app_input=app_input)
        self.assert_valid_output(app_output, app_input=app_input, problem=problem)
        return app_output

    def get_adapter_parameters(self) -> Dict[str, Any]:
        """Adapter 復元時に `get_application_adapter(adapter_id, **params)` へ渡す設定。"""
        return {}

    def execute(
        self,
        app_input: Dict[str, Any],
        algorithm: Union[str, Any, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """Application Input → Problem → Algorithm 実行 → Application Output を一気通貫で実行する。

        Parameters
        ----------
        app_input :
            業務入力 dict（各 Adapter の ``input_schema`` に従う）。
        algorithm :
            文字列 ID（例: ``"classical.exact"``）または ``QdAlgorithm`` インスタンス。
            ``None`` のときは ``default_algorithm``。
        **params :
            Algorithm 実行へ転送するキーワード（``seed`` / ``backend`` / ``shots`` など）。
            具象 Adapter が予約するキーワード（例: ``constraint_mode``）は転送前に消費される。

        Returns
        -------
        dict
            Application Output（各具象 Adapter の ``output_schema`` に従う SDK 非依存 dict）。
            典型的には次を含む:

            - 業務結果キー（Adapter 依存。例: ``cut_value`` / ``selected_items``）
            - ``feasibility`` / ``constraint_checks`` （制約を扱う Adapter）
            - ``evaluation`` … ``algorithm`` / ``backend`` / ``timing`` / ``resources`` など

            必須キーの正本は具象側の ``output_schema`` （または
            ``catalog()["application_catalog"]`` の ``io_schema.output_schema``）。
            高レベル ``solve`` も同じ Output 契約を返す。

        Notes
        -----
        具象 Adapter / 高レベル Application の呼び出し例と主キー一覧は各クラス
        docstring を参照。
        """
        from qudas.api import solve

        eff_alg = self.default_algorithm if algorithm is None else algorithm
        problem = self.to_problem(app_input)
        result = solve(problem, eff_alg, **params)
        return self.from_result(result, app_input=app_input, problem=problem)

    def build_pipeline_model(
        self,
        algorithm: Union[str, Any, None] = None,
        *,
        name: Optional[str] = None,
        algorithm_params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """3階層 (Application Encode → Algorithm Solve → Application Decode) の
        型付き ``QdPipelineModel`` を生成する（シリアライズ・復元可能、秘密情報なし）。

        Returns
        -------
        QdPipelineModel
            ``model.run(app_input)`` で Application Output dict を返す実行可能な仕様。
            主キーは本 Adapter の ``output_schema`` / ``execute`` Returns を参照。
        """
        from qudas.algorithms.base import QdAlgorithm
        from qudas.pipeline.algorithm_adapter import AlgorithmStepAdapter
        from qudas.pipeline.model import ControlFlowSpec, QdPipelineModel

        if algorithm is None:
            algorithm = self.default_algorithm
        deps: List[str] = ["qudas"]
        alg_params = dict(algorithm_params or {})
        adapter_params = self.get_adapter_parameters()

        if isinstance(algorithm, QdAlgorithm):
            if alg_params:
                algorithm = algorithm.with_parameters(**alg_params)
            alg_id = algorithm.algorithm_id
            merged_params = algorithm.get_parameters()
            adapter_step = AlgorithmStepAdapter(algorithm)
            solve_node = adapter_step.to_pipeline_node("solve")
            alg_in_contract = algorithm.io_contract.input_contract
            alg_out_contract = algorithm.io_contract.output_contract
            for d in algorithm.required_dependencies:
                if d not in deps:
                    deps.append(d)
            solve_type_id = solve_node.type_id
            solve_params = solve_node.parameters
            solve_meta = solve_node.metadata
            backend_cap = {
                "algorithm_id": alg_id,
                "supported_problems": list(algorithm.compatible_problems),
                "required_dependencies": list(algorithm.required_dependencies),
            }
            backend_val = getattr(algorithm, "backend", None)
            if isinstance(backend_val, str) and backend_val:
                backend_cap["required_backend"] = backend_val
            max_q_val = getattr(algorithm, "max_qubits", None)
            if isinstance(max_q_val, int) and max_q_val > 0:
                backend_cap["max_qubits_supported"] = int(max_q_val)
        elif isinstance(algorithm, str):
            from qudas.algorithm.registry import get_algorithm
            from qudas.algorithms.base import ALGORITHM_CLASS_REGISTRY

            spec = get_algorithm(algorithm)
            alg_id = spec.algorithm_id
            merged_params = dict(spec.parameters)
            merged_params.update(alg_params)
            solve_type_id = "qudas.algorithm.runner"
            solve_params = {
                "algorithm_id": alg_id,
                "algorithm_params": merged_params,
            }
            solve_meta = {"algorithm_id": alg_id}
            alg_cls = ALGORITHM_CLASS_REGISTRY.get(alg_id)
            alg_inst = None
            if alg_cls is not None:
                try:
                    alg_inst = alg_cls(**merged_params)
                except Exception:  # noqa: BLE001
                    alg_inst = alg_cls()
            if alg_inst is not None:
                alg_in_contract = alg_inst.io_contract.input_contract
                req_deps_seq = alg_inst.required_dependencies
                compat_probs = alg_inst.compatible_problems
                backend_val = getattr(alg_inst, "backend", None)
                max_q_val = getattr(alg_inst, "max_qubits", None)
            else:
                alg_in_contract = make_problem_input_contract(
                    spec.compatible_problems or ["*"]
                )
                req_deps_seq = spec.required_dependencies
                compat_probs = spec.compatible_problems
                backend_val = None
                max_q_val = None
            alg_out_contract = self.result_contract
            for d in req_deps_seq:
                if d not in deps:
                    deps.append(d)
            backend_cap = {
                "algorithm_id": alg_id,
                "supported_problems": list(compat_probs),
                "required_dependencies": list(req_deps_seq),
            }
            if isinstance(backend_val, str) and backend_val:
                backend_cap["required_backend"] = backend_val
            if isinstance(max_q_val, int) and max_q_val > 0:
                backend_cap["max_qubits_supported"] = int(max_q_val)
        else:
            raise TypeError(
                f"algorithm must be QdAlgorithm or str, got {type(algorithm).__name__}"
            )

        import qudas
        from qudas.model.provenance import collect_execution_environment
        from qudas.model.schema import SCHEMA_VERSION

        env_info = collect_execution_environment(deps)

        model = QdPipelineModel(
            name=name or f"{self.adapter_id}_{alg_id}",
            control_flow=ControlFlowSpec(kind="graph"),
            input_schema=self.input_contract.to_schema_dict(),
            output_schema=self.output_contract.to_schema_dict(),
            dependencies=deps,
            execution_requirements={
                "python": ">=3.8",
                "saved_with_python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "qudas_version": qudas.__version__,
                "schema_version": self.schema_version,
                "model_schema_version": SCHEMA_VERSION,
                "contract_schema_version": "1.0.0",
                "dependency_versions": env_info["packages"],
                "adapter_id": self.adapter_id,
            },
            backend_capabilities=backend_cap,
            metadata={
                "adapter_id": self.adapter_id,
                "problem_id": self.problem_id,
                "three_layer_io": True,
            },
        )
        encode_params: Dict[str, Any] = {"adapter_id": self.adapter_id}
        decode_params: Dict[str, Any] = {"adapter_id": self.adapter_id}
        if adapter_params:
            encode_params["adapter_params"] = dict(adapter_params)
            decode_params["adapter_params"] = dict(adapter_params)

        model.add_node(
            "encode",
            "qudas.application.encode",
            parameters=encode_params,
            input_contract=self.input_contract,
            output_contract=self.problem_contract,
            metadata={"layer": IOLayer.APPLICATION.value},
        )
        model.add_node(
            "solve",
            solve_type_id,
            parameters=solve_params,
            metadata=solve_meta,
            input_contract=alg_in_contract,
            output_contract=alg_out_contract,
        )
        model.add_node(
            "decode",
            "qudas.application.decode",
            parameters=decode_params,
            input_contract=self.result_contract,
            output_contract=self.output_contract,
            metadata={"layer": IOLayer.APPLICATION.value},
        )
        model.add_edge("encode", "solve")
        model.add_edge("solve", "decode")
        return model


__all__ = [
    "COMMON_EVALUATION_REQUIRED",
    "COMMON_EVALUATION_PROPERTIES",
    "build_common_evaluation",
    "ApplicationValidationError",
    "ApplicationAdapter",
    "APPLICATION_ADAPTER_REGISTRY",
    "register_application_adapter",
    "get_application_adapter",
    "list_application_adapters",
]
