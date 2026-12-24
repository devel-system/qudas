"""Algorithm クラス API の基底クラスと登録機構。

設計原則:
- Algorithm 設定（パラメータ）と実行状態（Pipeline context/results/models）を分離する。
- 既存の `AlgorithmSpec` / `AlgorithmPackage` / `ALGORITHM_REGISTRY` / `_RUNNERS` を再利用する。
- 内部では安定した文字列 `algorithm_id` を使用する。
- JSON 保存・復元は `AlgorithmPackage` / `QdModelEnvelope` と互換を保つ。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)

from qudas.algorithm.base import AlgorithmSpec
from qudas.algorithm.package import AlgorithmPackage
from qudas.algorithm.registry import (
    ALGORITHM_REGISTRY,
    get_algorithm,
    register_algorithm,
)
from qudas.algorithm.runners import has_runner, register_runner
from qudas.core.contract import (
    StepIOContract,
    make_experiment_result_contract,
    make_problem_input_contract,
    make_typed_problem_contract,
)
from qudas.model.envelope import QdModelEnvelope
from qudas.model.schema import SCHEMA_VERSION, ModelType
from qudas.pipeline.model import ControlFlowSpec, QdPipelineModel
from qudas.result.common import QdExperimentResult

TAlg = TypeVar("TAlg", bound="QdAlgorithm")

_FORBIDDEN_SECRET_KEYS = frozenset({"token", "api_key", "password", "secret"})

ALGORITHM_CLASS_REGISTRY: Dict[str, Type["QdAlgorithm"]] = {}


def _check_no_secrets(params: Dict[str, Any]) -> None:
    for key in params:
        if str(key).lower() in _FORBIDDEN_SECRET_KEYS:
            raise ValueError(
                f"Refusing to accept secret parameter {key!r} in algorithm configuration"
            )


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _check_optional_seed(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"seed must be an int or None, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"seed must be >= 0, got {value}")
    return value


def _check_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value}")
    return val


class QdAlgorithm:
    """型付き設定を持つ Algorithm 基底クラス（実行状態を持たない）。

    サブクラスは ``algorithm_id`` と型注釈付き ``__init__``、および必要に応じ
    ``validate_parameters`` を定義する。
    """

    algorithm_id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = ""
    category: ClassVar[str] = "optimization"
    # 無条件 Supported の Problem ID（条件付き対応は conditional_problems へ）
    compatible_problems: ClassVar[Tuple[str, ...]] = ()
    # Supported with Conditions の Problem ID（条件は support_conditions に明記）
    conditional_problems: ClassVar[Tuple[str, ...]] = ()
    # problem_id -> 実行に必要な条件・制限の説明
    support_conditions: ClassVar[Dict[str, str]] = {}
    # 既定 backend 向けの依存（後方互換。backend 別は required_dependencies_by_backend）
    required_dependencies: ClassVar[Tuple[str, ...]] = ()
    # backend / sampler 名 -> 実際に必要なパッケージ名
    required_dependencies_by_backend: ClassVar[Dict[str, Tuple[str, ...]]] = {}
    backend_requirements: ClassVar[Tuple[str, ...]] = ()
    required_problem_attrs: ClassVar[Tuple[str, ...]] = ("evaluate",)
    problem_data_kind: ClassVar[str] = "optimization_problem"
    io_semantics: ClassVar[Dict[str, Any]] = {}
    pipeline_step_type_id: ClassVar[Optional[str]] = None

    def __init__(self, **parameters: Any) -> None:
        if not self.algorithm_id:
            raise ValueError(
                f"{self.__class__.__name__} must define a non-empty class attribute 'algorithm_id'"
            )
        _check_no_secrets(parameters)
        validated = self.validate_parameters(dict(parameters))
        self._parameters: Dict[str, Any] = dict(validated)

    @classmethod
    def dependencies_for_backend(
        cls,
        backend: Optional[str] = None,
        *,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, ...]:
        """実行 backend / sampler に応じた必須依存を返す。

        ``required_dependencies_by_backend`` に該当キーがあればそれを優先し、
        無ければクラス既定の ``required_dependencies`` を返す。
        """
        params = dict(parameters or {})
        key = backend
        if key is None:
            key = params.get("backend") or params.get("sampler")
        if key is not None:
            key_s = str(key).lower()
            by_backend = getattr(cls, "required_dependencies_by_backend", {}) or {}
            if key_s in by_backend:
                return tuple(by_backend[key_s])
        return tuple(cls.required_dependencies)

    @classmethod
    def describe_problem_support(cls, problem_id: str) -> Dict[str, Any]:
        """Problem に対する対応レベルと条件を返す（Catalog / 型付き API 用）。"""
        pid = str(problem_id)
        if pid in cls.compatible_problems:
            return {
                "problem_id": pid,
                "support": "supported",
                "conditions": None,
            }
        if pid in cls.conditional_problems:
            return {
                "problem_id": pid,
                "support": "supported_with_conditions",
                "conditions": cls.support_conditions.get(pid),
            }
        return {
            "problem_id": pid,
            "support": "unsupported",
            "conditions": None,
        }

    # ---- 設定管理（不変コピーを返す） -----------------------------------
    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        """パラメータを検証し正規化済み辞書を返す。サブクラスで上書き可能。"""
        _check_no_secrets(params)
        return dict(params)

    def get_parameters(self) -> Dict[str, Any]:
        """現在のアルゴリズム設定（コピー）を返す。"""
        return dict(self._parameters)

    def with_parameters(self: TAlg, **updates: Any) -> TAlg:
        """一部パラメータを変更した新しい Algorithm インスタンスを返す（自身は不変）。"""
        merged = self.get_parameters()
        merged.update(updates)
        return self.__class__(**merged)

    # ---- I/O Contract / Spec / Package / Pipeline 連携 ------------------
    @classmethod
    def _build_input_contract(cls) -> Any:
        if cls.problem_data_kind == "optimization_problem":
            return make_problem_input_contract(
                cls.compatible_problems,
                required_attrs=cls.required_problem_attrs,
                semantics=dict(cls.io_semantics),
            )
        return make_typed_problem_contract(
            cls.compatible_problems,
            data_kind=cls.problem_data_kind,
            required_attrs=cls.required_problem_attrs,
            semantics=dict(cls.io_semantics),
        )

    def _build_instance_input_contract(self) -> Any:
        if self.problem_data_kind == "optimization_problem":
            return make_problem_input_contract(
                self.compatible_problems,
                required_attrs=self.required_problem_attrs,
                semantics=dict(self.io_semantics),
            )
        return make_typed_problem_contract(
            self.compatible_problems,
            data_kind=self.problem_data_kind,
            required_attrs=self.required_problem_attrs,
            semantics=dict(self.io_semantics),
        )

    @property
    def io_contract(self) -> StepIOContract:
        """Algorithm 層の入出力 Contract。"""
        return StepIOContract(
            input_contract=self._build_instance_input_contract(),
            output_contract=make_experiment_result_contract(),
        )

    @property
    def spec(self) -> AlgorithmSpec:
        """既存の `AlgorithmSpec` を取得（登録済みなら Registry から再利用）。"""
        if self.algorithm_id in ALGORITHM_REGISTRY:
            return get_algorithm(self.algorithm_id)
        return self.build_spec()

    @classmethod
    def build_spec(
        cls, default_parameters: Optional[Dict[str, Any]] = None
    ) -> AlgorithmSpec:
        """クラス定義から `AlgorithmSpec` を構築する。"""
        contract = StepIOContract(
            input_contract=cls._build_input_contract(),
            output_contract=make_experiment_result_contract(),
        )
        type_id = cls.pipeline_step_type_id or "qudas.algorithm.runner"
        node_params: Dict[str, Any] = dict(default_parameters or {})
        if type_id == "qudas.algorithm.runner":
            node_params = {
                "algorithm_id": cls.algorithm_id,
                "algorithm_params": dict(default_parameters or {}),
            }
        model = QdPipelineModel(
            name=cls.algorithm_id.replace(".", "_"),
            control_flow=ControlFlowSpec(kind="sequential"),
            input_schema=contract.input_contract.to_schema_dict(),
            output_schema=contract.output_contract.to_schema_dict(),
            dependencies=list(cls.required_dependencies),
        )
        model.add_node("solve", type_id, parameters=node_params)
        return AlgorithmSpec(
            algorithm_id=cls.algorithm_id,
            name=cls.name or cls.__name__,
            version=cls.version,
            description=cls.description,
            input_schema=contract.input_contract.to_schema_dict(),
            output_schema=contract.output_contract.to_schema_dict(),
            parameters=dict(default_parameters or {}),
            required_dependencies=list(cls.required_dependencies),
            compatible_problems=list(cls.compatible_problems),
            backend_requirements=list(cls.backend_requirements),
            pipeline_model=model,
        )

    def to_package(self, **kwargs: Any) -> AlgorithmPackage:
        """既存の `AlgorithmPackage` へ変換する（パラメータを反映）。"""
        spec = self.spec
        merged_params = dict(spec.parameters)
        merged_params.update(self._parameters)
        if "parameters" in kwargs:
            merged_params.update(kwargs.pop("parameters"))
        pipe_model = kwargs.pop("pipeline_model", None) or self.to_pipeline_model()
        return AlgorithmPackage.from_spec(
            spec,
            parameters=merged_params,
            pipeline_model=pipe_model,
            **kwargs,
        )

    def to_pipeline_model(
        self,
        node_id: str = "solve",
        name: Optional[str] = None,
    ) -> QdPipelineModel:
        """この Algorithm 設定を含む永続化可能な `QdPipelineModel` を生成する。"""
        import sys
        import qudas
        from qudas.model.provenance import collect_execution_environment

        contract = self.io_contract
        type_id = self.pipeline_step_type_id or "qudas.algorithm.runner"
        if type_id == "qudas.algorithm.runner":
            node_params: Dict[str, Any] = {
                "algorithm_id": self.algorithm_id,
                "algorithm_params": self.get_parameters(),
            }
        else:
            node_params = self.get_parameters()
        deps = list(self.required_dependencies or self.spec.required_dependencies)
        env_info = collect_execution_environment(deps)
        caps: Dict[str, Any] = {
            "algorithm_id": self.algorithm_id,
            "supported_problems": list(self.compatible_problems),
            "backend_requirements": list(self.backend_requirements),
            "required_dependencies": list(deps),
        }
        backend_val = getattr(self, "backend", None)
        if isinstance(backend_val, str) and backend_val:
            caps["required_backend"] = backend_val
        max_q_val = getattr(self, "max_qubits", None)
        if isinstance(max_q_val, int) and max_q_val > 0:
            caps["max_qubits_supported"] = int(max_q_val)
        model = QdPipelineModel(
            name=name or self.algorithm_id.replace(".", "_"),
            control_flow=ControlFlowSpec(kind="sequential"),
            input_schema=contract.input_contract.to_schema_dict(),
            output_schema=contract.output_contract.to_schema_dict(),
            dependencies=deps,
            execution_requirements={
                "python": f">={sys.version_info.major}.{sys.version_info.minor}",
                "qudas_version": qudas.__version__,
                "model_schema_version": SCHEMA_VERSION,
                "contract_schema_version": "1.0.0",
                "dependency_versions": env_info["packages"],
                "algorithm_id": self.algorithm_id,
            },
            backend_capabilities=caps,
        )
        model.add_node(
            node_id,
            type_id,
            parameters=node_params,
            metadata={"algorithm_id": self.algorithm_id},
        )
        return model

    def to_step(self) -> Any:
        """`QdPipeline` で利用する薄い Step Adapter（`AlgorithmStepAdapter`）を返す。"""
        from qudas.pipeline.algorithm_adapter import AlgorithmStepAdapter

        return AlgorithmStepAdapter(self)

    # ---- 実行（既存 AlgorithmPackage / Runner を再利用） ----------------
    def run(self, problem: Any, **overrides: Any) -> QdExperimentResult:
        """問題に対して Algorithm を実行し、``QdExperimentResult`` を返す。

        Runner のロジックは再実装せず、既存の ``AlgorithmPackage.run()`` を経由する。
        実行状態は自身に保持しないため、別 Problem へ安全に再利用できる。

        Returns
        -------
        QdExperimentResult
            共通実験結果。主に読む属性:

            - ``status`` / ``message``
            - ``problem_objective`` / ``minimized_energy`` / ``sense``
            - ``solution`` … Algorithm・Problem 依存（各クラス docstring 参照）
            - ``feasibility`` / ``timing`` / ``resources``
            - ``algorithm`` / ``backend`` / ``parameters``

            フィールドの正本は ``QdExperimentResult``。``qudas.api.solve`` も同じ契約。
        """
        self.io_contract.assert_valid_input(problem, context=self.algorithm_id)
        merged = self.get_parameters()
        if overrides:
            merged.update(overrides)
        validated = self.validate_parameters(merged)
        pkg = self.to_package(parameters=validated)
        result = pkg.run(problem)
        self.io_contract.assert_valid_output(result, context=self.algorithm_id)
        return result

    # ---- JSON 保存・復元（AlgorithmPackage / Envelope と互換） ----------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "class_name": self.__class__.__name__,
            "version": self.version,
            "parameters": self.get_parameters(),
        }

    @classmethod
    def from_dict(cls: Type[TAlg], data: Dict[str, Any]) -> "QdAlgorithm":
        if not isinstance(data, dict):
            raise TypeError("Algorithm data must be a dict")
        alg_id = data.get("algorithm_id")
        if not alg_id:
            raise ValueError("Algorithm data missing 'algorithm_id'")
        params = dict(data.get("parameters") or {})
        if cls is not QdAlgorithm and cls.algorithm_id == alg_id:
            return cls(**params)
        target_cls = get_algorithm_class(str(alg_id))
        return target_cls(**params)

    def to_json(self, indent: int = 2) -> str:
        return self.to_package().to_envelope().to_json(indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "QdAlgorithm":
        raw = json.loads(text)
        if "model_type" in raw and "payload" in raw:
            env = QdModelEnvelope.from_dict(raw)
            if env.model_type != ModelType.ALGORITHM_PACKAGE:
                raise ValueError(
                    f"Expected algorithm_package envelope, got {env.model_type}"
                )
            return cls.from_dict(env.payload)
        return cls.from_dict(raw)

    def save(self, path: Union[str, Path]) -> None:
        """`AlgorithmPackage` 互換の JSON Envelope として保存する。"""
        self.to_package().save(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "QdAlgorithm":
        """保存済み JSON（AlgorithmPackage 形式）から Algorithm クラスを復元する。"""
        pkg = AlgorithmPackage.load(path)
        return cls.from_dict(pkg.to_dict())

    def __repr__(self) -> str:
        params_str = ", ".join(f"{k}={v!r}" for k, v in self._parameters.items())
        return f"{self.__class__.__name__}({params_str})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QdAlgorithm):
            return NotImplemented
        return (
            self.__class__ is other.__class__
            and self.algorithm_id == other.algorithm_id
            and self._parameters == other._parameters
        )


def register_algorithm_class(
    cls: Type[TAlg],
    *,
    overwrite: bool = False,
) -> Type[TAlg]:
    """`QdAlgorithm` サブクラスをクラスレジストリへ登録する。"""
    if not issubclass(cls, QdAlgorithm):
        raise TypeError("cls must be a subclass of QdAlgorithm")
    if not cls.algorithm_id:
        raise ValueError(f"{cls.__name__} must define a non-empty algorithm_id")
    if cls.algorithm_id in ALGORITHM_CLASS_REGISTRY and not overwrite:
        raise ValueError(f"Algorithm class already registered: {cls.algorithm_id!r}")
    ALGORITHM_CLASS_REGISTRY[cls.algorithm_id] = cls
    return cls


def get_algorithm_class(algorithm_id: str) -> Type[QdAlgorithm]:
    if algorithm_id not in ALGORITHM_CLASS_REGISTRY:
        raise KeyError(
            f"Unknown algorithm class for algorithm_id={algorithm_id!r}. "
            f"Available: {sorted(ALGORITHM_CLASS_REGISTRY)}"
        )
    return ALGORITHM_CLASS_REGISTRY[algorithm_id]


def list_algorithm_classes() -> List[Dict[str, str]]:
    return [
        {
            "algorithm_id": alg_id,
            "class_name": cls.__name__,
            "name": cls.name or cls.__name__,
            "version": cls.version,
        }
        for alg_id, cls in sorted(ALGORITHM_CLASS_REGISTRY.items())
    ]


def register_custom_algorithm(
    cls: Type[TAlg],
    runner: Optional[Callable[..., QdExperimentResult]] = None,
    *,
    overwrite: bool = False,
) -> Type[TAlg]:
    """ユーザー独自の `QdAlgorithm` サブクラスを Spec / Runner / Class Registry へ一括登録する。

    `runner` を省略した場合、サブクラスに `execute(self, problem)` メソッドがあれば
    それを自動的に Runner としてラップ登録する。
    """
    register_algorithm_class(cls, overwrite=overwrite)

    # Spec 登録
    if cls.algorithm_id not in ALGORITHM_REGISTRY or overwrite:
        default_params: Dict[str, Any] = {}
        try:
            default_params = cls().get_parameters()
        except Exception:  # noqa: BLE001
            default_params = {}
        register_algorithm(cls.build_spec(default_parameters=default_params))

    # Runner 登録
    if runner is not None:
        register_runner(cls.algorithm_id)(runner)
    elif not has_runner(cls.algorithm_id):
        if callable(getattr(cls, "execute", None)):

            def _class_runner(
                problem: Any, params: Dict[str, Any], package: Any = None
            ) -> QdExperimentResult:
                inst = cls(**params)
                return inst.execute(problem)  # type: ignore[attr-defined]

            register_runner(cls.algorithm_id)(_class_runner)
        else:
            raise ValueError(
                f"Custom algorithm {cls.__name__} must either pass a 'runner' "
                "callable or define an 'execute(self, problem)' method"
            )

    return cls


__all__ = [
    "QdAlgorithm",
    "ALGORITHM_CLASS_REGISTRY",
    "register_algorithm_class",
    "register_custom_algorithm",
    "get_algorithm_class",
    "list_algorithm_classes",
    "_check_positive_int",
    "_check_optional_seed",
    "_check_positive_float",
]
