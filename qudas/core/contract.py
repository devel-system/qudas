"""3階層統一 I/O Contract（Application / Algorithm / Framework）の最小共通契約。

既存の `AlgorithmSpec.input_schema` / `output_schema`、
`QdPipelineModel.input_schema` / `output_schema`、
および `ArtifactBase` と責務を重複させず、
実行時の入出力検証と JSON スキーマ表現を接続する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type


class IOLayer(str, Enum):
    """Qudas 3階層 I/O モデルにおける階層識別子。"""

    APPLICATION = "application"
    ALGORITHM = "algorithm"
    FRAMEWORK = "framework"


class ContractViolationError(ValueError):
    """I/O Contract 違反時に送出される明示エラー。"""

    def __init__(
        self,
        message: str,
        *,
        violations: Optional[Sequence[str]] = None,
        contract: Optional["DataContract"] = None,
        context: str = "",
    ) -> None:
        super().__init__(message)
        self.violations: List[str] = list(violations or [])
        self.contract = contract
        self.context = context


@dataclass(frozen=True)
class DataContract:
    """単一データ境界の入出力契約。

    Attributes
    ----------
    layer : IOLayer
        属する I/O 階層（application / algorithm / framework）。
    data_kind : str
        データの論理種別（例: ``"optimization_problem"``, ``"experiment_result"``）。
    python_types : tuple[type, ...]
        許容する Python 型（空タプルなら型名による制約なし）。
    required_attrs : tuple[str, ...]
        ダックタイピングで必須とする属性／メソッド名。
    compatible_problem_ids : tuple[str, ...]
        問題データの場合に許容する ``problem_id``（空または ``"*"`` 含むなら任意）。
    semantics : dict[str, Any]
        単位・評価方向・変数順序・ビット順序等の意味論メタデータ。
    schema : dict[str, Any] | None
        既存 JSON Schema 互換辞書（``input_schema`` / ``output_schema`` と統合）。
    allow_none : bool
        ``None`` 値を許容するか。既定は False。
    """

    layer: IOLayer
    data_kind: str
    python_types: Tuple[Type[Any], ...] = ()
    required_attrs: Tuple[str, ...] = ()
    compatible_problem_ids: Tuple[str, ...] = ()
    semantics: Dict[str, Any] = field(default_factory=dict)
    schema: Optional[Dict[str, Any]] = None
    allow_none: bool = False

    def validate(self, value: Any) -> List[str]:
        """値が契約を満たすか検証し、違反メッセージのリストを返す（空なら OK）。"""
        violations: List[str] = []
        if value is None:
            if not self.allow_none:
                violations.append(
                    f"Expected {self.data_kind} ({self.layer.value} layer), got None"
                )
            return violations

        if self.python_types and not isinstance(value, self.python_types):
            expected = ", ".join(t.__name__ for t in self.python_types)
            violations.append(
                f"Expected instance of ({expected}) for {self.data_kind}, "
                f"got {type(value).__name__}"
            )

        for attr in self.required_attrs:
            if not hasattr(value, attr):
                violations.append(
                    f"{type(value).__name__} is missing required attribute {attr!r} "
                    f"for {self.data_kind}"
                )

        if self.compatible_problem_ids and "*" not in self.compatible_problem_ids:
            pid = getattr(value, "problem_id", None)
            if pid is None:
                violations.append(
                    f"{type(value).__name__} does not define 'problem_id' "
                    f"(allowed={list(self.compatible_problem_ids)})"
                )
            elif pid not in self.compatible_problem_ids:
                violations.append(
                    f"Problem {pid!r} is not compatible with contract "
                    f"(allowed={list(self.compatible_problem_ids)})"
                )

        # Problem 自身が validate() を持つ場合は内容検証も連携する
        if self.data_kind == "optimization_problem" and callable(
            getattr(value, "validate", None)
        ):
            prob_errors = value.validate()
            for err in prob_errors:
                violations.append(f"Problem validation error: {err}")

        return violations

    def assert_valid(self, value: Any, *, context: str = "") -> None:
        """契約違反があれば ``ContractViolationError`` を送出する。"""
        violations = self.validate(value)
        if violations:
            prefix = f"[{context}] " if context else ""
            raise ContractViolationError(
                f"{prefix}I/O contract violation ({self.layer.value}/{self.data_kind}): "
                + "; ".join(violations),
                violations=violations,
                contract=self,
                context=context,
            )

    def to_schema_dict(self) -> Dict[str, Any]:
        """既存 ``input_schema`` / ``output_schema`` へそのまま埋め込める辞書形式へ変換する。"""
        base: Dict[str, Any] = dict(self.schema) if self.schema else {"type": "object"}
        contract_meta: Dict[str, Any] = {
            "layer": self.layer.value,
            "data_kind": self.data_kind,
            "allow_none": self.allow_none,
        }
        if self.python_types:
            contract_meta["python_types"] = [t.__name__ for t in self.python_types]
        if self.required_attrs:
            contract_meta["required_attrs"] = list(self.required_attrs)
        if self.compatible_problem_ids:
            contract_meta["compatible_problem_ids"] = list(self.compatible_problem_ids)
        if self.semantics:
            contract_meta["semantics"] = dict(self.semantics)
        base["x-qudas-contract"] = contract_meta
        return base


@dataclass(frozen=True)
class StepIOContract:
    """Algorithm / Pipeline Step 共通の入出力契約。"""

    input_contract: DataContract
    output_contract: DataContract

    def validate_input(self, value: Any) -> List[str]:
        return self.input_contract.validate(value)

    def validate_output(self, value: Any) -> List[str]:
        return self.output_contract.validate(value)

    def assert_valid_input(self, value: Any, *, context: str = "") -> None:
        self.input_contract.assert_valid(value, context=context)

    def assert_valid_output(self, value: Any, *, context: str = "") -> None:
        self.output_contract.assert_valid(value, context=context)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_schema": self.input_contract.to_schema_dict(),
            "output_schema": self.output_contract.to_schema_dict(),
        }


def make_problem_input_contract(
    compatible_problems: Sequence[str] = (),
    *,
    required_attrs: Sequence[str] = ("evaluate", "to_model"),
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """最適化問題入力向けの標準 Algorithm 層 Contract を生成する。"""
    sem: Dict[str, Any] = {
        "variable_order": "problem.variables",
        "objective_sense": "problem.sense (maximize | minimize)",
    }
    if semantics:
        sem.update(semantics)
    return DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="optimization_problem",
        required_attrs=tuple(required_attrs),
        compatible_problem_ids=tuple(compatible_problems),
        semantics=sem,
        schema={
            "type": "object",
            "description": "OptimizationProblem compatible with algorithm",
        },
    )


def make_experiment_result_contract(
    *,
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """共通実験結果（``QdExperimentResult``）向けの標準 Algorithm 層 Contract を生成する。"""
    from qudas.result.common import QdExperimentResult

    sem: Dict[str, Any] = {
        "objective_separation": "problem_objective (original sense) != minimized_energy (QUBO)",
        "timing_unit": "seconds",
        "missing_value_policy": "None (never coerced to 0)",
    }
    if semantics:
        sem.update(semantics)
    return DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="experiment_result",
        python_types=(QdExperimentResult,),
        required_attrs=("status", "problem_objective", "timing", "resources"),
        semantics=sem,
        schema={
            "type": "object",
            "description": "Normalized QdExperimentResult",
            "properties": {
                "status": {"type": "string"},
                "problem_objective": {"type": ["number", "null"]},
                "minimized_energy": {"type": ["number", "null"]},
                "feasibility": {"type": ["boolean", "null"]},
            },
        },
    )


__all__ = [
    "IOLayer",
    "ContractViolationError",
    "DataContract",
    "StepIOContract",
    "make_problem_input_contract",
    "make_experiment_result_contract",
]
