"""汎用最適化問題の基底。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class QdProblem(ABC):
    """Qudas 計算問題の最上位共通インターフェース。

    組合せ最適化問題（``OptimizationProblem``）だけでなく、
    ハミルトニアン固有値問題・確率/振幅推定・量子カーネル計算・ブラックボックス最適化など
    数学的意味が異なる問題を無理に QUBO 最適化へ押し込めず共通 Contract で扱う。
    """

    problem_id: str = "problem"
    problem_kind: str = (
        "generic"  # optimization | hamiltonian | probability_estimation | kernel | blackbox
    )
    sense: str = "minimize"  # minimize | maximize | estimate | none

    @abstractmethod
    def validate(self) -> List[str]:
        """入力検証。エラーメッセージのリスト（空なら OK）。"""

    def input_schema(self) -> Dict[str, Any]:
        return {"type": "object", "description": self.problem_id}

    def output_schema(self) -> Dict[str, Any]:
        return {"type": "object", "description": f"{self.problem_id}_output"}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_kind": self.problem_kind,
            "sense": self.sense,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QdProblem":
        raise NotImplementedError


class OptimizationProblem(QdProblem):
    """組合せ最適化問題の共通インターフェース。"""

    problem_id: str = "optimization"
    problem_kind: str = "optimization"
    sense: str = "minimize"  # minimize | maximize

    @abstractmethod
    def evaluate(self, solution: Any) -> float:
        """元問題の目的関数値を評価する。"""

    def evaluate_constraints(self, solution: Any) -> Dict[str, Any]:
        """制約評価。既定は空（制約なし）。"""
        return {"feasible": True, "violations": []}

    @abstractmethod
    def to_model(self, target: str = "qubo", **kwargs: Any) -> Any:
        """対応計算モデルへ変換（例: qubo / ising / annealing_ir）。"""

    @abstractmethod
    def decode(self, raw_solution: Any) -> Any:
        """計算結果から問題固有の解表現へ復元。"""

    def reevaluate(self, raw_solution: Any) -> Dict[str, Any]:
        """デコード + 目的関数 + 制約。"""
        decoded = self.decode(raw_solution)
        obj = self.evaluate(decoded)
        cons = self.evaluate_constraints(decoded)
        return {
            "solution": decoded,
            "objective": obj,
            "feasible": cons.get("feasible", True),
            "constraints": cons,
        }

    def input_schema(self) -> Dict[str, Any]:
        return {"type": "object", "description": self.problem_id}

    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "solution": {},
                "objective": {"type": "number"},
                "feasible": {"type": "boolean"},
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"problem_id": self.problem_id, "sense": self.sense}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptimizationProblem":
        raise NotImplementedError
