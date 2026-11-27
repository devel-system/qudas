from __future__ import annotations

from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from qudas.core.contract import DataContract


class ArtifactBase:
    """Pipeline 内で受け渡しされる最小単位のデータコンテナ。

    - data: 実データ（量子 Output / numpy array / dict 等）
    - metadata: 任意の補助情報（backend, shot数, seed など）
    - contract: 任意の `DataContract`（付与された場合は内容と意味の検証に対応）
    """

    def __init__(
        self,
        data: Any,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        contract: Optional["DataContract"] = None,
    ) -> None:
        self.data = data
        self.metadata: Dict[str, Any] = dict(metadata) if metadata is not None else {}
        self.contract: Optional["DataContract"] = contract

    def validate(self) -> List[str]:
        """付与された `DataContract` に対して Artifact と `self.data` を検証する。"""
        if self.contract is None:
            return []
        return self.contract.validate(self)

    def assert_valid(self, *, context: str = "") -> None:
        """付与された `DataContract` に違反していれば `ContractViolationError` を送出する。"""
        if self.contract is not None:
            self.contract.assert_valid(self, context=context)

    def __repr__(self) -> str:
        has_contract = self.contract is not None
        return (
            f"{self.__class__.__name__}(data={type(self.data)}, "
            f"metadata={list(self.metadata.keys())}, has_contract={has_contract})"
        )


class QuantumArtifact(ArtifactBase):
    """量子計算結果用 Artifact。

    data:
        - QdGateOutput / QdGateInput / QdAlgorithmIR
        - QdAnnealingOutput / QdAnnealingInput / QdAnnealingIR
        - もしくはそれらに準ずる構造
    """


class ClassicalArtifact(ArtifactBase):
    """古典計算結果用 Artifact。

    data:
        - scalar / list / dict / numpy.ndarray
        - OptimizationProblem / ユーザ定義の任意オブジェクト
    """


__all__ = ["ArtifactBase", "QuantumArtifact", "ClassicalArtifact"]
