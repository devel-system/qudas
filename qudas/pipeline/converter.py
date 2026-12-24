"""Pipeline Artifact コンテナ間の変換レジストリ。

責務境界（DEC-023 準拠）:
- ``ArtifactConverterRegistry`` は Pipeline 内の ``ArtifactBase``
  （``QuantumArtifact`` ↔ ``ClassicalArtifact`` 等）の変換のみを扱う。
- Domain / Framework 表現間の形式変換（QUBO ↔ Ising, OpenQASM ↔ Qiskit 等）は
  ``qudas.model.graph.ConversionGraph`` が担い、責務を重複させない。
- ``APPROXIMATE`` や ``UNSUPPORTED`` と宣言された変換を無条件に自動適用しない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Type

from qudas.core.contract import (
    ContractViolationError,
    DataContract,
    check_contract_compatibility,
)
from qudas.model.schema import ConversionKind

from .artifacts import ArtifactBase, ClassicalArtifact, QuantumArtifact


@dataclass(frozen=True)
class ArtifactConversionSpec:
    """登録済み Artifact 変換のメタ情報と安全分類。"""

    from_type: Type[ArtifactBase]
    to_type: Type[ArtifactBase]
    kind: ConversionKind = ConversionKind.LOSSLESS
    name: Optional[str] = None
    notes: str = ""
    input_contract: Optional[DataContract] = None
    output_contract: Optional[DataContract] = None


class ArtifactConverterRegistry:
    """Artifact 間の変換を管理するレジストリ。

    例:
        QuantumArtifact -> ClassicalArtifact
        ClassicalArtifact -> QuantumArtifact（パラメータ生成など）
    """

    _registry: Dict[Tuple[Type[ArtifactBase], Type[ArtifactBase]], Callable] = {}
    _specs: Dict[
        Tuple[Type[ArtifactBase], Type[ArtifactBase]], ArtifactConversionSpec
    ] = {}

    @classmethod
    def register(
        cls,
        from_type: Type[ArtifactBase],
        to_type: Type[ArtifactBase],
        converter_fn: Callable[[ArtifactBase], ArtifactBase],
        *,
        kind: ConversionKind = ConversionKind.LOSSLESS,
        name: Optional[str] = None,
        notes: str = "",
        input_contract: Optional[DataContract] = None,
        output_contract: Optional[DataContract] = None,
        overwrite: bool = True,
    ) -> None:
        """変換関数を登録する。

        converter_fn:
            from_type の artifact を受け取り to_type の artifact を返す関数
        """
        if isinstance(kind, str):
            kind = ConversionKind(kind)
        key = (from_type, to_type)
        if key in cls._registry and not overwrite:
            raise ValueError(
                f"Ambiguous artifact converter registration for "
                f"{from_type.__name__} -> {to_type.__name__}"
            )
        cls._registry[key] = converter_fn
        cls._specs[key] = ArtifactConversionSpec(
            from_type=from_type,
            to_type=to_type,
            kind=kind,
            name=name or f"{from_type.__name__}->{to_type.__name__}",
            notes=notes,
            input_contract=input_contract,
            output_contract=output_contract,
        )

    @classmethod
    def unregister(
        cls,
        from_type: Type[ArtifactBase],
        to_type: Type[ArtifactBase],
    ) -> None:
        key = (from_type, to_type)
        cls._registry.pop(key, None)
        cls._specs.pop(key, None)

    @classmethod
    def can_convert(
        cls,
        from_type: Type[ArtifactBase],
        to_type: Type[ArtifactBase],
    ) -> bool:
        return (from_type, to_type) in cls._registry

    @classmethod
    def get_spec(
        cls,
        from_type: Type[ArtifactBase],
        to_type: Type[ArtifactBase],
    ) -> Optional[ArtifactConversionSpec]:
        return cls._specs.get((from_type, to_type))

    @classmethod
    def list_specs(cls) -> List[ArtifactConversionSpec]:
        return list(cls._specs.values())

    @classmethod
    def convert(
        cls,
        artifact: ArtifactBase,
        to_type: Type[ArtifactBase],
    ) -> ArtifactBase:
        """artifact を to_type に変換する（既存互換入口）。

        - すでに to_type の場合はそのまま返す
        - 登録がなければ TypeError
        """
        if isinstance(artifact, to_type):
            return artifact

        key = (type(artifact), to_type)
        if key not in cls._registry:
            raise TypeError(
                f"No Artifact converter registered: {type(artifact).__name__} -> {to_type.__name__}"
            )

        spec = cls._specs.get(key)
        if spec is not None and spec.kind == ConversionKind.UNSUPPORTED:
            raise ContractViolationError(
                f"Artifact conversion {type(artifact).__name__} -> {to_type.__name__} is unsupported"
            )
        return cls._registry[key](artifact)

    @classmethod
    def safe_convert(
        cls,
        artifact: ArtifactBase,
        to_type: Type[ArtifactBase],
        *,
        allow_approximate: bool = False,
        target_contract: Optional[DataContract] = None,
    ) -> ArtifactBase:
        """安全分類（LOSSLESS / APPROXIMATE / UNSUPPORTED）と Contract を検証して変換する。

        Approximate 変換は無条件には適用しない（``allow_approximate=True`` が必須）。
        """
        if isinstance(artifact, to_type):
            if target_contract is not None:
                target_contract.assert_valid(artifact, context="artifact_safe_convert")
            return artifact

        key = (type(artifact), to_type)
        if key not in cls._registry:
            raise ContractViolationError(
                f"No Artifact converter registered: {type(artifact).__name__} -> {to_type.__name__}"
            )

        spec = cls._specs.get(key)
        if spec is not None:
            if spec.kind == ConversionKind.UNSUPPORTED:
                raise ContractViolationError(
                    f"Artifact conversion {type(artifact).__name__} -> {to_type.__name__} is unsupported"
                )
            if spec.kind == ConversionKind.APPROXIMATE and not allow_approximate:
                raise ContractViolationError(
                    f"Artifact conversion {type(artifact).__name__} -> {to_type.__name__} "
                    "is marked approximate and cannot be applied automatically without allow_approximate=True"
                )
            if spec.input_contract is not None:
                spec.input_contract.assert_valid(
                    artifact, context=f"artifact_converter:{spec.name}"
                )
                if getattr(artifact, "contract", None) is not None:
                    compat = check_contract_compatibility(
                        artifact.contract,  # type: ignore[arg-type]
                        spec.input_contract,
                        allow_approximate=allow_approximate,
                    )
                    if not compat.compatible:
                        raise ContractViolationError("; ".join(compat.errors))

        converted = cls._registry[key](artifact)
        if not isinstance(converted, to_type):
            raise TypeError(
                f"Converter for {key[0].__name__} -> {to_type.__name__} returned "
                f"{type(converted).__name__}"
            )

        if spec is not None and spec.output_contract is not None:
            if getattr(converted, "contract", None) is None:
                converted.contract = spec.output_contract
            spec.output_contract.assert_valid(
                converted, context=f"artifact_converter_out:{spec.name}"
            )

        if target_contract is not None:
            target_contract.assert_valid(
                converted, context="artifact_safe_convert_target"
            )

        return converted


__all__ = [
    "ArtifactConversionSpec",
    "ArtifactConverterRegistry",
]
