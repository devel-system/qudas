"""変換の可否・制約を表すレポート。"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from .schema import ConversionKind


class ConversionError(ValueError):
    """変換不能または不正な変換要求。"""

    def __init__(self, message: str, report: Optional["ConversionReport"] = None):
        super().__init__(message)
        self.report = report


@dataclass
class ConversionReport:
    kind: ConversionKind
    source: str
    target: str
    success: bool
    message: str = ""
    constraints: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def semantic_equivalence(self) -> str:
        """意味保存レベルを返す。

        ``"exact_energy"`` / ``"constant_shift_only"`` / ``"problem_level"`` /
        ``"approximate"`` / ``"unsupported"`` を区別する。
        """
        explicit = self.details.get("semantic_equivalence")
        if explicit:
            return str(explicit)
        if self.kind == ConversionKind.LOSSLESS:
            return "exact_energy"
        if self.kind == ConversionKind.PROBLEM_LEVEL:
            return "problem_level"
        if self.kind == ConversionKind.APPROXIMATE:
            return "approximate"
        return "unsupported"

    @property
    def preserves_energy(self) -> bool:
        """絶対エネルギー値を厳密に保存するか。"""
        if "energy_lossless" in self.details:
            return bool(self.details["energy_lossless"])
        if "exact_energy_preserved" in self.details:
            return bool(self.details["exact_energy_preserved"])
        return self.kind == ConversionKind.LOSSLESS and self.success

    @property
    def preserves_argmin(self) -> bool:
        """最適解集合 (argmin) を保存するか（定数シフトのみは True）。"""
        if "argmin_preserved" in self.details:
            return bool(self.details["argmin_preserved"])
        if "optimal_solution_preserved" in self.details:
            return bool(self.details["optimal_solution_preserved"])
        return (
            self.semantic_equivalence in ("exact_energy", "constant_shift_only")
            and self.success
        )

    @property
    def is_constant_shift_only(self) -> bool:
        """一般近似 (APPROXIMATE) と区別し、定数シフトのみの変化か判定する。"""
        return self.semantic_equivalence == "constant_shift_only"

    @property
    def constant_offset_dropped(self) -> float:
        """経路全体で失われた正味定数項 (E_source - E_target)。"""
        return float(self.details.get("constant_offset_dropped", 0.0) or 0.0)

    @property
    def losses(self) -> List[Dict[str, Any]]:
        """変換経路全体で追跡された情報損失イベント一覧。"""
        return list(self.details.get("losses") or [])

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["kind"] = (
            self.kind.value if isinstance(self.kind, ConversionKind) else self.kind
        )
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversionReport":
        kind = data.get("kind", ConversionKind.UNSUPPORTED)
        if isinstance(kind, str):
            kind = ConversionKind(kind)
        return cls(
            kind=kind,
            source=data.get("source", ""),
            target=data.get("target", ""),
            success=bool(data.get("success", False)),
            message=data.get("message", ""),
            constraints=list(data.get("constraints") or []),
            details=dict(data.get("details") or {}),
        )

    @classmethod
    def unsupported(
        cls,
        source: str,
        target: str,
        message: str,
        constraints: Optional[List[str]] = None,
    ) -> "ConversionReport":
        return cls(
            kind=ConversionKind.UNSUPPORTED,
            source=source,
            target=target,
            success=False,
            message=message,
            constraints=constraints or [],
        )
