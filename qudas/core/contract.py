"""3階層統一 I/O Contract（Application / Algorithm / Framework）の共通契約。

既存の `AlgorithmSpec.input_schema` / `output_schema`、
`QdPipelineModel.input_schema` / `output_schema`、
および `ArtifactBase` / `ConversionGraph` / `ArtifactConverterRegistry` と責務を重複させず、
静的DAG互換検証・実行時検証・JSONスキーマ双方向復元を接続する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)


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


def _resolve_safe_type(type_name: str) -> Optional[Type[Any]]:
    """既知の組み込み型・Qudas公開型のみを安全に解決する（任意importは禁止）。"""
    builtins_map: Dict[str, Type[Any]] = {
        "dict": dict,
        "list": list,
        "tuple": tuple,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "set": set,
    }
    if type_name in builtins_map:
        return builtins_map[type_name]

    if type_name == "ndarray":
        import numpy as np

        return np.ndarray

    # Qudas 型は循環 import 回避のため遅延参照
    if type_name in (
        "QdProblem",
        "OptimizationProblem",
        "BinaryOptimizationProblem",
        "MaxCutProblem",
        "KnapsackProblem",
        "TSPProblem",
        "HamiltonianProblem",
        "AmplitudeEstimationProblem",
        "QuantumKernelProblem",
        "BlackBoxBinaryProblem",
    ):
        from qudas.problem import (
            AmplitudeEstimationProblem,
            BinaryOptimizationProblem,
            BlackBoxBinaryProblem,
            HamiltonianProblem,
            KnapsackProblem,
            MaxCutProblem,
            OptimizationProblem,
            QdProblem,
            QuantumKernelProblem,
            TSPProblem,
        )

        return {
            "QdProblem": QdProblem,
            "OptimizationProblem": OptimizationProblem,
            "BinaryOptimizationProblem": BinaryOptimizationProblem,
            "MaxCutProblem": MaxCutProblem,
            "KnapsackProblem": KnapsackProblem,
            "TSPProblem": TSPProblem,
            "HamiltonianProblem": HamiltonianProblem,
            "AmplitudeEstimationProblem": AmplitudeEstimationProblem,
            "QuantumKernelProblem": QuantumKernelProblem,
            "BlackBoxBinaryProblem": BlackBoxBinaryProblem,
        }[type_name]

    if type_name == "QdExperimentResult":
        from qudas.result.common import QdExperimentResult

        return QdExperimentResult

    if type_name in ("ArtifactBase", "QuantumArtifact", "ClassicalArtifact"):
        from qudas.pipeline.artifacts import (
            ArtifactBase,
            ClassicalArtifact,
            QuantumArtifact,
        )

        return {
            "ArtifactBase": ArtifactBase,
            "QuantumArtifact": QuantumArtifact,
            "ClassicalArtifact": ClassicalArtifact,
        }[type_name]

    if type_name in (
        "QdGateInput",
        "QdGateOutput",
        "QdAlgorithmIR",
        "QdGateBlock",
    ):
        from qudas.gate import QdAlgorithmIR, QdGateBlock, QdGateInput, QdGateOutput

        return {
            "QdGateInput": QdGateInput,
            "QdGateOutput": QdGateOutput,
            "QdAlgorithmIR": QdAlgorithmIR,
            "QdGateBlock": QdGateBlock,
        }[type_name]

    if type_name in (
        "QdAnnealingInput",
        "QdAnnealingOutput",
        "QdAnnealingIR",
        "QdAnnealingBlock",
    ):
        from qudas.annealing import (
            QdAnnealingBlock,
            QdAnnealingIR,
            QdAnnealingInput,
            QdAnnealingOutput,
        )

        return {
            "QdAnnealingInput": QdAnnealingInput,
            "QdAnnealingOutput": QdAnnealingOutput,
            "QdAnnealingIR": QdAnnealingIR,
            "QdAnnealingBlock": QdAnnealingBlock,
        }[type_name]

    return None


def _is_artifact_instance(value: Any) -> bool:
    return (
        hasattr(value, "data")
        and hasattr(value, "metadata")
        and any(cls.__name__ == "ArtifactBase" for cls in type(value).__mro__)
    )


def _find_non_finite_numeric(value: Any, path: str = "$") -> Optional[str]:
    """NaN / Inf を含む数値を再帰検出し、検出した箇所の文字列表現を返す。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return f"{path}={value!r}"
        return None
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            import numpy as np

            arr = np.asarray(value)
            if np.issubdtype(arr.dtype, np.number):
                if not bool(np.all(np.isfinite(arr))):
                    return f"{path} contains NaN or Inf"
                return None
            if arr.dtype == object:
                for idx, elem in np.ndenumerate(arr):
                    hit = _find_non_finite_numeric(elem, f"{path}{list(idx)}")
                    if hit:
                        return hit
                return None
        except Exception:  # noqa: BLE001
            pass
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            hit = _find_non_finite_numeric(item, f"{path}[{idx}]")
            if hit:
                return hit
        return None
    if isinstance(value, dict):
        for k, v in value.items():
            hit = _find_non_finite_numeric(v, f"{path}.{k}")
            if hit:
                return hit
        return None
    if hasattr(value, "qubo") and hasattr(value, "offset"):
        hit = _find_non_finite_numeric(getattr(value, "offset"), f"{path}.offset")
        if hit:
            return hit
        return _find_non_finite_numeric(getattr(value, "qubo"), f"{path}.qubo")
    return None


def _infer_shape_and_dtype(
    value: Any,
) -> Tuple[Optional[Tuple[int, ...]], Optional[str], bool]:
    """値の (shape, dtype, ragged) を推定する。dict 等の非配列では shape=None。"""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            shape = tuple(int(d) for d in value.shape)
            return shape, str(value.dtype), False
        except Exception:  # noqa: BLE001
            pass

    if isinstance(value, bool):
        return (), "bool", False
    if isinstance(value, int):
        return (), "int", False
    if isinstance(value, float):
        return (), "float", False
    if isinstance(value, str):
        return (), "str", False
    if isinstance(value, dict):
        return None, "dict", False

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return (0,), None, False
        if all(isinstance(item, (list, tuple)) for item in value):
            sub_shapes = []
            sub_dtypes = set()
            for item in value:
                s, dt, ragged = _infer_shape_and_dtype(item)
                if ragged or s is None:
                    return None, None, True
                sub_shapes.append(s)
                if dt is not None:
                    sub_dtypes.add(dt)
            first = sub_shapes[0]
            if any(s != first for s in sub_shapes[1:]):
                return None, None, True
            dtype = next(iter(sub_dtypes)) if len(sub_dtypes) == 1 else None
            return (len(value),) + first, dtype, False

        # 1次元シーケンス
        if any(isinstance(item, (list, tuple)) for item in value):
            return None, None, True
        item_dtypes = set()
        for item in value:
            _, dt, _ = _infer_shape_and_dtype(item)
            if dt is not None:
                item_dtypes.add(dt)
        dtype = next(iter(item_dtypes)) if len(item_dtypes) == 1 else None
        if item_dtypes == {"int", "float"}:
            dtype = "float"
        return (len(value),), dtype, False

    return None, type(value).__name__, False


def _dtype_matches(expected: str, actual: Optional[str], value: Any) -> bool:
    exp = expected.lower()
    act = (actual or "").lower()
    if exp == act:
        return True
    if exp == "number":
        return act in ("int", "float", "int32", "int64", "float32", "float64", "number")
    if exp == "float":
        return act.startswith("float")
    if exp == "int":
        return act.startswith("int") or act.startswith("uint")
    if exp == "bool":
        return act == "bool" or act == "bool_"
    if exp == "str":
        return act in ("str", "str_") or act.startswith("<u")
    if exp == "ndarray":
        return hasattr(value, "shape") and hasattr(value, "dtype")
    if exp == "dict":
        return isinstance(value, dict)
    if exp == "list":
        return isinstance(value, list)
    return False


def _dtypes_statically_compatible(src_dtype: str, tgt_dtype: str) -> bool:
    s = src_dtype.lower()
    t = tgt_dtype.lower()
    if s == t:
        return True
    if t == "number" and (
        s in ("int", "float", "number") or s.startswith(("int", "float", "uint"))
    ):
        return True
    if t == "float" and s.startswith("float"):
        return True
    if t == "int" and (s.startswith("int") or s.startswith("uint")):
        return True
    if t == "bool" and s.startswith("bool"):
        return True
    return False


def _json_type_matches(value: Any, expected_type: Union[str, Sequence[str]]) -> bool:
    if isinstance(expected_type, (list, tuple)):
        return any(_json_type_matches(value, t) for t in expected_type)
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, (list, tuple))
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _validate_json_schema(
    value: Any, schema: Dict[str, Any], path: str = "$"
) -> List[str]:
    errors: List[str] = []
    if not isinstance(schema, dict):
        return errors

    expected_type = schema.get("type")
    if expected_type is not None and not _json_type_matches(value, expected_type):
        errors.append(
            f"Schema mismatch at {path}: expected type {expected_type}, got {type(value).__name__}"
        )
        return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(
            f"Schema violation at {path}: value {value!r} not in allowed enum {schema['enum']}"
        )

    if "anyOf" in schema and isinstance(schema["anyOf"], (list, tuple)):
        sub_schemas = [s for s in schema["anyOf"] if isinstance(s, dict)]
        if sub_schemas and not any(
            _validate_json_schema(value, s, path) == [] for s in sub_schemas
        ):
            errors.append(
                f"Schema violation at {path}: value does not satisfy anyOf constraints"
            )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and float(value) < float(schema["minimum"]):
            errors.append(
                f"Schema violation at {path}: {value} < minimum {schema['minimum']}"
            )
        if "maximum" in schema and float(value) > float(schema["maximum"]):
            errors.append(
                f"Schema violation at {path}: {value} > maximum {schema['maximum']}"
            )

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(
                f"Schema violation at {path}: length {len(value)} < minLength {schema['minLength']}"
            )
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append(
                f"Schema violation at {path}: length {len(value)} > maxLength {schema['maxLength']}"
            )

    if isinstance(value, (list, tuple)):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(
                f"Schema violation at {path}: len {len(value)} < minItems {schema['minItems']}"
            )
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(
                f"Schema violation at {path}: len {len(value)} > maxItems {schema['maxItems']}"
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(
                    _validate_json_schema(item, item_schema, f"{path}[{idx}]")
                )

    if isinstance(value, dict):
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            errors.append(
                f"Schema violation at {path}: properties count {len(value)} < minProperties {schema['minProperties']}"
            )
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for k in req:
            if k not in value:
                errors.append(f"Schema violation at {path}: missing required key {k!r}")
        if schema.get("additionalProperties") is False and props:
            extra = sorted(set(value.keys()) - set(props.keys()))
            if extra:
                errors.append(f"Schema violation at {path}: unexpected keys {extra}")
        for k, prop_schema in props.items():
            if k in value and isinstance(prop_schema, dict):
                errors.extend(
                    _validate_json_schema(value[k], prop_schema, f"{path}.{k}")
                )

    return errors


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
    shape : tuple[int | None, ...] | None
        期待する配列・テンソル形状（``None`` 要素は可変長次元）。
    ndim : int | None
        期待する次元数（``shape`` 指定時は自動設定）。
    dtype : str | None
        期待するデータ型名（例: ``"float"``, ``"int"``, ``"number"``, ``"float64"``）。
    role : str | None
        データの意味・役割（例: ``"problem_input"``, ``"variational_params"``）。
    unit : str | None
        値の単位（例: ``"seconds"``, ``"radians"``, ``"energy"``, ``"cut_weight"``）。
    required : bool
        入力／出力が必須かどうか。``False`` の場合は省略（``None``）を許容。
    variable_order : str | tuple[str, ...] | None
        変数順序規約または明示変数リスト。
    bit_order : str | None
        ビット順序規約（例: ``"little_endian"``, ``"big_endian"``, ``"variable_keyed"``）。
    schema_version : str
        Contract スキーマバージョン（major 一致を検証）。
    conversion_format : str | None
        ``ConversionGraph`` 上の形式 ID（例: ``"qubo"``, ``"dimod_bqm"``, ``"qiskit"``）。
    artifact_type : type | str | None
        対応する ``ArtifactBase`` サブクラスまたはクラス名。
    converter_id : str | None
        対応する変換処理の識別子（任意コードは不可）。
    python_type_names : tuple[str, ...]
        JSON 復元時の Python 型名一覧（``python_types`` と自動同期）。
    """

    layer: IOLayer
    data_kind: str
    python_types: Tuple[Type[Any], ...] = ()
    required_attrs: Tuple[str, ...] = ()
    compatible_problem_ids: Tuple[str, ...] = ()
    semantics: Dict[str, Any] = field(default_factory=dict)
    schema: Optional[Dict[str, Any]] = None
    allow_none: bool = False
    shape: Optional[Tuple[Optional[int], ...]] = None
    ndim: Optional[int] = None
    dtype: Optional[str] = None
    role: Optional[str] = None
    unit: Optional[str] = None
    required: bool = True
    variable_order: Optional[Union[str, Tuple[str, ...]]] = None
    bit_order: Optional[str] = None
    schema_version: str = "1.0.0"
    conversion_format: Optional[str] = None
    artifact_type: Optional[Union[Type[Any], str]] = None
    converter_id: Optional[str] = None
    python_type_names: Tuple[str, ...] = ()
    allow_nan: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.layer, str):
            object.__setattr__(self, "layer", IOLayer(self.layer))

        # python_types / python_type_names 同期
        py_types = tuple(self.python_types or ())
        py_names = tuple(self.python_type_names or ())
        if py_types and not py_names:
            py_names = tuple(t.__name__ for t in py_types)
        elif py_names and not py_types:
            resolved = []
            for name in py_names:
                t = _resolve_safe_type(name)
                if t is not None:
                    resolved.append(t)
            if len(resolved) == len(py_names):
                py_types = tuple(resolved)
        object.__setattr__(self, "python_types", py_types)
        object.__setattr__(self, "python_type_names", py_names)
        object.__setattr__(self, "required_attrs", tuple(self.required_attrs or ()))
        object.__setattr__(
            self, "compatible_problem_ids", tuple(self.compatible_problem_ids or ())
        )

        # shape / ndim 正規化
        if self.shape is not None:
            norm_shape = tuple(int(d) if d is not None else None for d in self.shape)
            object.__setattr__(self, "shape", norm_shape)
            if self.ndim is None:
                object.__setattr__(self, "ndim", len(norm_shape))
            elif int(self.ndim) != len(norm_shape):
                raise ValueError(
                    f"shape length {len(norm_shape)} disagrees with ndim={self.ndim}"
                )
        elif self.ndim is not None:
            if int(self.ndim) < 0:
                raise ValueError(f"ndim must be >= 0, got {self.ndim}")
            object.__setattr__(self, "ndim", int(self.ndim))

        # variable_order 正規化
        if isinstance(self.variable_order, list):
            object.__setattr__(self, "variable_order", tuple(self.variable_order))

        # artifact_type 解決
        if isinstance(self.artifact_type, str):
            resolved_art = _resolve_safe_type(self.artifact_type)
            if resolved_art is not None:
                object.__setattr__(self, "artifact_type", resolved_art)

        # semantics と明示フィールドを同期（既存 semantics を壊さない）
        sem = dict(self.semantics or {})
        bit_order = self.bit_order or sem.get("bit_order")
        var_order = (
            self.variable_order
            if self.variable_order is not None
            else sem.get("variable_order")
        )
        if isinstance(var_order, list):
            var_order = tuple(var_order)
        unit = self.unit if self.unit is not None else sem.get("unit")
        role = self.role if self.role is not None else sem.get("role")

        if bit_order is not None:
            sem["bit_order"] = bit_order
            object.__setattr__(self, "bit_order", bit_order)
        if var_order is not None:
            sem["variable_order"] = (
                list(var_order) if isinstance(var_order, tuple) else var_order
            )
            object.__setattr__(self, "variable_order", var_order)
        if unit is not None:
            sem["unit"] = unit
            object.__setattr__(self, "unit", unit)
        if role is not None:
            sem["role"] = role
            object.__setattr__(self, "role", role)

        object.__setattr__(self, "semantics", sem)

    @property
    def artifact_type_name(self) -> Optional[str]:
        if self.artifact_type is None:
            return None
        if isinstance(self.artifact_type, str):
            return self.artifact_type
        return self.artifact_type.__name__

    def validate(self, value: Any) -> List[str]:
        """値が契約を満たすか検証し、違反メッセージのリストを返す（空なら OK）。"""
        violations: List[str] = []
        if value is None:
            if not self.allow_none and self.required:
                violations.append(
                    f"Expected {self.data_kind} ({self.layer.value} layer), got None"
                )
            return violations

        # Artifact ラッパーの検証とアンラップ（artifact_type 指定時）
        target_value = value
        expects_artifact_container = (
            any(
                name in ("ArtifactBase", "QuantumArtifact", "ClassicalArtifact")
                for name in self.python_type_names
            )
            or self.data_kind == "artifact"
        )

        if _is_artifact_instance(value):
            if self.artifact_type is not None:
                art_cls = (
                    _resolve_safe_type(self.artifact_type)
                    if isinstance(self.artifact_type, str)
                    else self.artifact_type
                )
                if art_cls is not None and not isinstance(value, art_cls):
                    violations.append(
                        f"Expected artifact {art_cls.__name__}, got {type(value).__name__}"
                    )
                elif (
                    art_cls is None and type(value).__name__ != self.artifact_type_name
                ):
                    violations.append(
                        f"Expected artifact {self.artifact_type_name}, got {type(value).__name__}"
                    )

            # Artifact 自体に契約が付与されている場合は整合検証
            attached = getattr(value, "contract", None)
            if isinstance(attached, DataContract) and attached is not self:
                attached_expects_container = (
                    any(
                        name in ("ArtifactBase", "QuantumArtifact", "ClassicalArtifact")
                        for name in attached.python_type_names
                    )
                    or attached.data_kind == "artifact"
                )
                attached_errs = attached.validate(
                    value if attached_expects_container else value.data
                )
                violations.extend(attached_errs)
                if not expects_artifact_container:
                    compat = check_contract_compatibility(attached, self)
                    if not compat.compatible:
                        violations.extend(compat.errors)

            # Artifact metadata との意味衝突チェック
            meta = getattr(value, "metadata", {}) or {}
            if (
                self.bit_order
                and meta.get("bit_order")
                and meta["bit_order"] != self.bit_order
            ):
                violations.append(
                    f"Bit order mismatch: contract requires {self.bit_order!r}, "
                    f"artifact metadata has {meta['bit_order']!r}"
                )
            if self.unit and meta.get("unit") and meta["unit"] != self.unit:
                violations.append(
                    f"Unit mismatch: contract requires {self.unit!r}, "
                    f"artifact metadata has {meta['unit']!r}"
                )

            if not expects_artifact_container:
                target_value = value.data
                if target_value is None and not self.allow_none and self.required:
                    violations.append(
                        f"Artifact {type(value).__name__} has None data for {self.data_kind}"
                    )
                    return violations
        elif self.artifact_type is not None and not expects_artifact_container:
            violations.append(
                f"Expected Artifact ({self.artifact_type_name}) for {self.data_kind}, "
                f"got {type(value).__name__}"
            )
            return violations

        # Python 型検査
        if self.python_types:
            if not isinstance(target_value, self.python_types):
                expected = ", ".join(t.__name__ for t in self.python_types)
                violations.append(
                    f"Expected instance of ({expected}) for {self.data_kind}, "
                    f"got {type(target_value).__name__}"
                )
        elif self.python_type_names:
            mro_names = {cls.__name__ for cls in type(target_value).__mro__}
            if not (mro_names & set(self.python_type_names)):
                violations.append(
                    f"Expected type in {list(self.python_type_names)} for {self.data_kind}, "
                    f"got {type(target_value).__name__}"
                )

        # ダックタイピング属性検査
        for attr in self.required_attrs:
            if not hasattr(target_value, attr):
                violations.append(
                    f"{type(target_value).__name__} is missing required attribute {attr!r} "
                    f"for {self.data_kind}"
                )

        # Problem ID 検査
        if self.compatible_problem_ids and "*" not in self.compatible_problem_ids:
            pid = getattr(target_value, "problem_id", None)
            if pid is None:
                violations.append(
                    f"{type(target_value).__name__} does not define 'problem_id' "
                    f"(allowed={list(self.compatible_problem_ids)})"
                )
            elif pid not in self.compatible_problem_ids:
                violations.append(
                    f"Problem {pid!r} is not compatible with contract "
                    f"(allowed={list(self.compatible_problem_ids)})"
                )

        # Problem 自身が validate() を持つ場合は内容検証も連携する
        if self.data_kind.endswith("_problem") and callable(
            getattr(target_value, "validate", None)
        ):
            prob_errors = target_value.validate()
            for err in prob_errors:
                violations.append(f"Problem validation error: {err}")

        # 形状・次元・dtype 検査
        if self.shape is not None or self.ndim is not None or self.dtype is not None:
            actual_shape, actual_dtype, ragged = _infer_shape_and_dtype(target_value)
            if ragged and (
                self.shape is not None or (self.ndim is not None and self.ndim > 1)
            ):
                violations.append(
                    f"Ragged nested sequence cannot satisfy shape={self.shape} / ndim={self.ndim}"
                )
            else:
                if self.ndim is not None:
                    if actual_shape is None or len(actual_shape) != self.ndim:
                        got_ndim = (
                            len(actual_shape) if actual_shape is not None else None
                        )
                        violations.append(
                            f"Dimension mismatch for {self.data_kind}: expected ndim={self.ndim}, got {got_ndim}"
                        )
                if self.shape is not None:
                    if actual_shape is None:
                        violations.append(
                            f"Shape mismatch for {self.data_kind}: expected shape={self.shape}, "
                            f"got non-array {type(target_value).__name__}"
                        )
                    elif len(actual_shape) != len(self.shape):
                        violations.append(
                            f"Shape rank mismatch for {self.data_kind}: expected {self.shape}, got {actual_shape}"
                        )
                    else:
                        for idx, (exp_d, act_d) in enumerate(
                            zip(self.shape, actual_shape)
                        ):
                            if exp_d is not None and act_d != exp_d:
                                violations.append(
                                    f"Shape mismatch at axis {idx} for {self.data_kind}: "
                                    f"expected {self.shape}, got {actual_shape}"
                                )
                                break
            if self.dtype is not None:
                if not _dtype_matches(self.dtype, actual_dtype, target_value):
                    violations.append(
                        f"Dtype mismatch for {self.data_kind}: expected {self.dtype!r}, "
                        f"got {actual_dtype!r}"
                    )

        # 非有限数値（NaN / Infinity）の拒否（allow_nan=True 明示時を除く）
        allow_nan_effective = bool(self.allow_nan or self.semantics.get("allow_nan"))
        if not allow_nan_effective:
            numeric_dtype = (self.dtype or "").lower() in (
                "float",
                "float32",
                "float64",
                "number",
                "int",
                "int32",
                "int64",
                "integer",
                "ndarray",
            )
            numeric_kind = self.data_kind in (
                "qubo_model",
                "ising_model",
                "qubo",
                "ising",
            )
            if numeric_dtype or numeric_kind:
                non_finite = _find_non_finite_numeric(target_value)
                if non_finite is not None:
                    violations.append(
                        f"Non-finite numeric value (NaN/Inf) not allowed for {self.data_kind}: {non_finite}"
                    )

        # 実験結果オブジェクト（QdExperimentResult 等）のスキーマ・数値有限性検証
        if (
            self.data_kind == "experiment_result"
            and not isinstance(target_value, dict)
            and hasattr(target_value, "status")
        ):
            res_status = getattr(target_value, "status", None)
            if res_status not in ("ok", "error"):
                violations.append(
                    f"Invalid experiment_result status {res_status!r}: expected 'ok' or 'error'"
                )
            for num_attr in (
                "problem_objective",
                "objective_value",
                "minimized_energy",
            ):
                val = getattr(target_value, num_attr, None)
                if val is not None:
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        violations.append(
                            f"experiment_result.{num_attr} must be number or None, got {type(val).__name__}"
                        )
                    elif not math.isfinite(float(val)):
                        violations.append(
                            f"experiment_result.{num_attr} must be finite, got {val!r}"
                        )
            res_sense = getattr(target_value, "sense", None)
            if res_sense is not None and res_sense not in (
                "maximize",
                "minimize",
                "estimate",
                "none",
            ):
                violations.append(
                    f"Invalid experiment_result sense {res_sense!r}: expected 'maximize', 'minimize', 'estimate', or 'none'"
                )

        # 意味・単位・ビット順序・変数順序・スキーマバージョンの検査
        if self.unit:
            val_unit = None
            if isinstance(target_value, dict) and "unit" in target_value:
                val_unit = target_value["unit"]
            elif hasattr(target_value, "unit"):
                val_unit = getattr(target_value, "unit", None)
            if val_unit is not None and val_unit != self.unit:
                violations.append(
                    f"Unit mismatch for {self.data_kind}: expected {self.unit!r}, got {val_unit!r}"
                )

        if self.bit_order:
            val_bit_order = None
            if isinstance(target_value, dict) and "bit_order" in target_value:
                val_bit_order = target_value["bit_order"]
            elif isinstance(getattr(target_value, "provenance", None), dict):
                val_bit_order = target_value.provenance.get("bit_order")
            if val_bit_order is not None and val_bit_order != self.bit_order:
                violations.append(
                    f"Bit order mismatch for {self.data_kind}: expected {self.bit_order!r}, got {val_bit_order!r}"
                )
            results_map = getattr(target_value, "results", None)
            if isinstance(results_map, dict):
                for blk_name, blk_val in results_map.items():
                    if isinstance(blk_val, dict) and blk_val.get("bit_order"):
                        if blk_val["bit_order"] != self.bit_order:
                            violations.append(
                                f"Bit order mismatch for {self.data_kind} block {blk_name!r}: "
                                f"expected {self.bit_order!r}, got {blk_val['bit_order']!r}"
                            )

        if isinstance(self.variable_order, tuple):
            actual_vars: Optional[List[Any]] = None
            if hasattr(target_value, "variables"):
                actual_vars = list(getattr(target_value, "variables", []))
            elif (
                isinstance(target_value, dict)
                and target_value.get("variable_order") is not None
            ):
                actual_vars = list(target_value["variable_order"])
            elif (
                isinstance(getattr(target_value, "provenance", None), dict)
                and target_value.provenance.get("variable_order") is not None
            ):
                actual_vars = list(target_value.provenance["variable_order"])
            if actual_vars is not None and actual_vars != list(self.variable_order):
                violations.append(
                    f"Variable order mismatch for {self.data_kind}: expected {list(self.variable_order)}, got {actual_vars}"
                )

        fixed_sense = self.semantics.get("objective_sense")
        if fixed_sense in ("maximize", "minimize") and hasattr(target_value, "sense"):
            actual_sense = getattr(target_value, "sense")
            if actual_sense != fixed_sense:
                violations.append(
                    f"Objective sense mismatch: expected {fixed_sense!r}, got {actual_sense!r}"
                )

        if isinstance(target_value, dict) and "schema_version" in target_value:
            actual_sv = str(target_value["schema_version"])
            if actual_sv.split(".")[0] != self.schema_version.split(".")[0]:
                violations.append(
                    f"Schema version mismatch: expected major {self.schema_version.split('.')[0]}.x, got {actual_sv}"
                )

        # JSON Schema 検証（dict / array / primitive 向け）
        if self.schema is not None and (
            isinstance(target_value, (dict, list, tuple, str, int, float, bool))
        ):
            violations.extend(_validate_json_schema(target_value, self.schema))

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

    def is_compatible_with(
        self,
        target: "DataContract",
        *,
        allow_approximate: bool = False,
        allow_problem_level: bool = False,
        allow_conversion: bool = True,
    ) -> "ContractCompatibilityReport":
        """本 Contract（出力側）が ``target`` （入力側）へ接続可能か検証する。"""
        return check_contract_compatibility(
            self,
            target,
            allow_approximate=allow_approximate,
            allow_problem_level=allow_problem_level,
            allow_conversion=allow_conversion,
        )

    def to_schema_dict(self) -> Dict[str, Any]:
        """既存 ``input_schema`` / ``output_schema`` へそのまま埋め込める辞書形式へ変換する。"""
        if self.schema is not None:
            base: Dict[str, Any] = dict(self.schema)
            has_explicit_schema = True
        else:
            inferred_type = "object"
            tset = set(self.python_type_names)
            if tset and tset <= {"list", "tuple", "ndarray"}:
                inferred_type = "array"
            elif tset and tset <= {"int"}:
                inferred_type = "integer"
            elif tset and tset <= {"int", "float"}:
                inferred_type = "number"
            elif tset == {"str"}:
                inferred_type = "string"
            elif tset == {"bool"}:
                inferred_type = "boolean"
            base = {"type": inferred_type}
            has_explicit_schema = False

        contract_meta: Dict[str, Any] = {
            "layer": self.layer.value,
            "data_kind": self.data_kind,
            "allow_none": self.allow_none,
            "required": self.required,
            "schema_version": self.schema_version,
        }
        if has_explicit_schema:
            contract_meta["explicit_schema"] = True
        if self.python_type_names:
            contract_meta["python_types"] = list(self.python_type_names)
        if self.required_attrs:
            contract_meta["required_attrs"] = list(self.required_attrs)
        if self.compatible_problem_ids:
            contract_meta["compatible_problem_ids"] = list(self.compatible_problem_ids)
        if self.shape is not None:
            contract_meta["shape"] = list(self.shape)
        if self.ndim is not None:
            contract_meta["ndim"] = self.ndim
        if self.dtype is not None:
            contract_meta["dtype"] = self.dtype
        if self.role is not None:
            contract_meta["role"] = self.role
        if self.unit is not None:
            contract_meta["unit"] = self.unit
        if self.variable_order is not None:
            contract_meta["variable_order"] = (
                list(self.variable_order)
                if isinstance(self.variable_order, tuple)
                else self.variable_order
            )
        if self.bit_order is not None:
            contract_meta["bit_order"] = self.bit_order
        if self.conversion_format is not None:
            contract_meta["conversion_format"] = self.conversion_format
        if self.artifact_type_name is not None:
            contract_meta["artifact_type"] = self.artifact_type_name
        if self.converter_id is not None:
            contract_meta["converter_id"] = self.converter_id
        if self.allow_nan:
            contract_meta["allow_nan"] = True
        if self.semantics:
            contract_meta["semantics"] = dict(self.semantics)
        base["x-qudas-contract"] = contract_meta
        return base

    @classmethod
    def from_schema_dict(cls, data: Dict[str, Any]) -> "DataContract":
        """``to_schema_dict()`` または JSON Schema 辞書から ``DataContract`` を復元する。"""
        if not isinstance(data, dict):
            raise TypeError(f"schema dict must be a dict, got {type(data).__name__}")

        raw = dict(data)
        meta = dict(raw.pop("x-qudas-contract", None) or {})
        if meta.get("explicit_schema"):
            clean_schema: Optional[Dict[str, Any]] = raw if raw else None
        elif meta and raw.keys() <= {"type"}:
            clean_schema = None
        else:
            clean_schema = raw if raw else None

        layer_raw = meta.get("layer", IOLayer.ALGORITHM.value)
        layer = IOLayer(layer_raw) if not isinstance(layer_raw, IOLayer) else layer_raw

        data_kind = str(
            meta.get("data_kind") or raw.get("title") or raw.get("type") or "object"
        )

        type_names = tuple(str(t) for t in (meta.get("python_types") or ()))
        resolved_types: List[Type[Any]] = []
        for name in type_names:
            t = _resolve_safe_type(name)
            if t is not None:
                resolved_types.append(t)

        shape_raw = meta.get("shape")
        shape = (
            tuple(int(d) if d is not None else None for d in shape_raw)
            if shape_raw is not None
            else None
        )

        var_order_raw = meta.get("variable_order")
        var_order: Optional[Union[str, Tuple[str, ...]]]
        if isinstance(var_order_raw, list):
            var_order = tuple(str(v) for v in var_order_raw)
        elif var_order_raw is not None:
            var_order = str(var_order_raw)
        else:
            var_order = None

        return cls(
            layer=layer,
            data_kind=data_kind,
            python_types=(
                tuple(resolved_types) if len(resolved_types) == len(type_names) else ()
            ),
            python_type_names=type_names,
            required_attrs=tuple(str(a) for a in (meta.get("required_attrs") or ())),
            compatible_problem_ids=tuple(
                str(p) for p in (meta.get("compatible_problem_ids") or ())
            ),
            semantics=dict(meta.get("semantics") or {}),
            schema=clean_schema,
            allow_none=bool(meta.get("allow_none", False)),
            shape=shape,
            ndim=meta.get("ndim"),
            dtype=meta.get("dtype"),
            role=meta.get("role"),
            unit=meta.get("unit"),
            required=bool(meta.get("required", True)),
            variable_order=var_order,
            bit_order=meta.get("bit_order"),
            schema_version=str(meta.get("schema_version", "1.0.0")),
            conversion_format=meta.get("conversion_format"),
            artifact_type=meta.get("artifact_type"),
            converter_id=meta.get("converter_id"),
            allow_nan=bool(meta.get("allow_nan", False)),
        )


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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StepIOContract":
        if not isinstance(data, dict):
            raise TypeError("StepIOContract data must be a dict")
        if "input_schema" not in data or "output_schema" not in data:
            raise ValueError(
                "StepIOContract.from_dict requires 'input_schema' and 'output_schema'"
            )
        return cls(
            input_contract=DataContract.from_schema_dict(data["input_schema"]),
            output_contract=DataContract.from_schema_dict(data["output_schema"]),
        )


@dataclass
class ContractCompatibilityReport:
    """2つの DataContract 間の静的互換性および変換経路の検証結果。"""

    compatible: bool
    requires_conversion: bool = False
    conversion_mechanism: Optional[str] = (
        None  # "none" | "conversion_graph" | "artifact_registry"
    )
    conversion_kind: Optional[str] = (
        None  # "lossless" | "problem_level" | "approximate" | "unsupported"
    )
    conversion_path: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    preserves_energy: Optional[bool] = None
    preserves_argmin: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "compatible": self.compatible,
            "requires_conversion": self.requires_conversion,
            "conversion_mechanism": self.conversion_mechanism,
            "conversion_kind": self.conversion_kind,
            "conversion_path": list(self.conversion_path),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }
        if self.preserves_energy is not None:
            d["preserves_energy"] = self.preserves_energy
        if self.preserves_argmin is not None:
            d["preserves_argmin"] = self.preserves_argmin
        return d


def _types_compatible(src: DataContract, tgt: DataContract) -> bool:
    if not tgt.python_types and not tgt.python_type_names:
        return True
    if not src.python_types and not src.python_type_names:
        return True

    if src.python_types and tgt.python_types:
        for st in src.python_types:
            for tt in tgt.python_types:
                if issubclass(st, tt):
                    return True
        return False

    # 型名ベースのチェック（JSON復元時など）
    src_names = set(src.python_type_names)
    tgt_names = set(tgt.python_type_names)
    if src_names & tgt_names:
        return True
    # 既知サブクラス関係も解決して判定
    for sn in src_names:
        st = _resolve_safe_type(sn)
        if st is None:
            continue
        for tn in tgt_names:
            tt = _resolve_safe_type(tn)
            if tt is not None and issubclass(st, tt):
                return True
    return False


def _builtin_container_lacks_attrs(src: DataContract, tgt: DataContract) -> List[str]:
    if not tgt.required_attrs or not src.python_types:
        return []
    primitive_containers = (dict, list, tuple, set, str, int, float, bool)
    if all(issubclass(st, primitive_containers) for st in src.python_types):
        missing = [
            attr
            for attr in tgt.required_attrs
            if not any(hasattr(st, attr) for st in src.python_types)
        ]
        return missing
    return []


def _check_safe_conversion_path(
    source: DataContract,
    target: DataContract,
    *,
    allow_approximate: bool = False,
    allow_problem_level: bool = False,
    allow_conversion: bool = True,
    conversion_graph: Any = None,
) -> Optional[ContractCompatibilityReport]:
    """ArtifactConverterRegistry または ConversionGraph による変換経路を検証する。"""
    # 1. Artifact 変換 (ArtifactBase コンテナ間の責務)
    src_art = source.artifact_type_name
    tgt_art = target.artifact_type_name
    if src_art and tgt_art and src_art != tgt_art:
        from qudas.pipeline.converter import ArtifactConverterRegistry

        src_cls = (
            _resolve_safe_type(src_art)
            if isinstance(source.artifact_type, str)
            else source.artifact_type
        )
        tgt_cls = (
            _resolve_safe_type(tgt_art)
            if isinstance(target.artifact_type, str)
            else target.artifact_type
        )
        if src_cls is not None and tgt_cls is not None and issubclass(src_cls, tgt_cls):
            return ContractCompatibilityReport(
                compatible=True, requires_conversion=False
            )
        if (
            src_cls is not None
            and tgt_cls is not None
            and ArtifactConverterRegistry.can_convert(src_cls, tgt_cls)
        ):
            spec = ArtifactConverterRegistry.get_spec(src_cls, tgt_cls)
            kind_val = spec.kind.value if spec else "lossless"
            if kind_val == "unsupported":
                return ContractCompatibilityReport(
                    compatible=False,
                    requires_conversion=True,
                    conversion_mechanism="artifact_registry",
                    conversion_kind=kind_val,
                    errors=[
                        f"Artifact conversion {src_art} -> {tgt_art} is unsupported"
                    ],
                )
            if kind_val == "approximate" and not allow_approximate:
                return ContractCompatibilityReport(
                    compatible=False,
                    requires_conversion=True,
                    conversion_mechanism="artifact_registry",
                    conversion_kind=kind_val,
                    errors=[
                        f"Artifact conversion {src_art} -> {tgt_art} is approximate "
                        "and cannot be applied unconditionally without allow_approximate=True"
                    ],
                )
            if not allow_conversion:
                return ContractCompatibilityReport(
                    compatible=False,
                    requires_conversion=True,
                    conversion_mechanism="artifact_registry",
                    conversion_kind=kind_val,
                    errors=[
                        f"Artifact mismatch {src_art} -> {tgt_art}; "
                        "enable allow_conversion=True to apply registered artifact converter"
                    ],
                )
            warnings = (
                [f"Applying approximate artifact conversion {src_art} -> {tgt_art}"]
                if kind_val == "approximate"
                else []
            )
            return ContractCompatibilityReport(
                compatible=True,
                requires_conversion=True,
                conversion_mechanism="artifact_registry",
                conversion_kind=kind_val,
                conversion_path=[src_art, tgt_art],
                warnings=warnings,
            )

    # 2. Domain/Framework 形式変換 (ConversionGraph の責務)
    src_fmt = source.conversion_format
    tgt_fmt = target.conversion_format
    if src_fmt and tgt_fmt and src_fmt.lower() != tgt_fmt.lower():
        from qudas.exchange.capabilities import ensure_graph_initialized

        graph = conversion_graph or ensure_graph_initialized()
        report = graph.can_convert(src_fmt, tgt_fmt)
        if not report.success or report.kind.value == "unsupported":
            return ContractCompatibilityReport(
                compatible=False,
                requires_conversion=True,
                conversion_mechanism="conversion_graph",
                conversion_kind="unsupported",
                errors=[
                    f"Unsupported format conversion: {src_fmt!r} -> {tgt_fmt!r} "
                    f"({report.message})"
                ],
            )
        kind_val = report.kind.value
        formats = list((report.details or {}).get("formats") or [src_fmt, tgt_fmt])

        if kind_val == "approximate" and not allow_approximate:
            return ContractCompatibilityReport(
                compatible=False,
                requires_conversion=True,
                conversion_mechanism="conversion_graph",
                conversion_kind=kind_val,
                conversion_path=formats,
                errors=[
                    f"Approximate conversion {src_fmt!r} -> {tgt_fmt!r} "
                    f"(path={' -> '.join(formats)}) may alter semantics; "
                    "not applied automatically without allow_approximate=True"
                ],
            )
        if kind_val == "problem_level" and not allow_problem_level:
            return ContractCompatibilityReport(
                compatible=False,
                requires_conversion=True,
                conversion_mechanism="conversion_graph",
                conversion_kind=kind_val,
                conversion_path=formats,
                errors=[
                    f"Problem-level conversion {src_fmt!r} -> {tgt_fmt!r} "
                    "requires explicit problem semantics opt-in (allow_problem_level=True)"
                ],
            )
        if not allow_conversion:
            return ContractCompatibilityReport(
                compatible=False,
                requires_conversion=True,
                conversion_mechanism="conversion_graph",
                conversion_kind=kind_val,
                conversion_path=formats,
                errors=[
                    f"Format mismatch {src_fmt!r} -> {tgt_fmt!r}; safe {kind_val} "
                    f"path exists ({' -> '.join(formats)}), set allow_conversion=True on edge"
                ],
            )
        warnings = []
        if kind_val in ("approximate", "problem_level"):
            warnings.append(f"Using {kind_val} conversion {' -> '.join(formats)}")
        return ContractCompatibilityReport(
            compatible=True,
            requires_conversion=True,
            conversion_mechanism="conversion_graph",
            conversion_kind=kind_val,
            conversion_path=formats,
            warnings=warnings,
            preserves_energy=bool(
                (report.details or {}).get(
                    "exact_energy_preserved", kind_val == "lossless"
                )
            ),
            preserves_argmin=bool(
                (report.details or {}).get(
                    "optimal_solution_preserved", kind_val == "lossless"
                )
            ),
        )

    return None


def check_contract_compatibility(
    source: DataContract,
    target: DataContract,
    *,
    allow_approximate: bool = False,
    allow_problem_level: bool = False,
    allow_conversion: bool = True,
    conversion_graph: Any = None,
) -> ContractCompatibilityReport:
    """出力側 ``source`` Contract から入力側 ``target`` Contract への接続妥当性を検証する。"""
    errors: List[str] = []
    warnings: List[str] = []

    # スキーマバージョン（メジャー一致）
    src_major = source.schema_version.split(".")[0]
    tgt_major = target.schema_version.split(".")[0]
    if src_major != tgt_major:
        errors.append(
            f"Schema major version mismatch: {source.schema_version} vs {target.schema_version}"
        )

    # 明示的な変換経路（ArtifactConverterRegistry / ConversionGraph）がある場合を先に判定
    conv_report = _check_safe_conversion_path(
        source,
        target,
        allow_approximate=allow_approximate,
        allow_problem_level=allow_problem_level,
        allow_conversion=allow_conversion,
        conversion_graph=conversion_graph,
    )
    if conv_report is not None:
        # 変換経路があっても、単位・ビット順序・明示変数順序・Problem互換・エネルギー保存要件は必ず検査する
        if source.unit and target.unit and source.unit != target.unit:
            errors.append(
                f"Unit mismatch: source unit={source.unit!r} != target unit={target.unit!r}"
            )
        if (
            source.bit_order
            and target.bit_order
            and source.bit_order != target.bit_order
        ):
            errors.append(
                f"Bit order mismatch: source bit_order={source.bit_order!r} != target bit_order={target.bit_order!r}"
            )
        if (
            isinstance(source.variable_order, tuple)
            and isinstance(target.variable_order, tuple)
            and source.variable_order != target.variable_order
        ):
            errors.append(
                f"Variable order mismatch: source={source.variable_order!r} != target={target.variable_order!r}"
            )
        if target.compatible_problem_ids and "*" not in target.compatible_problem_ids:
            if (
                source.compatible_problem_ids
                and "*" not in source.compatible_problem_ids
            ):
                if not (
                    set(source.compatible_problem_ids)
                    & set(target.compatible_problem_ids)
                ):
                    errors.append(
                        f"Problem compatibility mismatch: source={list(source.compatible_problem_ids)}, "
                        f"target={list(target.compatible_problem_ids)}"
                    )
        require_exact_energy = bool(
            source.semantics.get("preserve_energy")
            or target.semantics.get("preserve_energy")
            or source.semantics.get("require_exact_energy")
            or target.semantics.get("require_exact_energy")
        )
        require_argmin_only = bool(
            (
                source.semantics.get("preserve_argmin")
                or target.semantics.get("preserve_argmin")
            )
            and not require_exact_energy
        )
        src_fmt_l = (source.conversion_format or "").lower()
        tgt_fmt_l = (target.conversion_format or "").lower()
        path_fmts = [str(f).lower() for f in (conv_report.conversion_path or [])]
        passes_through_qubo = (
            tgt_fmt_l == "qubo"
            or (len(path_fmts) > 2 and "qubo" in path_fmts[1:])
            or (
                conv_report.preserves_energy is False
                and conv_report.preserves_argmin is True
            )
        )
        if (
            require_exact_energy
            and passes_through_qubo
            and src_fmt_l
            in (
                "annealing_ir",
                "dimod_bqm",
                "ising",
                "pyqubo",
                "amplify",
                "sympy",
                "pulp",
            )
            and not allow_approximate
        ):
            errors.append(
                f"Exact energy preservation requested, but conversion path "
                f"{' -> '.join(path_fmts) or f'{src_fmt_l} -> {tgt_fmt_l}'} may drop constant offset "
                f"from {src_fmt_l!r}; use an offset-preserving path (e.g. 'annealing_ir'/'dimod_bqm') "
                "or enable allow_approximate=True"
            )
        elif require_argmin_only and passes_through_qubo:
            conv_report.warnings.append(
                f"Conversion path {' -> '.join(path_fmts)} preserves optimal solution (argmin) "
                "but may shift absolute energy by a constant offset"
            )
        conv_report.errors = errors + conv_report.errors
        if errors:
            conv_report.compatible = False
        return conv_report

    # 直接接続時の互換性検証
    if target.data_kind not in ("any", "*") and source.data_kind not in ("any", "*"):
        if source.data_kind != target.data_kind:
            errors.append(
                f"Data kind mismatch: source produces {source.data_kind!r}, "
                f"target expects {target.data_kind!r}"
            )

    if not _types_compatible(source, target):
        src_t = list(source.python_type_names) or [
            t.__name__ for t in source.python_types
        ]
        tgt_t = list(target.python_type_names) or [
            t.__name__ for t in target.python_types
        ]
        errors.append(
            f"Type mismatch: source {src_t} is incompatible with target {tgt_t}"
        )

    missing_attrs = _builtin_container_lacks_attrs(source, target)
    if missing_attrs:
        errors.append(
            f"Source type lacks required attributes {missing_attrs} expected by target"
        )

    if source.dtype and target.dtype:
        if not _dtypes_statically_compatible(source.dtype, target.dtype):
            errors.append(
                f"Dtype mismatch: source {source.dtype!r} != target {target.dtype!r}"
            )

    # 次元・形状
    if source.ndim is not None and target.ndim is not None:
        if source.ndim != target.ndim:
            errors.append(
                f"Dimension mismatch: source ndim={source.ndim} != target ndim={target.ndim}"
            )
    if source.shape is not None and target.shape is not None:
        if len(source.shape) != len(target.shape):
            errors.append(
                f"Shape rank mismatch: source {source.shape} != target {target.shape}"
            )
        else:
            for idx, (sd, td) in enumerate(zip(source.shape, target.shape)):
                if sd is not None and td is not None and sd != td:
                    errors.append(
                        f"Shape mismatch at axis {idx}: source {source.shape} != target {target.shape}"
                    )
                    break

    # 互換 Problem ID
    if target.compatible_problem_ids and "*" not in target.compatible_problem_ids:
        if source.compatible_problem_ids and "*" not in source.compatible_problem_ids:
            if not (
                set(source.compatible_problem_ids) & set(target.compatible_problem_ids)
            ):
                errors.append(
                    f"Problem compatibility mismatch: source={list(source.compatible_problem_ids)}, "
                    f"target={list(target.compatible_problem_ids)}"
                )

    # 意味・役割・単位・ビット順序・変数順序
    if (
        source.role
        and target.role
        and source.role != target.role
        and target.role != "any"
    ):
        errors.append(
            f"Semantic role mismatch: source role={source.role!r} != target role={target.role!r}"
        )

    if source.unit and target.unit and source.unit != target.unit:
        errors.append(
            f"Unit mismatch: source unit={source.unit!r} != target unit={target.unit!r}"
        )

    if source.bit_order and target.bit_order and source.bit_order != target.bit_order:
        errors.append(
            f"Bit order mismatch: source bit_order={source.bit_order!r} != target bit_order={target.bit_order!r}"
        )

    if source.variable_order is not None and target.variable_order is not None:
        if source.variable_order != target.variable_order:
            errors.append(
                f"Variable order mismatch: source={source.variable_order!r} != target={target.variable_order!r}"
            )

    src_sense = source.semantics.get("objective_sense")
    tgt_sense = target.semantics.get("objective_sense")
    if (
        src_sense in ("maximize", "minimize")
        and tgt_sense in ("maximize", "minimize")
        and src_sense != tgt_sense
    ):
        errors.append(
            f"Objective sense mismatch: source={src_sense!r} != target={tgt_sense!r}"
        )

    # Artifact コンテナ一致チェック（一方が Artifact を要求し他方が別 Artifact を出す場合）
    if (
        source.artifact_type_name
        and target.artifact_type_name
        and source.artifact_type_name != target.artifact_type_name
    ):
        src_cls = _resolve_safe_type(source.artifact_type_name)
        tgt_cls = _resolve_safe_type(target.artifact_type_name)
        if not (src_cls and tgt_cls and issubclass(src_cls, tgt_cls)):
            errors.append(
                f"Artifact mismatch: {source.artifact_type_name} != {target.artifact_type_name}"
            )

    # 任意入力と必須入力
    if source.allow_none and target.required and not target.allow_none:
        warnings.append(
            "Source contract allows None while target contract requires non-None value"
        )

    return ContractCompatibilityReport(
        compatible=len(errors) == 0,
        requires_conversion=False,
        conversion_mechanism="none",
        errors=errors,
        warnings=warnings,
    )


def make_problem_input_contract(
    compatible_problems: Sequence[str] = (),
    *,
    required_attrs: Sequence[str] = ("evaluate", "to_model"),
    semantics: Optional[Dict[str, Any]] = None,
    variable_order: Optional[Union[str, Sequence[str]]] = "problem.variables",
    bit_order: Optional[str] = None,
    role: str = "problem_input",
) -> DataContract:
    """最適化問題入力向けの標準 Algorithm 層 Contract を生成する。"""
    from qudas.problem.base import OptimizationProblem

    sem: Dict[str, Any] = {
        "variable_order": variable_order,
        "objective_sense": "problem.sense (maximize | minimize)",
    }
    if semantics:
        sem.update(semantics)
    vo = (
        tuple(variable_order)
        if isinstance(variable_order, (list, tuple))
        else variable_order
    )
    return DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind="optimization_problem",
        python_types=(OptimizationProblem,),
        required_attrs=tuple(required_attrs),
        compatible_problem_ids=tuple(compatible_problems),
        semantics=sem,
        role=role,
        variable_order=vo,
        bit_order=bit_order or sem.get("bit_order"),
        conversion_format="problem",
        schema={
            "type": "object",
            "description": "OptimizationProblem compatible with algorithm",
        },
    )


def make_typed_problem_contract(
    compatible_problems: Sequence[str] = (),
    *,
    data_kind: str = "qd_problem",
    python_types: Optional[Tuple[Type[Any], ...]] = None,
    required_attrs: Sequence[str] = ("validate", "to_dict"),
    semantics: Optional[Dict[str, Any]] = None,
    role: str = "problem_input",
) -> DataContract:
    """非組合せ最適化を含む汎用 Problem 向けの Algorithm 層 Contract を生成する。"""
    from qudas.problem.base import QdProblem

    sem: Dict[str, Any] = dict(semantics or {})
    return DataContract(
        layer=IOLayer.ALGORITHM,
        data_kind=data_kind,
        python_types=python_types if python_types is not None else (QdProblem,),
        required_attrs=tuple(required_attrs),
        compatible_problem_ids=tuple(compatible_problems),
        semantics=sem,
        role=role,
        schema={
            "type": "object",
            "description": f"QdProblem ({data_kind}) compatible with algorithm",
        },
    )


def make_experiment_result_contract(
    *,
    semantics: Optional[Dict[str, Any]] = None,
    role: str = "algorithm_result",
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
        role=role,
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


def make_qubo_contract(
    *,
    variable_order: Optional[Union[str, Sequence[str]]] = "problem.variables",
    unit: str = "energy",
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """Framework 層 QUBO 表現向け Contract を生成する。"""
    from qudas.annealing.ir import QdAnnealingIR

    sem = {
        "objective_sense": "minimize",
        "constant_term_policy": "QdAnnealingIR.offset / problem.constant",
    }
    if semantics:
        sem.update(semantics)
    vo = (
        tuple(variable_order)
        if isinstance(variable_order, (list, tuple))
        else variable_order
    )
    return DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="qubo_model",
        python_types=(dict, QdAnnealingIR),
        semantics=sem,
        role="framework_input",
        unit=unit,
        variable_order=vo,
        bit_order="variable_keyed",
        conversion_format="qubo",
    )


def make_ising_contract(
    *,
    unit: str = "energy",
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """Framework 層 Ising (SPIN) 表現向け Contract を生成する。"""
    sem = {"objective_sense": "minimize", "vartype": "SPIN"}
    if semantics:
        sem.update(semantics)
    return DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="ising_model",
        python_types=(dict,),
        semantics=sem,
        role="framework_input",
        unit=unit,
        bit_order="variable_keyed",
        conversion_format="ising",
        schema={
            "type": "object",
            "required": ["linear", "quadratic", "offset", "vartype"],
            "properties": {
                "linear": {"type": "object"},
                "quadratic": {"type": "object"},
                "offset": {"type": "number"},
                "vartype": {"type": "string", "enum": ["SPIN"]},
            },
        },
    )


def make_gate_input_contract(
    *,
    bit_order: str = "little_endian",
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """Framework 層 Gate Input (`QdGateInput`) 向け Contract。"""
    from qudas.gate.input import QdGateInput

    return DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="gate_input",
        python_types=(QdGateInput,),
        required_attrs=("blocks", "to_dict", "to_ir"),
        semantics=dict(semantics or {}),
        role="framework_input",
        bit_order=bit_order,
        conversion_format="gate_input",
    )


def make_gate_output_contract(
    *,
    bit_order: str = "little_endian",
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """Framework 層 Gate Output (`QdGateOutput`) 向け Contract。"""
    from qudas.gate.output import QdGateOutput

    return DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="gate_output",
        python_types=(QdGateOutput,),
        required_attrs=("results", "to_dict"),
        semantics=dict(semantics or {}),
        role="framework_output",
        bit_order=bit_order,
    )


def make_annealing_input_contract(
    *,
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """Framework 層 Annealing Input (`QdAnnealingInput`) 向け Contract。"""
    from qudas.annealing.input import QdAnnealingInput

    return DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="annealing_input",
        python_types=(QdAnnealingInput,),
        required_attrs=("blocks", "to_dict"),
        semantics=dict(semantics or {}),
        role="framework_input",
        bit_order="variable_keyed",
        conversion_format="annealing_input",
    )


def make_annealing_output_contract(
    *,
    semantics: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """Framework 層 Annealing Output (`QdAnnealingOutput`) 向け Contract。"""
    from qudas.annealing.output import QdAnnealingOutput

    return DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="annealing_output",
        python_types=(QdAnnealingOutput,),
        required_attrs=("results", "to_dict"),
        semantics=dict(semantics or {}),
        role="framework_output",
        bit_order="variable_keyed",
        unit="energy",
    )


def make_artifact_contract(
    data_kind: str,
    *,
    artifact_type: Union[Type[Any], str] = "ArtifactBase",
    layer: IOLayer = IOLayer.ALGORITHM,
    python_types: Tuple[Type[Any], ...] = (),
    shape: Optional[Tuple[Optional[int], ...]] = None,
    ndim: Optional[int] = None,
    dtype: Optional[str] = None,
    role: Optional[str] = None,
    unit: Optional[str] = None,
    bit_order: Optional[str] = None,
    variable_order: Optional[Union[str, Tuple[str, ...]]] = None,
    semantics: Optional[Dict[str, Any]] = None,
    schema: Optional[Dict[str, Any]] = None,
) -> DataContract:
    """``ArtifactBase`` に載せるデータの標準 Contract を生成する。"""
    return DataContract(
        layer=layer,
        data_kind=data_kind,
        python_types=python_types,
        shape=shape,
        ndim=ndim,
        dtype=dtype,
        role=role,
        unit=unit,
        bit_order=bit_order,
        variable_order=variable_order,
        artifact_type=artifact_type,
        semantics=dict(semantics or {}),
        schema=schema,
    )


__all__ = [
    "IOLayer",
    "ContractViolationError",
    "DataContract",
    "StepIOContract",
    "ContractCompatibilityReport",
    "check_contract_compatibility",
    "make_problem_input_contract",
    "make_typed_problem_contract",
    "make_experiment_result_contract",
    "make_qubo_contract",
    "make_ising_contract",
    "make_gate_input_contract",
    "make_gate_output_contract",
    "make_annealing_input_contract",
    "make_annealing_output_contract",
    "make_artifact_contract",
]
