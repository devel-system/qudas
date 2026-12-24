"""実 Provider / SDK ジョブメタデータの共通正規化境界。

IBM Quantum / Qiskit Runtime、Fixstars Amplify、dimod / neal 等の
ローカルオブジェクト・公開仕様辞書・匿名化 Fixture から、
共通 `QdExperimentResult` と整合するメタデータを抽出する。

設計制約:
- 外部クラウドへのジョブ送信・ネットワーク通信・認証情報参照を一切行わない。
- 未提供のメタデータ（queue時間・QPU時間・時刻等）は ``None`` として保持し、推測・補完しない。
- トークン・APIキー・パスワード等の秘密情報キーは保存前に自動除去する。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import math
from typing import Any, Dict, Optional

from .common import QdExperimentResult, ResourceInfo, TimingBreakdown

_SECRET_SUBSTRINGS = (
    "token",
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "authorization",
    "credential",
)


def _is_secret_key(key: str) -> bool:
    low = str(key).lower()
    return any(tok in low for tok in _SECRET_SUBSTRINGS)


def _sanitize_value(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_secret_key(str(k)):
                cleaned[str(k)] = "<redacted>"
            else:
                cleaned[str(k)] = _sanitize_value(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, timedelta):
        return float(obj.total_seconds())
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _call_if_callable(obj: Any, attr: str, default: Any = None) -> Any:
    val = getattr(obj, attr, default)
    if callable(val):
        try:
            return val()
        except Exception:  # noqa: BLE001
            return default
    return val


def _to_iso_or_none(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, str):
        text = val.strip()
        return text if text else None
    return str(val)


def _to_seconds_or_none(val: Any, *, unit: str = "s") -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, timedelta):
        sec = float(val.total_seconds())
        return sec if math.isfinite(sec) else None
    if isinstance(val, (int, float)):
        num = float(val)
        if not math.isfinite(num):
            return None
        if unit == "ns":
            return num / 1e9
        if unit == "ms":
            return num / 1e3
        return num
    return None


def _to_int_or_none(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float) and math.isfinite(val):
        return int(val)
    if hasattr(val, "item") and callable(val.item):
        try:
            item = val.item()
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                return int(item)
        except Exception:  # noqa: BLE001
            return None
    return None


def _normalize_status(raw_status: Any) -> Optional[str]:
    if raw_status is None:
        return None
    if hasattr(raw_status, "name"):
        text = str(raw_status.name)
    elif hasattr(raw_status, "value") and isinstance(raw_status.value, str):
        text = str(raw_status.value)
    else:
        text = str(raw_status)
    text = text.strip()
    if not text:
        return None
    upper = text.upper()
    if upper in ("DONE", "COMPLETED", "SUCCESS", "OK", "FINISHED"):
        return "DONE"
    if upper in ("ERROR", "FAILED", "FAILURE"):
        return "ERROR"
    if upper in ("CANCELLED", "CANCELED", "ABORTED"):
        return "CANCELLED"
    if upper in ("RUNNING", "EXECUTING", "IN_PROGRESS"):
        return "RUNNING"
    if upper in ("QUEUED", "VALIDATING", "PENDING", "INITIALIZING"):
        return "QUEUED"
    return upper


@dataclass
class ProviderJobMetadata:
    """実 Provider / SDK ジョブから正規化した共通メタデータ。

    未提供の項目は ``None`` のまま保持し、推測補完は行わない。
    """

    provider: Optional[str] = None
    backend_name: Optional[str] = None
    job_id: Optional[str] = None
    execution_status: Optional[str] = None
    submitted_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    queue_time_s: Optional[float] = None
    qpu_time_s: Optional[float] = None
    shots: Optional[int] = None
    num_reads: Optional[int] = None
    device_info: Optional[Dict[str, Any]] = None
    error_info: Optional[Dict[str, Any]] = None
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProviderJobMetadata":
        return cls(
            provider=data.get("provider"),
            backend_name=data.get("backend_name"),
            job_id=data.get("job_id"),
            execution_status=data.get("execution_status"),
            submitted_at=data.get("submitted_at"),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            queue_time_s=data.get("queue_time_s"),
            qpu_time_s=data.get("qpu_time_s"),
            shots=data.get("shots"),
            num_reads=data.get("num_reads"),
            device_info=(
                _sanitize_value(data.get("device_info"))
                if isinstance(data.get("device_info"), dict)
                else None
            ),
            error_info=(
                _sanitize_value(data.get("error_info"))
                if isinstance(data.get("error_info"), dict)
                else None
            ),
            raw_metadata=_sanitize_value(dict(data.get("raw_metadata") or {})),
        )


def _from_dict_source(
    data: Dict[str, Any], provider: Optional[str]
) -> ProviderJobMetadata:
    clean = _sanitize_value(data)
    timing = clean.get("timing") if isinstance(clean.get("timing"), dict) else {}
    timestamps = (
        clean.get("timestamps") if isinstance(clean.get("timestamps"), dict) else {}
    )
    if not timestamps and isinstance(clean.get("time_stamps"), dict):
        timestamps = clean["time_stamps"]
    usage = clean.get("usage") if isinstance(clean.get("usage"), dict) else {}
    metrics = clean.get("metrics") if isinstance(clean.get("metrics"), dict) else {}
    metrics_ts = (
        metrics.get("timestamps") if isinstance(metrics.get("timestamps"), dict) else {}
    )
    metrics_usage = (
        metrics.get("usage") if isinstance(metrics.get("usage"), dict) else {}
    )

    eff_provider = provider or clean.get("provider")
    backend_name = (
        clean.get("backend_name")
        or clean.get("backend")
        or clean.get("device")
        or clean.get("client_name")
    )
    if isinstance(backend_name, dict):
        backend_name = backend_name.get("name") or backend_name.get("backend_name")

    job_id = clean.get("job_id") or clean.get("id")
    status = _normalize_status(clean.get("execution_status") or clean.get("status"))

    submitted_at = _to_iso_or_none(
        clean.get("submitted_at")
        or clean.get("created_at")
        or clean.get("creation_date")
        or timestamps.get("created")
        or timestamps.get("submitted")
        or metrics_ts.get("created")
    )
    started_at = _to_iso_or_none(
        clean.get("started_at")
        or timestamps.get("running")
        or timestamps.get("started")
        or metrics_ts.get("running")
    )
    finished_at = _to_iso_or_none(
        clean.get("finished_at")
        or clean.get("completed_at")
        or timestamps.get("finished")
        or timestamps.get("completed")
        or metrics_ts.get("finished")
    )

    queue_time_s = _to_seconds_or_none(
        clean.get("queue_time_s")
        if clean.get("queue_time_s") is not None
        else (
            clean.get("queue_wait_s")
            if clean.get("queue_wait_s") is not None
            else timing.get("queue_time_s")
        )
    )
    if queue_time_s is None and timing.get("queue_ms") is not None:
        queue_time_s = _to_seconds_or_none(timing.get("queue_ms"), unit="ms")
    if queue_time_s is None and timing.get("queue_ns") is not None:
        queue_time_s = _to_seconds_or_none(timing.get("queue_ns"), unit="ns")

    qpu_time_s = _to_seconds_or_none(
        clean.get("qpu_time_s")
        if clean.get("qpu_time_s") is not None
        else (
            clean.get("qpu_s")
            if clean.get("qpu_s") is not None
            else (
                usage.get("quantum_seconds")
                if usage.get("quantum_seconds") is not None
                else (
                    usage.get("qpu_seconds")
                    if usage.get("qpu_seconds") is not None
                    else (
                        metrics_usage.get("quantum_seconds")
                        if metrics_usage.get("quantum_seconds") is not None
                        else timing.get("qpu_time_s")
                    )
                )
            )
        )
    )
    if qpu_time_s is None and timing.get("qpu_ms") is not None:
        qpu_time_s = _to_seconds_or_none(timing.get("qpu_ms"), unit="ms")
    if qpu_time_s is None and timing.get("qpu_ns") is not None:
        qpu_time_s = _to_seconds_or_none(timing.get("qpu_ns"), unit="ns")

    shots = _to_int_or_none(clean.get("shots"))
    num_reads = _to_int_or_none(clean.get("num_reads"))

    dev_info = clean.get("device_info")
    if dev_info is not None and not isinstance(dev_info, dict):
        dev_info = {"info": dev_info}

    err_info = clean.get("error_info")
    if err_info is None and clean.get("error_message"):
        err_info = {"message": str(clean["error_message"])}
    elif err_info is None and clean.get("error"):
        err = clean["error"]
        err_info = err if isinstance(err, dict) else {"message": str(err)}

    return ProviderJobMetadata(
        provider=str(eff_provider) if eff_provider is not None else None,
        backend_name=str(backend_name) if backend_name is not None else None,
        job_id=str(job_id) if job_id is not None else None,
        execution_status=status,
        submitted_at=submitted_at,
        started_at=started_at,
        finished_at=finished_at,
        queue_time_s=queue_time_s,
        qpu_time_s=qpu_time_s,
        shots=shots,
        num_reads=num_reads,
        device_info=dev_info,
        error_info=err_info,
        raw_metadata=clean,
    )


def normalize_provider_metadata(
    source: Any,
    *,
    provider: Optional[str] = None,
) -> ProviderJobMetadata:
    """ローカル Provider ジョブ／結果／Fixture 辞書を共通メタデータへ正規化する。

    外部クラウドへの通信・認証情報の取得・未計測値の推測は行わない。
    """
    if isinstance(source, ProviderJobMetadata):
        return ProviderJobMetadata.from_dict(source.to_dict())

    if isinstance(source, dict):
        return _from_dict_source(source, provider)

    # dimod.SampleSet 形式（info['timing'] / record）
    if hasattr(source, "record") and hasattr(source, "info"):
        info = _sanitize_value(dict(getattr(source, "info", {}) or {}))
        num_reads = None
        try:
            rec = source.record
            if hasattr(rec, "num_occurrences"):
                num_reads = int(sum(int(x) for x in rec.num_occurrences))
            else:
                num_reads = int(len(source))
        except Exception:  # noqa: BLE001
            pass
        return ProviderJobMetadata(
            provider=provider or "dimod",
            backend_name=info.get("backend_name"),
            job_id=info.get("job_id"),
            execution_status="DONE",
            num_reads=num_reads,
            device_info={
                k: v
                for k, v in info.items()
                if k in ("beta_range", "beta_schedule_type")
            }
            or None,
            raw_metadata=info,
        )

    # Duck-typed IBM / Qiskit / Amplify / 汎用 Job・Result オブジェクト
    raw: Dict[str, Any] = {}
    job_id = _call_if_callable(source, "job_id")
    if job_id is None and hasattr(source, "id") and not callable(source.id):
        job_id = getattr(source, "id")
    if job_id is not None:
        raw["job_id"] = job_id

    backend_obj = _call_if_callable(source, "backend")
    backend_name = getattr(source, "backend_name", None)
    device_info: Dict[str, Any] = {}
    if backend_obj is not None:
        if isinstance(backend_obj, str):
            backend_name = backend_name or backend_obj
        else:
            bname = _call_if_callable(backend_obj, "name")
            if bname is not None:
                backend_name = backend_name or str(bname)
            for attr in ("num_qubits", "version", "simulator", "backend_version"):
                v = getattr(backend_obj, attr, None)
                if callable(v):
                    try:
                        v = v()
                    except Exception:  # noqa: BLE001
                        v = None
                if v is not None:
                    device_info[attr] = _sanitize_value(v)
    if backend_name is not None:
        raw["backend_name"] = str(backend_name)
    if (
        hasattr(source, "backend_version")
        and getattr(source, "backend_version") is not None
    ):
        device_info.setdefault(
            "backend_version", str(getattr(source, "backend_version"))
        )

    status_val = _call_if_callable(source, "status")
    if status_val is not None:
        raw["execution_status"] = _normalize_status(status_val)
    elif hasattr(source, "success"):
        raw["execution_status"] = (
            "DONE" if bool(getattr(source, "success")) else "ERROR"
        )

    creation_date = _call_if_callable(source, "creation_date")
    if creation_date is not None:
        raw["submitted_at"] = _to_iso_or_none(creation_date)

    metrics = _call_if_callable(source, "metrics")
    if isinstance(metrics, dict):
        raw["metrics"] = metrics
    usage = _call_if_callable(source, "usage")
    if isinstance(usage, dict):
        raw["usage"] = usage
    elif isinstance(usage, (int, float)):
        raw["usage"] = {"quantum_seconds": float(usage)}

    # Fixstars Amplify Result / ClientResult 系ローカル属性
    exec_time = _call_if_callable(source, "execution_time")
    if exec_time is not None:
        raw["execution_time_s"] = _to_seconds_or_none(exec_time)
    client_res = getattr(source, "client_result", None)
    if client_res is not None:
        raw["client_result"] = {
            "execution_time_s": _to_seconds_or_none(
                getattr(client_res, "execution_time", None)
            ),
            "version": getattr(client_res, "version", None),
            "name": getattr(client_res, "name", None),
        }
        if not backend_name and getattr(client_res, "name", None):
            raw["backend_name"] = str(getattr(client_res, "name"))

    shots = _call_if_callable(source, "shots")
    if shots is not None:
        raw["shots"] = shots
    num_reads = _call_if_callable(source, "num_reads")
    if num_reads is not None:
        raw["num_reads"] = num_reads

    # Qiskit Result の results[0].shots など
    results_list = getattr(source, "results", None)
    if isinstance(results_list, (list, tuple)) and results_list:
        first_res = results_list[0]
        if raw.get("shots") is None and hasattr(first_res, "shots"):
            raw["shots"] = getattr(first_res, "shots")

    err_msg = _call_if_callable(source, "error_message")
    if err_msg:
        raw["error_info"] = {"message": str(err_msg)}

    if hasattr(source, "metadata") and isinstance(getattr(source, "metadata"), dict):
        raw["object_metadata"] = dict(getattr(source, "metadata"))

    if device_info:
        raw["device_info"] = device_info

    inferred_provider = provider
    if inferred_provider is None:
        mod = type(source).__module__.lower()
        if "ibm" in mod or "qiskit" in mod:
            inferred_provider = "ibm_quantum" if "ibm" in mod else "qiskit"
        elif "amplify" in mod:
            inferred_provider = "amplify"
        elif "dimod" in mod or "neal" in mod:
            inferred_provider = "dimod"

    return _from_dict_source(raw, inferred_provider)


def apply_provider_metadata(
    result: QdExperimentResult,
    source: Any,
    *,
    provider: Optional[str] = None,
) -> QdExperimentResult:
    """正規化した Provider メタデータを `QdExperimentResult` へ非破壊的に統合する。

    未提供メタデータは ``None`` のまま保持し、既存計測値を推測で上書きしない。
    """
    meta = normalize_provider_metadata(source, provider=provider)
    data = result.to_dict()
    prov = dict(data.get("provenance") or {})
    prov["provider_metadata"] = meta.to_dict()
    data["provenance"] = prov

    if meta.backend_name is not None:
        data["backend"] = meta.backend_name

    timing = TimingBreakdown.from_dict(data.get("timing"))
    if meta.queue_time_s is not None:
        timing.queue_wait_s = meta.queue_time_s
    if meta.qpu_time_s is not None:
        timing.qpu_s = meta.qpu_time_s
    data["timing"] = timing.to_dict()

    resources = ResourceInfo.from_dict(data.get("resources"))
    if meta.shots is not None:
        resources.shots = meta.shots
    if meta.num_reads is not None:
        resources.num_reads = meta.num_reads
    data["resources"] = resources.to_dict()

    if meta.execution_status in ("ERROR", "CANCELLED"):
        data["status"] = "error"
        if meta.error_info and meta.error_info.get("message"):
            data["message"] = str(meta.error_info["message"])

    return QdExperimentResult.from_dict(data)


__all__ = [
    "ProviderJobMetadata",
    "normalize_provider_metadata",
    "apply_provider_metadata",
]
