"""Gate Domain の Import / Port / OpenQASM。"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Dict, List, Optional, Tuple

from qudas.model.conversion import ConversionError, ConversionReport
from qudas.model.schema import ConversionKind
from .capabilities import (
    check_conversion,
    convert as graph_convert,
    ensure_graph_initialized,
    list_openqasm3_features,
)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_CONSTS = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
}


def _eval_qasm3_angle(expr_text: str) -> float:
    node = ast.parse(expr_text.strip(), mode="eval").body

    def _eval(n: ast.AST) -> float:
        if (
            isinstance(n, ast.Constant)
            and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)
        ):
            val = float(n.value)
        elif isinstance(n, ast.Name) and n.id in _SAFE_CONSTS:
            val = float(_SAFE_CONSTS[n.id])
        elif isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            val = float(_SAFE_BINOPS[type(n.op)](_eval(n.left), _eval(n.right)))
        elif isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARYOPS:
            val = float(_SAFE_UNARYOPS[type(n.op)](_eval(n.operand)))
        else:
            raise ValueError(
                f"Unsupported numeric expression in OpenQASM3: {expr_text!r}"
            )
        if not math.isfinite(val):
            raise ValueError(f"Non-finite OpenQASM3 parameter: {expr_text!r}")
        return val

    return _eval(node)


def _strip_qasm_comments(qasm: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", qasm, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_openqasm3_to_ops(qasm: str) -> Tuple[int, int, List[Tuple[str, Any]]]:
    """依存不足環境 / コア単体環境向け OpenQASM 3 サブセットパーサ（純粋 Python）。

    OPENQASM3_FEATURE_CAPABILITIES で宣言された範囲のみ受理し、
    制御構文・サブルーチン・動的制御は ConversionError(UNSUPPORTED) で拒否する。
    """
    cleaned = _strip_qasm_comments(qasm)
    qasm_l = cleaned.lower()

    # 追加の動的制御 / 未対応宣言チェック
    unsupported_tokens = (
        ("reset ", "reset"),
        ("if (", "classical_control"),
        ("if(", "classical_control"),
        ("while ", "classical_control"),
        ("while(", "classical_control"),
        ("switch ", "classical_control"),
        ("for ", "classical_control"),
        ("def ", "subroutines"),
        ("defcal", "pulse_calibrations"),
        ("extern ", "extern"),
    )
    for tok, feat in unsupported_tokens:
        if tok in qasm_l:
            raise ConversionError(
                f"OpenQASM3 feature not supported: {feat}",
                ConversionReport.unsupported(
                    "openqasm3", "qiskit", f"unsupported feature: {feat}"
                ),
            )

    # レジスタ宣言と命令を順番に収集
    statements = [s.strip() for s in cleaned.split(";") if s.strip()]
    qregs: Dict[str, Tuple[int, int]] = {}
    cregs: Dict[str, Tuple[int, int]] = {}
    total_q = 0
    total_c = 0
    ops: List[Tuple[str, Any]] = []

    def _resolve_reg_arg(arg: str, regs: Dict[str, Tuple[int, int]]) -> List[int]:
        arg = arg.strip()
        m_idx = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", arg)
        if m_idx:
            name, idx_s = m_idx.group(1), int(m_idx.group(2))
            if name not in regs:
                raise ConversionError(
                    f"Unknown register {name!r} in OpenQASM3",
                    ConversionReport.unsupported(
                        "openqasm3", "qiskit", f"unknown register {name}"
                    ),
                )
            base, size = regs[name]
            if idx_s < 0 or idx_s >= size:
                raise ConversionError(
                    f"Register index out of bounds: {arg}",
                    ConversionReport.unsupported(
                        "openqasm3", "qiskit", f"index out of bounds: {arg}"
                    ),
                )
            return [base + idx_s]
        if arg in regs:
            base, size = regs[arg]
            return [base + i for i in range(size)]
        raise ConversionError(
            f"Unsupported operand in OpenQASM3: {arg!r}",
            ConversionReport.unsupported(
                "openqasm3", "qiskit", f"unsupported operand: {arg}"
            ),
        )

    for stmt in statements:
        low = stmt.lower()
        if low.startswith("openqasm"):
            ver_m = re.match(r"openqasm\s+([0-9]+(?:\.[0-9]+)?)", low)
            if ver_m and not ver_m.group(1).startswith("3"):
                raise ConversionError(
                    f"Expected OpenQASM 3 header, got {stmt!r}",
                    ConversionReport.unsupported("openqasm3", "qiskit", stmt),
                )
            continue
        if low.startswith("include "):
            continue

        # qubit[n] q / qubit q / qreg q[n]
        m_q = re.fullmatch(
            r"qubit\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)", stmt
        )
        if not m_q:
            m_q = re.fullmatch(
                r"qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", stmt
            )
            if m_q:
                name = m_q.group(1)
                size = int(m_q.group(2))
                qregs[name] = (total_q, size)
                total_q += size
                continue
        else:
            size = int(m_q.group(1)) if m_q.group(1) is not None else 1
            name = m_q.group(2)
            qregs[name] = (total_q, size)
            total_q += size
            continue

        # bit[n] c / bit c / creg c[n]
        m_c = re.fullmatch(
            r"bit\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)", stmt
        )
        if not m_c:
            m_c = re.fullmatch(
                r"creg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", stmt
            )
            if m_c:
                name = m_c.group(1)
                size = int(m_c.group(2))
                cregs[name] = (total_c, size)
                total_c += size
                continue
        else:
            size = int(m_c.group(1)) if m_c.group(1) is not None else 1
            name = m_c.group(2)
            cregs[name] = (total_c, size)
            total_c += size
            continue

        # c = measure q  / c[i] = measure q[j]
        m_meas_assign = re.fullmatch(r"(.+?)\s*=\s*measure\s+(.+)", stmt)
        if m_meas_assign:
            c_idx = _resolve_reg_arg(m_meas_assign.group(1), cregs)
            q_idx = _resolve_reg_arg(m_meas_assign.group(2), qregs)
            if len(c_idx) != len(q_idx):
                raise ConversionError(
                    f"Measure register width mismatch: {stmt!r}",
                    ConversionReport.unsupported(
                        "openqasm3", "qiskit", "measure width mismatch"
                    ),
                )
            ops.append(("measure", list(zip(q_idx, c_idx))))
            continue

        # measure q -> c / measure q[j] -> c[i]
        m_meas_arrow = re.fullmatch(r"measure\s+(.+?)\s*->\s*(.+)", stmt)
        if m_meas_arrow:
            q_idx = _resolve_reg_arg(m_meas_arrow.group(1), qregs)
            c_idx = _resolve_reg_arg(m_meas_arrow.group(2), cregs)
            if len(c_idx) != len(q_idx):
                raise ConversionError(
                    f"Measure register width mismatch: {stmt!r}",
                    ConversionReport.unsupported(
                        "openqasm3", "qiskit", "measure width mismatch"
                    ),
                )
            ops.append(("measure", list(zip(q_idx, c_idx))))
            continue

        # barrier / barrier q[0], q[1]
        if low == "barrier" or re.match(r"barrier\s+", low):
            arg_str = stmt[len("barrier") :].strip()
            if not arg_str:
                ops.append(("barrier", []))
            else:
                q_list: List[int] = []
                for a in _split_top_level(arg_str):
                    q_list.extend(_resolve_reg_arg(a, qregs))
                ops.append(("barrier", q_list))
            continue

        # gate_name(p1, ...) arg1, arg2
        m_gate = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s+(.+)", stmt
        )
        if not m_gate:
            raise ConversionError(
                f"Unsupported OpenQASM3 statement: {stmt!r}",
                ConversionReport.unsupported(
                    "openqasm3", "qiskit", f"unsupported statement: {stmt}"
                ),
            )
        gname = m_gate.group(1).lower()
        params_str = m_gate.group(2)
        args_str = m_gate.group(3)
        params = (
            [_eval_qasm3_angle(p) for p in _split_top_level(params_str)]
            if params_str
            else []
        )
        arg_groups = [_resolve_reg_arg(a, qregs) for a in _split_top_level(args_str)]
        ops.append(("gate", (gname, params, arg_groups)))

    single_0p = {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"}
    single_1p = {"rx", "ry", "rz", "p", "phase"}
    two_0p = {"cx", "cy", "cz", "swap"}
    for kind, payload in ops:
        if kind != "gate":
            continue
        gname, params, arg_groups = payload
        if gname in single_0p and not params and len(arg_groups) == 1:
            continue
        if gname in single_1p and len(params) == 1 and len(arg_groups) == 1:
            continue
        if gname == "u" and len(params) == 3 and len(arg_groups) == 1:
            continue
        if (
            gname in two_0p
            and not params
            and len(arg_groups) == 2
            and len(arg_groups[0]) == len(arg_groups[1])
        ):
            continue
        raise ConversionError(
            f"Unsupported OpenQASM3 gate or arity: {gname}",
            ConversionReport.unsupported(
                "openqasm3", "qiskit", f"unsupported gate: {gname}"
            ),
        )

    return total_q, total_c, ops


def _parse_openqasm3_to_ir(qasm: str):
    """OpenQASM 3 サブセット → QdAlgorithmIR（Qiskit 未導入環境でも動作）。"""
    from qudas.gate.gate_ir import QdGateIR
    from qudas.gate.ir import QdAlgorithmIR

    total_q, total_c, ops = _parse_openqasm3_to_ops(qasm)
    single_0p = {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"}
    single_1p = {"rx", "ry", "rz", "p", "phase"}
    two_0p = {"cx", "cy", "cz", "swap"}

    gates: List[QdGateIR] = []
    for kind, payload in ops:
        if kind == "measure":
            for qi, ci in payload:
                gates.append(
                    QdGateIR(
                        gate="measure",
                        targets=[qi],
                        controls=[],
                        params=[],
                        clbits=[ci],
                    )
                )
        elif kind == "barrier":
            t_list = list(payload) if payload else list(range(total_q))
            gates.append(
                QdGateIR(gate="barrier", targets=t_list, controls=[], params=[])
            )
        elif kind == "gate":
            gname, params, arg_groups = payload
            if gname in single_0p:
                for q_idx in arg_groups[0]:
                    gates.append(
                        QdGateIR(gate=gname, targets=[q_idx], controls=[], params=[])
                    )
            elif gname in single_1p:
                ir_name = "p" if gname == "phase" else gname
                for q_idx in arg_groups[0]:
                    gates.append(
                        QdGateIR(
                            gate=ir_name,
                            targets=[q_idx],
                            controls=[],
                            params=[params[0]],
                        )
                    )
            elif gname == "u":
                for q_idx in arg_groups[0]:
                    gates.append(
                        QdGateIR(
                            gate="u", targets=[q_idx], controls=[], params=list(params)
                        )
                    )
            elif gname in two_0p:
                for q0, q1 in zip(arg_groups[0], arg_groups[1]):
                    gates.append(
                        QdGateIR(gate=gname, targets=[q0, q1], controls=[], params=[])
                    )

    return QdAlgorithmIR(
        gates=gates,
        num_qubits=total_q,
        num_clbits=total_c if total_c > 0 else None,
    )


def _parse_openqasm3_subset(qasm: str):
    """依存不足環境 (qiskit-qasm3-import 未導入) 向け OpenQASM 3 サブセットパーサ。"""
    try:
        from qiskit import QuantumCircuit  # type: ignore
    except ImportError as exc:
        raise ConversionError(
            "qiskit is required to construct QuantumCircuit from OpenQASM3",
            ConversionReport.unsupported("openqasm3", "qiskit", "qiskit not installed"),
        ) from exc

    total_q, total_c, ops = _parse_openqasm3_to_ops(qasm)
    qc = QuantumCircuit(total_q, total_c) if total_c > 0 else QuantumCircuit(total_q)
    single_0p = {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"}
    single_1p = {"rx", "ry", "rz", "p", "phase"}
    two_0p = {"cx", "cy", "cz", "swap"}

    for kind, payload in ops:
        if kind == "measure":
            for qi, ci in payload:
                qc.measure(qi, ci)
        elif kind == "barrier":
            if payload:
                qc.barrier(*payload)
            else:
                qc.barrier()
        elif kind == "gate":
            gname, params, arg_groups = payload
            if gname in single_0p and not params and len(arg_groups) == 1:
                for q_idx in arg_groups[0]:
                    getattr(qc, gname)(q_idx)
            elif gname in single_1p and len(params) == 1 and len(arg_groups) == 1:
                fn = getattr(qc, "p" if gname == "phase" else gname)
                for q_idx in arg_groups[0]:
                    fn(params[0], q_idx)
            elif gname == "u" and len(params) == 3 and len(arg_groups) == 1:
                for q_idx in arg_groups[0]:
                    qc.u(params[0], params[1], params[2], q_idx)
            elif (
                gname in two_0p
                and not params
                and len(arg_groups) == 2
                and len(arg_groups[0]) == len(arg_groups[1])
            ):
                for q0, q1 in zip(arg_groups[0], arg_groups[1]):
                    getattr(qc, gname)(q0, q1)
            else:
                raise ConversionError(
                    f"Unsupported OpenQASM3 gate or arity: {gname}",
                    ConversionReport.unsupported(
                        "openqasm3", "qiskit", f"unsupported gate: {gname}"
                    ),
                )

    return qc


def loads_openqasm3(qasm: str):
    """OpenQASM 3 文字列 → Qiskit QuantumCircuit（外部パーサ優先、未導入時はサブセットパーサ）。

    対応範囲は capabilities.OPENQASM3_FEATURE_CAPABILITIES を参照。
    Classical control / dynamic circuits は拒否する。
    """
    qasm_l = qasm.lstrip().lower()

    # 未対応構文の事前チェック（厳密パーサではない）
    forbidden = []
    features = list_openqasm3_features()
    for token, feat in (
        ("reset ", "reset"),
        ("if (", "classical_control"),
        ("if(", "classical_control"),
        ("while ", "classical_control"),
        ("switch ", "classical_control"),
    ):
        if token in qasm_l and not features.get(feat, {}).get("supported"):
            forbidden.append(feat)
    if forbidden:
        raise ConversionError(
            f"OpenQASM3 features not supported: {forbidden}",
            ConversionReport(
                kind=ConversionKind.UNSUPPORTED,
                source="openqasm3",
                target="qiskit",
                success=False,
                message=f"unsupported features: {forbidden}",
                constraints=forbidden,
            ),
        )

    try:
        from qiskit import qasm3  # type: ignore

        return qasm3.loads(qasm)
    except ImportError:
        return _parse_openqasm3_subset(qasm)
    except Exception as exc:
        if exc.__class__.__name__ == "MissingOptionalLibraryError":
            return _parse_openqasm3_subset(qasm)
        raise ConversionError(
            f"Failed to parse OpenQASM3: {exc}",
            ConversionReport(
                kind=ConversionKind.APPROXIMATE,
                source="openqasm3",
                target="qiskit",
                success=False,
                message=str(exc),
            ),
        ) from exc


def dumps_openqasm3(qc: Any) -> str:
    """Qiskit QuantumCircuit → OpenQASM 3 文字列。"""
    try:
        from qiskit import qasm3  # type: ignore

        return qasm3.dumps(qc)
    except Exception as exc:
        raise ConversionError(
            f"Failed to export OpenQASM3: {exc}",
            ConversionReport.unsupported("qiskit", "openqasm3", str(exc)),
        ) from exc


def import_qiskit_circuit(circuit: Any):
    """Qiskit QuantumCircuit → QdAlgorithmIR。"""
    ensure_graph_initialized()
    return graph_convert(circuit, "qiskit", "qd_algorithm_ir")


def import_openqasm(qasm: str, version: Optional[int] = None):
    """OpenQASM 文字列 → QdAlgorithmIR。

    version=2|3。未指定時はヘッダから推定（既定 2）。
    """
    ensure_graph_initialized()
    text = qasm if isinstance(qasm, str) else str(qasm)
    header = text.lstrip()[:64].lower()
    if version is None:
        if "openqasm 3" in header or header.startswith("openqasm3"):
            version = 3
        else:
            version = 2

    if version == 3:
        return graph_convert(text, "openqasm3", "qd_algorithm_ir")
    if version == 2:
        try:
            return graph_convert(text, "openqasm2", "qd_algorithm_ir")
        except ConversionError:
            if "openqasm 3" in header:
                return graph_convert(text, "openqasm3", "qd_algorithm_ir")
            raise
    raise ConversionError(
        f"Unsupported OpenQASM version: {version}",
        ConversionReport.unsupported(
            "openqasm", "qd_algorithm_ir", f"version={version}"
        ),
    )


def export_qiskit(algorithm_ir: Any):
    """QdAlgorithmIR → Qiskit QuantumCircuit。"""
    ensure_graph_initialized()
    try:
        return graph_convert(algorithm_ir, "qd_algorithm_ir", "qiskit")
    except ConversionError:
        raise
    except ValueError as exc:
        approx = ConversionReport(
            kind=ConversionKind.UNSUPPORTED,
            source="qd_algorithm_ir",
            target="qiskit",
            success=False,
            message=str(exc),
            constraints=["supported_gates: x,h,cx,rz,rx,ry,measure"],
        )
        raise ConversionError(str(exc), approx) from exc


def export_openqasm2(algorithm_ir: Any) -> Tuple[str, ConversionReport]:
    ensure_graph_initialized()
    return graph_convert(algorithm_ir, "qd_algorithm_ir", "openqasm2")


def export_openqasm3(algorithm_ir: Any) -> Tuple[str, ConversionReport]:
    """QdAlgorithmIR → OpenQASM 3 文字列。"""
    ensure_graph_initialized()
    return graph_convert(algorithm_ir, "qd_algorithm_ir", "openqasm3")


def port_gate(source_obj: Any, source_format: str, target_format: str):
    """Gate 系の Port（ConversionGraph）。"""
    ensure_graph_initialized()
    source_format = source_format.lower()
    target_format = target_format.lower()
    if source_format == "qir":
        raise ConversionError(
            "QIR import is not implemented; see Adapter design in docs",
            ConversionReport.unsupported("qir", target_format, "stub only"),
        )
    return graph_convert(source_obj, source_format, target_format)


def openqasm3_capability_report() -> Dict[str, Any]:
    return {
        "format": "openqasm3",
        "features": list_openqasm3_features(),
        "conversion": check_conversion("openqasm3", "qd_algorithm_ir").to_dict(),
    }
