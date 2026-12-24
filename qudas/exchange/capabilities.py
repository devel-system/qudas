"""変換 Capability 一覧と事前チェック（ConversionGraph と同期）。"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from qudas.model.schema import ConversionKind
from qudas.model.conversion import ConversionReport
from qudas.model.graph import (
    ConversionGraph,
    default_conversion_graph,
    get_default_graph,
)


@dataclass
class ConversionCapability:
    source: str
    target: str
    kind: ConversionKind
    available: bool
    notes: str = ""
    may_drop_constant: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d


# 宣言的 Capability（Graph 初期化のソース・オブ・トゥルース）
_CAPABILITY_SPECS: List[ConversionCapability] = [
    ConversionCapability(
        "qiskit",
        "qd_algorithm_ir",
        ConversionKind.LOSSLESS,
        True,
        "via QdAlgorithmIR.from_qasm",
    ),
    ConversionCapability(
        "openqasm2",
        "qd_algorithm_ir",
        ConversionKind.LOSSLESS,
        True,
        "Qiskit QuantumCircuit.from_qasm_str",
    ),
    ConversionCapability(
        "openqasm2", "qiskit", ConversionKind.LOSSLESS, True, "Qiskit from_qasm_str"
    ),
    ConversionCapability(
        "qd_algorithm_ir",
        "qiskit",
        ConversionKind.LOSSLESS,
        True,
        "Supported gates subset",
    ),
    ConversionCapability(
        "qd_algorithm_ir",
        "pennylane_tape",
        ConversionKind.LOSSLESS,
        True,
        "PennyLane QuantumTape (19 supported gates + terminal measure; rejects barrier/mid-measure)",
    ),
    ConversionCapability(
        "pennylane_tape",
        "qd_algorithm_ir",
        ConversionKind.LOSSLESS,
        True,
        "PennyLane QuantumTape -> QdAlgorithmIR (supported gates subset)",
    ),
    ConversionCapability(
        "qd_algorithm_ir",
        "openqasm2",
        ConversionKind.LOSSLESS,
        True,
        "via to_qiskit().qasm()",
    ),
    ConversionCapability(
        "qiskit", "openqasm2", ConversionKind.LOSSLESS, True, "QuantumCircuit.qasm()"
    ),
    ConversionCapability(
        "openqasm3",
        "qiskit",
        ConversionKind.APPROXIMATE,
        True,
        "Qiskit qasm3 loads or strict subset fallback",
    ),
    ConversionCapability(
        "openqasm3",
        "qd_algorithm_ir",
        ConversionKind.APPROXIMATE,
        True,
        "via openqasm3->qiskit->IR (subset only)",
    ),
    ConversionCapability(
        "qiskit",
        "openqasm3",
        ConversionKind.APPROXIMATE,
        True,
        "Qiskit qasm3 dumps; static subset",
    ),
    ConversionCapability(
        "qd_algorithm_ir",
        "openqasm3",
        ConversionKind.APPROXIMATE,
        True,
        "via to_qiskit() + qasm3.dumps; static subset",
    ),
    ConversionCapability(
        "qir",
        "qd_algorithm_ir",
        ConversionKind.UNSUPPORTED,
        False,
        "Adapter contract only; no parser",
    ),
    ConversionCapability(
        "qubo",
        "ising",
        ConversionKind.LOSSLESS,
        True,
        "via dimod BQM vartype change (exact energy)",
    ),
    ConversionCapability(
        "ising",
        "qubo",
        ConversionKind.LOSSLESS,
        True,
        "exact when converted offset==0; constant_shift_only (APPROXIMATE) when offset!=0",
        may_drop_constant=True,
    ),
    ConversionCapability(
        "qubo", "dimod_bqm", ConversionKind.LOSSLESS, True, "QdAnnealingIR"
    ),
    ConversionCapability(
        "dimod_bqm",
        "qubo",
        ConversionKind.LOSSLESS,
        True,
        "exact when offset==0; constant_shift_only (APPROXIMATE) when offset!=0",
        may_drop_constant=True,
    ),
    ConversionCapability(
        "qubo", "annealing_ir", ConversionKind.LOSSLESS, True, "QdAnnealingIR(qubo=...)"
    ),
    ConversionCapability(
        "annealing_ir",
        "qubo",
        ConversionKind.LOSSLESS,
        True,
        "exact when offset==0; constant_shift_only (APPROXIMATE) when offset!=0",
        may_drop_constant=True,
    ),
    ConversionCapability(
        "annealing_ir",
        "dimod_bqm",
        ConversionKind.LOSSLESS,
        True,
        "to_dimod_bqm (with offset)",
    ),
    ConversionCapability(
        "dimod_bqm",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "QdAnnealingIR.from_dimod_bqm (preserves offset)",
    ),
    ConversionCapability(
        "annealing_ir",
        "ising",
        ConversionKind.LOSSLESS,
        True,
        "via dimod BQM preserving offset",
    ),
    ConversionCapability(
        "ising",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "via dimod BQM preserving offset",
    ),
    ConversionCapability(
        "annealing_ir",
        "annealing_input",
        ConversionKind.LOSSLESS,
        True,
        "QdAnnealingInput wrapping QdAnnealingIR (with offset)",
    ),
    ConversionCapability(
        "annealing_input",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "Single-block QdAnnealingInput -> QdAnnealingIR",
    ),
    ConversionCapability(
        "qd_algorithm_ir",
        "gate_input",
        ConversionKind.LOSSLESS,
        True,
        "QdGateInput wrapping QdAlgorithmIR",
    ),
    ConversionCapability(
        "gate_input",
        "qd_algorithm_ir",
        ConversionKind.LOSSLESS,
        True,
        "Single-block QdGateInput -> QdAlgorithmIR",
    ),
    ConversionCapability(
        "qubo", "amplify", ConversionKind.LOSSLESS, True, "requires amplify"
    ),
    ConversionCapability(
        "annealing_ir",
        "amplify",
        ConversionKind.LOSSLESS,
        True,
        "requires amplify (with offset)",
    ),
    ConversionCapability(
        "amplify",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "requires amplify; preserves constant offset",
    ),
    ConversionCapability(
        "amplify",
        "qubo",
        ConversionKind.LOSSLESS,
        True,
        "exact when offset==0; constant_shift_only (APPROXIMATE) when offset!=0",
        may_drop_constant=True,
    ),
    ConversionCapability(
        "networkx",
        "qubo",
        ConversionKind.PROBLEM_LEVEL,
        True,
        "edge->quadratic; MaxCut dedicated",
    ),
    ConversionCapability(
        "pyqubo",
        "qubo",
        ConversionKind.LOSSLESS,
        True,
        "exact when offset==0; constant_shift_only (APPROXIMATE) when offset!=0",
        may_drop_constant=True,
    ),
    ConversionCapability(
        "pyqubo",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "requires pyqubo; preserves constant offset",
    ),
    ConversionCapability(
        "annealing_ir",
        "pyqubo",
        ConversionKind.LOSSLESS,
        True,
        "requires pyqubo; preserves constant offset",
    ),
    ConversionCapability(
        "sympy",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "requires sympy; preserves constant offset",
    ),
    ConversionCapability(
        "annealing_ir",
        "sympy",
        ConversionKind.LOSSLESS,
        True,
        "requires sympy; preserves constant offset",
    ),
    ConversionCapability(
        "pulp",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        True,
        "requires PuLP; linear + constant offset",
    ),
    ConversionCapability(
        "annealing_ir",
        "pulp",
        ConversionKind.PROBLEM_LEVEL,
        True,
        "requires PuLP; linear-only subset (rejects quadratic)",
    ),
    ConversionCapability(
        "gate",
        "annealing",
        ConversionKind.UNSUPPORTED,
        False,
        "Arbitrary circuits cannot map to QUBO",
    ),
    ConversionCapability(
        "annealing",
        "gate",
        ConversionKind.UNSUPPORTED,
        False,
        "Use problem-level translation (e.g. QAOA)",
    ),
    ConversionCapability(
        "problem",
        "qubo",
        ConversionKind.PROBLEM_LEVEL,
        True,
        "via OptimizationProblem.to_model",
    ),
]


# OpenQASM3 機能単位 Capability（パーサが扱える範囲の宣言）
OPENQASM3_FEATURE_CAPABILITIES: Dict[str, Dict[str, object]] = {
    "basic_gates": {"supported": True, "notes": "h,x,cx,rz,rx,ry via IR subset"},
    "parameterized_gates": {"supported": True, "notes": "numeric params only"},
    "measurements": {"supported": True, "notes": "measure -> IR measure"},
    "reset": {"supported": False, "notes": "not mapped in QdGateIR"},
    "classical_control": {"supported": False, "notes": "if/while not imported"},
    "dynamic_circuits": {
        "supported": False,
        "notes": "mid-circuit feedback unsupported",
    },
}


def _identity(x):
    return x


def _build_converters():
    """遅延 import を含む converter 群。"""

    def openqasm2_to_qiskit(qasm: str):
        from qiskit import QuantumCircuit

        return QuantumCircuit.from_qasm_str(qasm)

    def qiskit_to_openqasm2(qc):
        if hasattr(qc, "qasm"):
            return qc.qasm()
        # Qiskit 1.x
        from qiskit.qasm2 import dumps

        return dumps(qc)

    def qiskit_to_ir(qc):
        from qudas.gate import QdAlgorithmIR

        return QdAlgorithmIR.from_qasm(qc)

    def ir_to_qiskit(ir):
        return ir.to_qiskit()

    def ir_to_openqasm2(ir):
        return qiskit_to_openqasm2(ir.to_qiskit())

    def openqasm2_to_ir(qasm: str):
        return qiskit_to_ir(openqasm2_to_qiskit(qasm))

    def openqasm3_to_qiskit(qasm: str):
        from qudas.exchange.gate_io import loads_openqasm3

        return loads_openqasm3(qasm)

    def openqasm3_to_ir(qasm: str):
        try:
            return qiskit_to_ir(openqasm3_to_qiskit(qasm))
        except Exception as exc:
            from qudas.exchange.gate_io import _parse_openqasm3_to_ir
            from qudas.model.conversion import ConversionError

            if (
                isinstance(exc, ConversionError)
                and exc.report.kind.value != "unsupported"
            ):
                raise
            if isinstance(exc, ImportError) or "qiskit" in str(exc).lower():
                return _parse_openqasm3_to_ir(qasm)
            raise

    def qiskit_to_openqasm3(qc):
        from qudas.exchange.gate_io import dumps_openqasm3

        return dumps_openqasm3(qc)

    def ir_to_openqasm3(ir):
        return qiskit_to_openqasm3(ir.to_qiskit())

    def qubo_to_annealing_ir(qubo):
        from qudas.annealing import QdAnnealingIR

        return QdAnnealingIR(qubo=dict(qubo))

    def annealing_ir_to_qubo(ir):
        return dict(ir.qubo)

    def qubo_to_dimod(qubo):
        return qubo_to_annealing_ir(qubo).to_dimod_bqm()

    def dimod_to_qubo(bqm):
        if (
            getattr(bqm, "vartype", None) is not None
            and str(getattr(bqm.vartype, "name", "")).upper() != "BINARY"
        ):
            bqm = bqm.change_vartype("BINARY", inplace=False)
        # linear + quadratic → dict[(i,j)]
        out = {}
        for v, bias in bqm.linear.items():
            out[(v, v)] = out.get((v, v), 0.0) + float(bias)
        for (u, v), bias in bqm.quadratic.items():
            a, b = (u, v) if str(u) <= str(v) else (v, u)
            out[(a, b)] = out.get((a, b), 0.0) + float(bias)
        return out

    def annealing_ir_to_dimod(ir):
        return ir.to_dimod_bqm()

    def dimod_to_annealing_ir(bqm):
        from qudas.annealing import QdAnnealingIR

        return QdAnnealingIR().from_dimod_bqm(bqm)

    def annealing_ir_to_annealing_input(ir):
        from qudas.annealing import QdAnnealingBlock, QdAnnealingInput

        return QdAnnealingInput(blocks=[QdAnnealingBlock(qubo=ir, label="block0")])

    def annealing_input_to_annealing_ir(inp):
        from qudas.annealing import QdAnnealingIR

        blocks = getattr(inp, "blocks", None)
        if blocks is not None and len(blocks) != 1:
            raise ValueError(
                f"annealing_input -> annealing_ir requires a single block, got {len(blocks)}"
            )
        block = inp.block
        q = block.qubo
        if isinstance(q, QdAnnealingIR):
            return QdAnnealingIR(qubo=dict(q.qubo), offset=q.offset)
        return QdAnnealingIR(qubo=dict(q))

    def ir_to_gate_input(ir):
        from qudas.gate import QdGateBlock, QdGateInput

        return QdGateInput(blocks=[QdGateBlock(gates=list(ir.gates), label="block0")])

    def gate_input_to_ir(inp):
        from qudas.gate import QdAlgorithmIR

        blocks = getattr(inp, "blocks", None)
        if blocks is not None and len(blocks) != 1:
            raise ValueError(
                f"gate_input -> qd_algorithm_ir requires a single block, got {len(blocks)}"
            )
        return inp.block.to_ir()

    def annealing_ir_to_amplify(ir):
        return ir.to_amplify()

    def annealing_ir_to_ising(ir):
        bqm = ir.to_dimod_bqm()
        ising = bqm.change_vartype("SPIN", inplace=False)
        return {
            "linear": dict(ising.linear),
            "quadratic": {tuple(k): float(v) for k, v in ising.quadratic.items()},
            "offset": float(ising.offset),
            "vartype": "SPIN",
        }

    def ising_to_annealing_ir(ising: dict):
        import dimod
        from qudas.annealing import QdAnnealingIR

        bqm = dimod.BinaryQuadraticModel(
            ising.get("linear") or {},
            {tuple(k): v for k, v in (ising.get("quadratic") or {}).items()},
            float(ising.get("offset") or 0.0),
            vartype=dimod.SPIN,
        )
        qubo_bqm = bqm.change_vartype("BINARY", inplace=False)
        return QdAnnealingIR().from_dimod_bqm(qubo_bqm)

    def qubo_to_ising(qubo):
        bqm = qubo_to_dimod(qubo)
        ising = bqm.change_vartype("SPIN", inplace=False)
        return {
            "linear": dict(ising.linear),
            "quadratic": {tuple(k): float(v) for k, v in ising.quadratic.items()},
            "offset": float(ising.offset),
            "vartype": "SPIN",
        }

    def ising_to_qubo(ising: dict):
        import dimod

        bqm = dimod.BinaryQuadraticModel(
            ising.get("linear") or {},
            {tuple(k): v for k, v in (ising.get("quadratic") or {}).items()},
            float(ising.get("offset") or 0.0),
            vartype=dimod.SPIN,
        )
        qubo_bqm = bqm.change_vartype("BINARY", inplace=False)
        return dimod_to_qubo(qubo_bqm)

    def problem_to_qubo(problem):
        return problem.to_model("qubo")

    def networkx_to_qubo(graph):
        from qudas.problem.maxcut import MaxCutProblem

        return MaxCutProblem.from_networkx(graph).to_model("qubo")

    def qubo_to_amplify(qubo):
        from qudas.annealing import QdAnnealingIR

        return QdAnnealingIR(qubo=dict(qubo)).to_amplify()

    def pyqubo_to_qubo(model):
        # CompiledModel or Express
        if hasattr(model, "compile"):
            compiled = model.compile()
        else:
            compiled = model
        bqm = compiled.to_bqm()
        return dimod_to_qubo(bqm)

    def pyqubo_to_annealing_ir(model):
        from qudas.annealing import QdAnnealingIR

        compiled = model.compile() if hasattr(model, "compile") else model
        return QdAnnealingIR().from_dimod_bqm(compiled.to_bqm())

    def annealing_ir_to_pyqubo(ir):
        return ir.to_pyqubo()

    def amplify_to_annealing_ir(poly):
        from qudas.annealing import QdAnnealingIR

        return QdAnnealingIR().from_amplify(poly)

    def amplify_to_qubo(poly):
        return dict(amplify_to_annealing_ir(poly).qubo)

    def sympy_to_annealing_ir(expr):
        from qudas.annealing import QdAnnealingIR

        return QdAnnealingIR().from_sympy(expr)

    def annealing_ir_to_sympy(ir):
        return ir.to_sympy()

    def pulp_to_annealing_ir(prob):
        from qudas.annealing import QdAnnealingIR

        return QdAnnealingIR().from_pulp(prob)

    def annealing_ir_to_pulp(ir):
        return ir.to_pulp()

    def ir_to_pennylane(ir):
        from qudas.exchange.pennylane_io import ir_to_pennylane_tape

        return ir_to_pennylane_tape(ir)

    def pennylane_to_ir(tape):
        from qudas.exchange.pennylane_io import pennylane_tape_to_ir

        return pennylane_tape_to_ir(tape)

    return {
        ("openqasm2", "qiskit"): openqasm2_to_qiskit,
        ("qiskit", "openqasm2"): qiskit_to_openqasm2,
        ("qiskit", "qd_algorithm_ir"): qiskit_to_ir,
        ("qd_algorithm_ir", "qiskit"): ir_to_qiskit,
        ("qd_algorithm_ir", "pennylane_tape"): ir_to_pennylane,
        ("pennylane_tape", "qd_algorithm_ir"): pennylane_to_ir,
        ("qd_algorithm_ir", "openqasm2"): ir_to_openqasm2,
        ("openqasm2", "qd_algorithm_ir"): openqasm2_to_ir,
        ("openqasm3", "qiskit"): openqasm3_to_qiskit,
        ("openqasm3", "qd_algorithm_ir"): openqasm3_to_ir,
        ("qiskit", "openqasm3"): qiskit_to_openqasm3,
        ("qd_algorithm_ir", "openqasm3"): ir_to_openqasm3,
        ("qubo", "annealing_ir"): qubo_to_annealing_ir,
        ("annealing_ir", "qubo"): annealing_ir_to_qubo,
        ("qubo", "dimod_bqm"): qubo_to_dimod,
        ("dimod_bqm", "qubo"): dimod_to_qubo,
        ("annealing_ir", "dimod_bqm"): annealing_ir_to_dimod,
        ("dimod_bqm", "annealing_ir"): dimod_to_annealing_ir,
        ("annealing_ir", "ising"): annealing_ir_to_ising,
        ("ising", "annealing_ir"): ising_to_annealing_ir,
        ("annealing_ir", "annealing_input"): annealing_ir_to_annealing_input,
        ("annealing_input", "annealing_ir"): annealing_input_to_annealing_ir,
        ("qd_algorithm_ir", "gate_input"): ir_to_gate_input,
        ("gate_input", "qd_algorithm_ir"): gate_input_to_ir,
        ("qubo", "ising"): qubo_to_ising,
        ("ising", "qubo"): ising_to_qubo,
        ("problem", "qubo"): problem_to_qubo,
        ("networkx", "qubo"): networkx_to_qubo,
        ("qubo", "amplify"): qubo_to_amplify,
        ("annealing_ir", "amplify"): annealing_ir_to_amplify,
        ("amplify", "annealing_ir"): amplify_to_annealing_ir,
        ("amplify", "qubo"): amplify_to_qubo,
        ("pyqubo", "qubo"): pyqubo_to_qubo,
        ("pyqubo", "annealing_ir"): pyqubo_to_annealing_ir,
        ("annealing_ir", "pyqubo"): annealing_ir_to_pyqubo,
        ("sympy", "annealing_ir"): sympy_to_annealing_ir,
        ("annealing_ir", "sympy"): annealing_ir_to_sympy,
        ("pulp", "annealing_ir"): pulp_to_annealing_ir,
        ("annealing_ir", "pulp"): annealing_ir_to_pulp,
        ("gate", "annealing"): None,
        ("annealing", "gate"): None,
        ("qir", "qd_algorithm_ir"): None,
    }


_GRAPH_READY = False


def ensure_graph_initialized(
    graph: Optional[ConversionGraph] = None,
) -> ConversionGraph:
    """Capability 仕様を Graph へ登録（一度だけ）。"""
    global _GRAPH_READY
    graph = graph or get_default_graph()
    if graph is default_conversion_graph and _GRAPH_READY and graph.list_edges():
        return graph

    converters = _build_converters()
    for cap in _CAPABILITY_SPECS:
        key = (cap.source, cap.target)
        conv = converters.get(key)
        graph.register(
            cap.source,
            cap.target,
            cap.kind,
            converter=conv,
            notes=cap.notes,
            available=cap.available,
            overwrite=True,
            may_drop_constant=cap.may_drop_constant,
        )
    if graph is default_conversion_graph:
        _GRAPH_READY = True
    return graph


def list_capabilities() -> List[Dict]:
    """登録済み変換経路の一覧（source / target / kind / notes）を返す。

    Examples
    --------
    >>> from qudas.exchange import list_capabilities
    >>> caps = list_capabilities()
    >>> any(c["source"] == "annealing_ir" and c["target"] == "qubo" for c in caps)
    True
    >>> {c["kind"] for c in caps} >= {"lossless", "unsupported"}
    True
    """
    ensure_graph_initialized()
    return [c.to_dict() for c in _CAPABILITY_SPECS]


def list_openqasm3_features() -> Dict[str, Dict[str, object]]:
    return dict(OPENQASM3_FEATURE_CAPABILITIES)


def check_conversion(source: str, target: str) -> ConversionReport:
    """形式間の変換可否と保証レベルを問い合わせる。

    Returns
    -------
    ConversionReport
        主に読む属性:

        - ``success`` … 変換可能か
        - ``kind`` … ``lossless`` / ``approximate`` / ``unsupported`` など
        - ``source`` / ``target`` / ``message``

    Examples
    --------
    >>> from qudas.exchange import check_conversion
    >>> report = check_conversion("annealing_ir", "qubo")
    >>> report.success, report.kind.value
    (True, 'lossless')
    >>> check_conversion("qiskit", "dimod_bqm").success
    False
    """
    graph = ensure_graph_initialized()
    return graph.can_convert(source, target)


def convert(obj, source: str, target: str, prefer: str = "shortest"):
    """ConversionGraph 経由の変換。"""
    graph = ensure_graph_initialized()
    return graph.convert(obj, source, target, prefer=prefer)


def safe_convert(
    obj,
    source: str,
    target: str,
    *,
    allow_approximate: bool = False,
    allow_problem_level: bool = False,
    allow_constant_shift: bool = False,
    prefer: str = "lossless",
):
    """安全制約付き ConversionGraph 変換（定数欠落・近似・問題レベル変換を明示opt-in時のみ許可）。"""
    graph = ensure_graph_initialized()
    return graph.safe_convert(
        obj,
        source,
        target,
        allow_approximate=allow_approximate,
        allow_problem_level=allow_problem_level,
        allow_constant_shift=allow_constant_shift,
        prefer=prefer,
    )
