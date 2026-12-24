"""Direct Qiskit QAOA（SDK切替比較の片側）。c_direct_qaoa_pennylane.py と対。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import (
    MAXCUT_EDGES,
    MAXCUT_NODES,
    QAOA_OPT_STEPS,
    QAOA_P,
    SEED,
    SHOTS,
)  # noqa: E402


def cost_op():
    n = len(MAXCUT_NODES)
    paulis, coeffs = [], []
    for u, v, w in MAXCUT_EDGES:
        label = ["I"] * n
        label[u] = "Z"
        label[v] = "Z"
        paulis.append("".join(label[::-1]))
        coeffs.append(0.5 * w)
    return SparsePauliOp(paulis, coeffs)


def cut_of(bitstr: str) -> float:
    bits = {i: int(bitstr[::-1][i]) for i in MAXCUT_NODES}
    return sum(w for u, v, w in MAXCUT_EDGES if bits[u] != bits[v])


def main() -> None:
    print("style=direct-qiskit-qaoa-switch-side")
    rng = np.random.default_rng(SEED)
    cost = cost_op()
    ansatz = QAOAAnsatz(cost_operator=cost, reps=QAOA_P)
    ansatz.measure_all()
    sampler = StatevectorSampler(seed=SEED)

    def objective(params):
        bound = ansatz.assign_parameters(params)
        counts = sampler.run([bound], shots=SHOTS).result()[0].data.meas.get_counts()
        total = sum(counts.values())
        avg = sum(cut_of(b) * c for b, c in counts.items()) / total
        return -avg

    x0 = np.array([0.4, 0.3])
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": QAOA_OPT_STEPS})
    counts = (
        sampler.run([ansatz.assign_parameters(res.x)], shots=SHOTS)
        .result()[0]
        .data.meas.get_counts()
    )
    best = max(counts, key=counts.get)
    print({"backend": "qiskit", "best": best, "cut": cut_of(best), "nfev": res.nfev})


if __name__ == "__main__":
    main()
