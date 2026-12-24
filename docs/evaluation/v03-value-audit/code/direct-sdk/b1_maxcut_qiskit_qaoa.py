"""Direct Qiskit: MaxCut QAOA（比較①最小実装）。

注: QAOA は近似アルゴリズム。Exact dimod 解との品質比較は別 Algorithm である。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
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


def maxcut_ising_hamiltonian():
    """Cost Hamiltonian for MaxCut (Ising form compatible with QAOAAnsatz)."""
    n = len(MAXCUT_NODES)
    paulis = []
    coeffs = []
    # maximize cut ~ minimize sum w/2 * Z_i Z_j (up to constant)
    for u, v, w in MAXCUT_EDGES:
        label = ["I"] * n
        label[u] = "Z"
        label[v] = "Z"
        paulis.append("".join(label[::-1]))  # Qiskit little-endian label
        coeffs.append(0.5 * w)
    return SparsePauliOp(paulis, coeffs)


def bitstring_cut(bitstr: str) -> float:
    # Qiskit bitstring: little-endian (rightmost = qubit 0)
    bits = {i: int(bitstr[::-1][i]) for i in MAXCUT_NODES}
    cut = 0.0
    for u, v, w in MAXCUT_EDGES:
        if bits[u] != bits[v]:
            cut += w
    return cut


def main() -> None:
    print("style=direct-qiskit-qaoa-maxcut")
    rng = np.random.default_rng(SEED)
    cost = maxcut_ising_hamiltonian()
    ansatz = QAOAAnsatz(cost_operator=cost, reps=QAOA_P)
    ansatz.measure_all()
    sampler = StatevectorSampler(seed=SEED)

    def objective(params):
        bound = ansatz.assign_parameters(params)
        job = sampler.run([bound], shots=SHOTS)
        counts = job.result()[0].data.meas.get_counts()
        # minimize energy ~ maximize cut via Ising ZZ terms; use -avg_cut as proxy
        avg_cut = 0.0
        total = sum(counts.values())
        for bitstr, c in counts.items():
            avg_cut += bitstring_cut(bitstr) * c / total
        return -avg_cut

    x0 = rng.uniform(0, 2 * np.pi, size=ansatz.num_parameters)
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": QAOA_OPT_STEPS})
    bound = ansatz.assign_parameters(res.x)
    counts = sampler.run([bound], shots=SHOTS).result()[0].data.meas.get_counts()
    best = max(counts, key=counts.get)
    cut = bitstring_cut(best)
    print(f"best_bitstring={best} cut={cut} opt_success={res.success} nfev={res.nfev}")
    print("note=qaoa_is_approximate_not_exact")


if __name__ == "__main__":
    main()
