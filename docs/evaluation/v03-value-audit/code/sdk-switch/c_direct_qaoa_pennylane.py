"""Direct PennyLane QAOA（SDK切替比較の片側）。

Qiskit 版と同一問題・同一 seed / shots / p / opt_steps。
API が全く異なるため、利用コードはほぼ全面書き換えになる。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pennylane as qml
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

N = len(MAXCUT_NODES)


def cut_of_bits(bits) -> float:
    return sum(w for u, v, w in MAXCUT_EDGES if bits[u] != bits[v])


def main() -> None:
    print("style=direct-pennylane-qaoa-switch-side")
    dev = qml.device("default.qubit", wires=N, shots=SHOTS)

    def cost_hamiltonian():
        coeffs = []
        obs = []
        for u, v, w in MAXCUT_EDGES:
            coeffs.append(0.5 * w)
            obs.append(qml.PauliZ(u) @ qml.PauliZ(v))
        return qml.Hamiltonian(coeffs, obs)

    H = cost_hamiltonian()

    @qml.qnode(dev)
    def circuit(params):
        gammas = params[:QAOA_P]
        betas = params[QAOA_P:]
        for i in range(N):
            qml.Hadamard(wires=i)
        for p in range(QAOA_P):
            qml.ApproxTimeEvolution(H, gammas[p], 1)
            for i in range(N):
                qml.RX(2 * betas[p], wires=i)
        return qml.counts()

    def objective(params):
        counts = circuit(params)
        total = sum(counts.values())
        avg = 0.0
        for bitstr, c in counts.items():
            # PennyLane counts keys are bitstrings; wire0 is leftmost by default
            bits = [int(b) for b in bitstr]
            avg += cut_of_bits(bits) * c / total
        return -avg

    x0 = np.array([0.4, 0.3])
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": QAOA_OPT_STEPS})
    counts = circuit(res.x)
    best = max(counts, key=counts.get)
    bits = [int(b) for b in best]
    print(
        {
            "backend": "pennylane",
            "best": best,
            "cut": cut_of_bits(bits),
            "nfev": res.nfev,
        }
    )


if __name__ == "__main__":
    main()
