"""Example C: Qudas での QAOA SDK 切替（backend 引数のみ）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import MAXCUT_EDGES, QAOA_OPT_STEPS, QAOA_P, SEED, SHOTS  # noqa: E402

from qudas.algorithms import QAOA
from qudas.api import solve
from qudas.problem import MaxCutProblem


def run(backend: str):
    problem = MaxCutProblem.from_edge_list(MAXCUT_EDGES)
    alg = QAOA(
        p=QAOA_P,
        shots=SHOTS,
        opt_steps=QAOA_OPT_STEPS,
        seed=SEED,
        backend=backend,
        expectation_mode="shots",
        optimizer="cobyla",
        init_params=[0.4, 0.3],
    )
    result = solve(problem, alg)
    return {
        "backend": backend,
        "objective": result.problem_objective,
        "energy": result.minimized_energy,
        "status": result.status,
        "algorithm": result.algorithm,
    }


def main() -> None:
    print("style=qudas-qaoa-sdk-switch")
    qk = run("qiskit")
    pl = run("pennylane")
    print("qiskit:", qk)
    print("pennylane:", pl)
    print("user_code_diff_lines≈1 (backend= argument only)")


if __name__ == "__main__":
    main()
