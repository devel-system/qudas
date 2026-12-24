"""Enterprise Sample 16 (v0.3.13): QAOA 複数 Gate SDK 移植性・Application 再利用・企業/研究価値実測。

同一の `app_input` / `ApplicationAdapter` / `QdPipelineModel` を無改変のまま
Qiskit と PennyLane の間で切り替え、状態ベクトル忠実度・期待値差・有限ショット分散・
資源指標（qubits / gate_count / depth / circuits）・古典厳密解比較・3階層保存復元を実測する。
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

import numpy as np

from qudas.algorithms import QAOA, ClassicalExact
from qudas.algorithms.qaoa import (
    build_qaoa_ir,
    exact_qaoa_statevector_reference,
    ising_diagonal_energies,
    qubo_to_ising_hamiltonian,
)
from qudas.api import compare_experiments, solve
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    TSPRouteOptimizationAdapter,
)
from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane
from qudas.pipeline.model import QdPipelineModel
from qudas.problem import KnapsackProblem, MaxCutProblem, TSPProblem


def main() -> None:
    print("=" * 76)
    print("Enterprise 16 (v0.3.13): QAOA Gate SDK Portability & Quantitative Audit")
    print("=" * 76)

    # ------------------------------------------------------------------
    # 1. 研究価値: 状態ベクトル / 期待値 / 有限ショット / 古典参照解 実測
    # ------------------------------------------------------------------
    mc_prob = MaxCutProblem.from_edge_list(
        [(0, 1, 1.0), (1, 2, 1.5), (2, 3, 1.0), (3, 0, 1.5), (0, 2, 0.5)]
    )
    ising = qubo_to_ising_hamiltonian(
        mc_prob.qubo, mc_prob.variables, offset=mc_prob.constant
    )
    gamma, beta = [0.45, 0.85], [0.35, 0.25]
    ir = build_qaoa_ir(ising, gamma, beta, include_measurements=False)

    from qiskit.quantum_info import Statevector

    sv_ref = exact_qaoa_statevector_reference(ising, gamma, beta)
    sv_qk = np.asarray(Statevector.from_instruction(ir.to_qiskit()).data, dtype=complex)
    sv_pl = np.asarray(simulate_ir_statevector_pennylane(ir), dtype=complex)

    fidelity_qk_pl = float(abs(np.vdot(sv_qk, sv_pl)) ** 2)
    fidelity_ref_pl = float(abs(np.vdot(sv_ref, sv_pl)) ** 2)
    diag = ising_diagonal_energies(ising)
    exp_ref = float(np.dot(np.abs(sv_ref) ** 2, diag))
    exp_qk = float(np.dot(np.abs(sv_qk) ** 2, diag))
    exp_pl = float(np.dot(np.abs(sv_pl) ** 2, diag))

    print("\n[1. Mathematical Equivalence (p=2 MaxCut, 4 qubits)]")
    print(
        f"  |<psi_qk | psi_pl>|^2   = {fidelity_qk_pl:.15f} (infidelity={1.0 - fidelity_qk_pl:.3e})"
    )
    print(
        f"  |<psi_ref | psi_pl>|^2  = {fidelity_ref_pl:.15f} (infidelity={1.0 - fidelity_ref_pl:.3e})"
    )
    print(f"  |<H_C>_qk - <H_C>_pl|   = {abs(exp_qk - exp_pl):.3e}")
    print(f"  |<H_C>_ref - <H_C>_pl|  = {abs(exp_ref - exp_pl):.3e}")

    # 有限 shots 統計 (3 seeds)
    for shots in (256, 1024, 4096):
        qk_vals, pl_vals = [], []
        for s in (10, 20, 30):
            rk = solve(
                mc_prob,
                QAOA(
                    p=2,
                    shots=shots,
                    opt_steps=8,
                    seed=s,
                    backend="qiskit",
                    expectation_mode="shots",
                    optimizer="cobyla",
                    init_params=[0.4, 0.7, 0.3, 0.2],
                ),
            )
            rp = solve(
                mc_prob,
                QAOA(
                    p=2,
                    shots=shots,
                    opt_steps=8,
                    seed=s,
                    backend="pennylane",
                    expectation_mode="shots",
                    optimizer="cobyla",
                    init_params=[0.4, 0.7, 0.3, 0.2],
                ),
            )
            qk_vals.append(float(rk.raw["final_expectation_energy"]))
            pl_vals.append(float(rp.raw["final_expectation_energy"]))
        print(
            f"  shots={shots:4d}: Qiskit mean={np.mean(qk_vals):.4f} (std={np.std(qk_vals):.4f}) | "
            f"PennyLane mean={np.mean(pl_vals):.4f} (std={np.std(pl_vals):.4f})"
        )

    # ------------------------------------------------------------------
    # 2. Application 層コード変更 0 行での SDK 切替実測
    # ------------------------------------------------------------------
    mc_app = MaxCutNetworkPartitionAdapter(constraint_mode="constrained")
    mc_input = {
        "nodes": [0, 1, 2, 3],
        "edges": [(0, 1, 1.0), (1, 2, 1.5), (2, 3, 1.0), (3, 0, 1.5), (0, 2, 0.5)],
        "constraints": {"must_separate": [[0, 1]], "pinned_groups": {"0": 0}},
    }
    ks_app = KnapsackResourceAllocationAdapter()
    ks_input = {
        "items": [
            {"name": "GPU-Node", "value": 4.0, "weight": 2.0},
            {"name": "FPGA-Node", "value": 5.0, "weight": 1.0},
        ],
        "capacity": 2.0,
    }
    tsp_app = TSPRouteOptimizationAdapter()
    tsp_input = {
        "cities": ["Tokyo", "Osaka", "Nagoya"],
        "distances": [[0.0, 5.0, 3.0], [5.0, 0.0, 2.0], [3.0, 2.0, 0.0]],
    }

    mc_exact = mc_app.execute(mc_input, ClassicalExact())
    ks_exact = ks_app.execute(ks_input, ClassicalExact())
    tsp_exact = tsp_app.execute(tsp_input, ClassicalExact())

    print(
        "\n[2. Cross-SDK Application Portability (0 lines changed in Application Input)]"
    )
    for label, app, inp, ref_key, exact_val, scope, steps in [
        (
            "MaxCut (4q, constrained)",
            mc_app,
            mc_input,
            "cut_value",
            mc_exact["cut_value"],
            "maxcut",
            15,
        ),
        (
            "Knapsack (4q, slack)",
            ks_app,
            ks_input,
            "total_value",
            ks_exact["total_value"],
            "general_qubo",
            25,
        ),
        (
            "TSP N=3 (9q)",
            tsp_app,
            tsp_input,
            "total_distance",
            tsp_exact["total_distance"],
            "general_qubo",
            20,
        ),
    ]:
        for b in ("qiskit", "pennylane"):
            out = app.execute(
                inp,
                QAOA(
                    p=2,
                    opt_steps=steps,
                    seed=7,
                    backend=b,
                    expectation_mode="exact",
                    optimizer="cobyla",
                    problem_scope=scope,
                ),
            )
            ev = out["evaluation"]
            res = ev["resources"]
            print(
                f"  {label:25s} | sdk={b:9s} | val={out[ref_key]} (exact={exact_val}) | "
                f"feas={out['feasibility']} | qubits={res['num_qubits']} | "
                f"gates={res['gate_count']} | depth={res['circuit_depth']} | time={ev['timing']['total_s']:.4f}s"
            )

    # ------------------------------------------------------------------
    # 3. 3 階層 Pipeline 保存・復元・サイズ超過早期拒否
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        pm_path = Path(td) / "mc_qaoa_pl.json"
        pm = mc_app.build_pipeline_model(
            QAOA(p=2, shots=512, opt_steps=10, seed=42, backend="pennylane")
        )
        pm.save(pm_path)
        raw = json.loads(pm_path.read_text(encoding="utf-8"))
        loaded = QdPipelineModel.load(pm_path)
        rep = loaded.verify_reproducibility(mc_input, trials=2)
        print("\n[3. 3-Layer Model Exchange & Guardrails]")
        print(
            f"  Saved JSON deps={raw['dependencies']}, qiskit_in_deps={'qiskit' in raw['dependencies']}, "
            f"reproduced={rep['reproduced']} ({rep['reproducibility']})"
        )

    t0 = time.perf_counter()
    try:
        solve(
            TSPProblem([[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]]),
            QAOA(backend="pennylane", problem_scope="general_qubo", max_qubits=12),
        )
    except ValueError as exc:
        dt = time.perf_counter() - t0
        print(
            f"  Early size-limit rejection (TSP N=4, 16 qubits > 12): {dt*1000:.2f} ms -> {exc}"
        )

    # 比較テーブル確認
    comp = compare_experiments(
        mc_prob,
        [
            ClassicalExact(),
            QAOA(p=2, shots=512, opt_steps=10, seed=42, backend="qiskit"),
            QAOA(p=2, shots=512, opt_steps=10, seed=42, backend="pennylane"),
        ],
    )
    print(
        f"  Comparison entries={len(comp)}, algorithms={[r.backend for r in comp.results]}"
    )


if __name__ == "__main__":
    main()
