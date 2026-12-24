"""3階層 Application I/O サンプル（MaxCut ネットワーク分割）— 本線の第一実行例。

Application Input -> MaxCutProblem -> ClassicalExact / DimodExact / QAOA ->
Application Output までの 3階層接続、契約検証、Pipeline Model JSON 保存・復元・
再実行、および Metrics / Visualization を一通り確認できます。

地図は examples/README.md。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from qudas import QdPipelineModel, metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import compare_experiments
from qudas.application import MaxCutNetworkPartitionAdapter


def main() -> None:
    adapter = MaxCutNetworkPartitionAdapter()
    app_input = {
        "nodes": ["core", "edgeA", "edgeB", "edgeC"],
        "edges": [
            {"u": "core", "v": "edgeA", "weight": 3.0},
            {"u": "core", "v": "edgeB", "weight": 2.0},
            {"u": "edgeA", "v": "edgeC", "weight": 2.0},
            {"u": "edgeB", "v": "edgeC", "weight": 3.0},
        ],
        "constraints": {
            "min_cut_weight": 8.0,
            "min_group_size": 2,
            "must_separate": [["core", "edgeA"]],
            "must_group_together": [["core", "edgeC"]],
        },
    }

    # 1. 同一 Application Input で ClassicalExact / DimodExact / QAOA を切替実行
    solvers = [ClassicalExact(), DimodExact()]
    try:
        import qiskit_aer  # noqa: F401

        solvers.append(QAOA(p=1, shots=256, opt_steps=5, seed=42))
    except ImportError:
        print("qiskit-aer not installed; skipping QAOA")

    for solver in solvers:
        app_out = adapter.execute(app_input, solver)
        print(
            f"[{solver.algorithm_id}] cut={app_out['cut_value']} "
            f"feasible={app_out['feasibility']} groups={app_out['groups']}"
        )

    # 2. 3階層 Typed Pipeline Model の構築・契約検証・JSON 保存復元・再実行
    model = adapter.build_pipeline_model(DimodExact())
    assert model.validate() == []
    assert model.validate_contracts().valid

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "maxcut_3layer_pipeline.json"
        model.save(path)
        reloaded = QdPipelineModel.load(path)
        assert reloaded.validate() == []
        assert reloaded.check_environment_compatibility()["compatible"] is True
        rerun_out = reloaded.run(app_input)
        print(
            f"[reloaded pipeline] cut={rerun_out['cut_value']} "
            f"consistent={rerun_out['evaluation']['objective_consistent']}"
        )

        # 3. Algorithm 層の Metrics 比較と可視化も引き続き利用可能
        problem = adapter.to_problem(app_input)
        comp = compare_experiments(problem, algorithms=solvers)
        comp.visualize(
            metrics=[metrics.problem_objective, metrics.total_time],
            show=False,
            save_path=Path(td) / "comparison.png",
        )


if __name__ == "__main__":
    main()
