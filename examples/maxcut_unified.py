"""統合 API サンプル（MaxCut）— 比較・Metrics・Pipeline 保存の実行例。

Algorithm クラス API・単独実行・再利用・compare_experiments・Metrics・
QdPipeline 組み込み・Pipeline Model 保存復元・Visualization を一通り実行します。
有料 QPU は使用しません。

本線の第一例は Application 側（maxcut_application.py）。地図は examples/README.md。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from qudas import QdPipeline, QdPipelineModel, metrics
from qudas.algorithms import ClassicalExact, DimodExact, QAOA
from qudas.api import compare_experiments, solve
from qudas.problem import MaxCutProblem


def main() -> None:
    p1 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    p2 = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)])

    classical = ClassicalExact()
    dimod_alg = DimodExact()
    algorithms = [classical, dimod_alg]

    has_qiskit = False
    try:
        import qiskit_aer  # noqa: F401

        qaoa = QAOA(p=1, shots=256, opt_steps=5, seed=42)
        algorithms.append(qaoa)
        has_qiskit = True
    except ImportError:
        qaoa = None
        print("qiskit-aer not installed; skipping QAOA")

    # 1. 単独実行と別問題への再利用
    r1 = solve(p1, dimod_alg)
    r2 = solve(p2, dimod_alg)
    print(f"DimodExact on p1: obj={r1.problem_objective}, energy={r1.minimized_energy}")
    print(f"DimodExact on p2: obj={r2.problem_objective}, energy={r2.minimized_energy}")

    # 2. 複数アルゴリズム比較と Metrics 評価
    selected_metrics = [
        metrics.problem_objective,
        metrics.total_time,
        metrics.feasibility,
    ]
    comparison = compare_experiments(
        p1, algorithms=algorithms, metrics=selected_metrics
    )
    for row in comparison.summary_table(selected_metrics):
        print(
            f"- {row['algorithm']}: obj={row['problem_objective']} "
            f"time={row['total_time']:.4f}s feasible={row['feasibility']}"
        )

    # 3. 同一 Algorithm を Pipeline へ組み込み + Pipeline Model 保存/復元
    step_alg = qaoa if (has_qiskit and qaoa is not None) else dimod_alg
    pipeline = QdPipeline([("solver", step_alg)])
    pipe_res = pipeline.optimize(p1)["solver"]
    print(f"Pipeline result ({pipe_res.algorithm}): obj={pipe_res.problem_objective}")

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        model_path = out_dir / "maxcut_pipeline.json"
        pipeline.to_model(name="maxcut_unified").save(model_path)
        reloaded = QdPipelineModel.load(model_path)
        rerun = reloaded.run(p1, mode="optimize")["solver"]
        print(f"Reloaded PipelineModel result: obj={rerun.problem_objective}")

        # 4. 可視化（非対話モードで PNG 保存）
        pipe_res.visualize(show=False, save_path=out_dir / "single_result.png")
        comparison.visualize(
            metrics=[metrics.problem_objective, metrics.total_time],
            show=False,
            save_path=out_dir / "comparison.png",
        )
        print("Saved figures successfully in temporary directory.")


if __name__ == "__main__":
    main()
