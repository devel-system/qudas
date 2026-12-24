"""初期Qudas (v0.2.x 様式) の MaxCut 相当処理。

v0.2.6 には MaxCutProblem / ApplicationAdapter / 共通 Result がない。
利用者が QUBO を手で組み立て、QdAnnealing* スタックで実行し、
カット値を自分で復元する必要がある。

API は現在の v0.3.28 ツリー上でも後方互換で動作する Annealing 入口を使用。
（v0.2.6 時点の公開入口と同等の利用者コード）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from problem_data import (
    MAXCUT_EDGES,
    exact_maxcut_value,
    maxcut_qubo_dict,
)  # noqa: E402

from qudas.annealing import QdAnnealingBlock, QdAnnealingExecutor, QdAnnealingInput


def main() -> None:
    # 1) 業務グラフ → QUBO（利用者が手書き）
    qubo = maxcut_qubo_dict()

    # 2) Annealing Input 構築・実行
    block = QdAnnealingBlock(qubo, label="maxcut")
    anneal_input = QdAnnealingInput([block])
    executor = QdAnnealingExecutor(provider="dimod")
    output = executor.run(anneal_input)

    # 3) 生結果から割当を取り出し、カット値を手で再評価
    result = output.results["maxcut"]
    assignment_raw = result["solution"]
    assignment = {int(k): int(v) for k, v in assignment_raw.items()}

    cut = 0.0
    for u, v, w in MAXCUT_EDGES:
        if assignment.get(u, 0) != assignment.get(v, 0):
            cut += w

    opt, _ = exact_maxcut_value()
    print("style=v0.2.6-annealing-stack")
    print(f"assignment={assignment}")
    print(f"minimized_energy={result['energy']}")
    print(f"cut_value={cut}")
    print(f"exact_opt={opt}")
    print(f"raw_keys={sorted(result.keys())}")


if __name__ == "__main__":
    main()
