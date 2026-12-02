"""sandbox の企業価値 / 研究価値サンプルを順に実行し、成否と所要時間を一覧表示する。

実行: python sandbox/run_all_samples.py
前提: 開発ツリーの qudas（v0.3.6）が import でき、`qudas[all]` 相当の依存が入っていること。
      QAOA を使う箇所は qiskit-aer が無ければ各スクリプト側で自動スキップされる。
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

SAMPLES = [
    ("企業価値", "enterprise_01_one_input_many_solvers.py", "同一業務データで Solver を差し替え"),
    ("企業価値", "enterprise_02_business_constraint_guard.py", "業務制約違反の検出と事前矛盾検査"),
    ("企業価値", "enterprise_03_auditable_model_handoff.py", "監査可能な JSON モデルの引き継ぎ・再現性分類"),
    ("企業価値", "enterprise_04_catalog_driven_portfolio.py", "カタログ駆動で 9 アプリ×全アルゴリズムを一括運用"),
    ("企業価値", "enterprise_05_expensive_blackbox_budget.py", "高コスト評価の探索を同一予算で比較（FMQA）"),
    ("企業価値", "enterprise_06_constrained_design_with_safe_evaluators.py", "制約付き設計の独立再検査と安全な評価関数保存"),
    ("企業価値", "enterprise_07_kernel_classification_leak_guard.py", "量子カーネル分類のリーク検査と古典併記"),
    ("研究価値", "research_01_statistical_scaling_benchmark.py", "統計的に誠実なスケーリング比較"),
    ("研究価値", "research_02_independent_semantic_audit.py", "変換の自己申告を独立検証で監査"),
    ("研究価値", "research_03_gate_interchange_semantics.py", "ゲート回路交換の意味・ビット順検証"),
    ("研究価値", "research_04_portable_hybrid_experiment.py", "ハイブリッド実験の JSON 共有と再現"),
    ("研究価値", "research_05_cross_sdk_differential_fuzzing.py", "Qiskit/PennyLane/QASM2 の差分ファジング"),
    ("研究価値", "research_06_qae_query_scaling.py", "IQAE のクエリ数スケーリングと被覆率の実測"),
    ("研究価値", "research_07_iqae_backend_parity_and_audit.py", "IQAE の 2 バックエンド比較と統計監査の検証"),
    ("研究価値", "research_08_risk_and_grover_reuse.py", "リスク閾値と Grover の Algorithm 再利用検証"),
]


def main() -> int:
    rows = []
    for kind, script, summary in SAMPLES:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(HERE / script)],
            cwd=str(HERE.parent),
            capture_output=True,
            text=True,
        )
        rows.append((kind, script, summary, proc.returncode, time.perf_counter() - t0, proc))

    print(f"{'区分':<6} {'結果':<5} {'時間[s]':>8}  スクリプト / 内容")
    for kind, script, summary, rc, dt, _ in rows:
        print(f"{kind:<6} {'OK' if rc == 0 else 'NG':<5} {dt:>8.1f}  {script}  - {summary}")

    failed = [r for r in rows if r[3] != 0]
    for _, script, _, _, _, proc in failed:
        print(f"\n--- {script} (exit={proc.returncode}) ---")
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
