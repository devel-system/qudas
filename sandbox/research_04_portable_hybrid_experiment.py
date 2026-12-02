"""【研究価値 4】古典・アニーリング・ゲートを混ぜたハイブリッド実験を「JSON 1 ファイル」で共有・再現する。

背景（他者との比較で効く点）
----------------------------
- dwave-hybrid: Branch / Parallel / Loop など実行合成は強力だが、フローは Python オブジェクト
  （Runnable）中心で、実験仕様そのものを SDK 非依存の文書として第三者に渡す形ではない
- Prefect / Covalent: 分散実行は強いが、量子の意味（Problem・Backend 要件・再現性クラス）は持たない
- 論文の補遺コード: 環境・seed・パラメータが散在し、追試で「同じ実験か」が曖昧になりがち

Qudas の ``QdPipelineModel`` / ``TypedPipeline`` は
  * Parallel / Branch / Join を **ノードとエッジの JSON 仕様**として保存（任意コードを保存しない）
  * 各ノードに I/O Contract・依存・実行要件を記録
  * 読込側は、仕様に基づき同じ実験を再構成して実行
  * 結果は共通の ``QdExperimentResult`` に正規化され、再現性を exact / statistical 等に分類
できます（分散スケジューラは Qudas の非目標。論理並列のみ）。

このスクリプトが示すこと
  1. ポートフォリオ実験: 同一 MaxCut を Exact / SA / QAOA へ **並列** に投入し結果を集約
  2. 条件分岐実験: ``context.small_instance`` の値で Exact と SA を **切り替える**
  3. 両者を JSON 保存 → **別インスタンス**として読み込み → 再実行 →
     元の結果と突き合わせ（再現性クラスをノードごとに表示）
  4. 読込側のモデルが、元と同一の構造（ノード・エッジ・制御フロー）であることの確認

実行: python sandbox/research_04_portable_hybrid_experiment.py
（QAOA ノードは qiskit-aer が必要。無い環境では自動的に除外）
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from qudas.algorithms import QAOA, ClassicalExact, SimulatedAnnealing
from qudas.model.provenance import verify_result_reproducibility
from qudas.pipeline import QdPipelineModel, TypedPipeline
from qudas.problem import MaxCutProblem

OUT_DIR = Path(__file__).resolve().parent / "outputs"
CHECKS: List[Tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    CHECKS.append((name, bool(ok)))
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")


def _qaoa_available() -> bool:
    try:
        import qiskit_aer  # noqa: F401

        return True
    except ImportError:
        return False


def build_portfolio() -> TypedPipeline:
    """Exact / SA / (QAOA) を並列実行し、dict で集約する実験。"""
    tp = TypedPipeline("maxcut_portfolio")
    branches = []
    tp.add_step("exact", ClassicalExact())
    branches.append(["exact"])
    tp.add_step("sa", SimulatedAnnealing(num_reads=64, num_sweeps=500, seed=3))
    branches.append(["sa"])
    if _qaoa_available():
        tp.add_step("qaoa", QAOA(p=1, shots=256, opt_steps=6, seed=3))
        branches.append(["qaoa"])
    tp.add_step("join", "qudas.passthrough", metadata={"role": "join", "join": "dict"})
    tp.set_parallel(branches, join="join")
    return tp


def build_router() -> TypedPipeline:
    """context.small_instance=True なら Exact、False なら SA を使う条件分岐実験。"""
    tp = TypedPipeline("maxcut_router")
    tp.add_step(
        "gate",
        "qudas.passthrough",
        metadata={"role": "branch", "condition": {"path": "context.small_instance", "equals": True}},
    )
    tp.add_step("exact", ClassicalExact())
    tp.add_step("sa", SimulatedAnnealing(num_reads=64, num_sweeps=500, seed=3))
    tp.add_step("join", "qudas.passthrough", metadata={"role": "join", "join": "last"})
    tp.connect("gate", "exact", label="true")
    tp.connect("gate", "sa", label="false")
    tp.connect("exact", "join")
    tp.connect("sa", "join")
    return tp


def structure(model: QdPipelineModel) -> Dict[str, Any]:
    d = model.to_dict()
    return {
        "nodes": sorted((n["id"], n["type_id"]) for n in d["nodes"]),
        "edges": sorted((e["source"], e["target"], e.get("label")) for e in d["edges"]),
        "control_flow": d["control_flow"],
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    problem = MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)])

    # ------------------------------------------------------------------
    print("=== 1. ポートフォリオ実験（並列）===")
    portfolio = build_portfolio()
    check("ポートフォリオ仕様が I/O Contract 検証を通る", portfolio.validate().valid)
    original = portfolio.run(problem)
    for key, res in original.items():
        print(f"  branch {key}: {res.algorithm:<30} objective={res.problem_objective} "
              f"feasible={res.feasibility} seed={res.random_seed}")

    # ------------------------------------------------------------------
    print("\n=== 2. 条件分岐実験（context で Exact / SA を切替）===")
    router = build_router()
    check("分岐仕様が検証を通る", router.validate().valid)
    routed: Dict[bool, Any] = {}
    for flag in (True, False):
        router.model.context["small_instance"] = flag
        routed[flag] = router.run(problem)
        print(f"  small_instance={flag!s:<5} -> {routed[flag].algorithm}")
    check("small_instance=True は classical.exact を選択", routed[True].algorithm == "classical.exact")
    check("small_instance=False は SA を選択", routed[False].algorithm == "annealing.simulated_annealing")

    # ------------------------------------------------------------------
    print("\n=== 3. JSON 保存 → 別インスタンスとして読込 → 再実行 → 突き合わせ ===")
    p_path = OUT_DIR / "research_04_portfolio.model.json"
    r_path = OUT_DIR / "research_04_router.model.json"
    portfolio.save(p_path)
    router.save(r_path)  # context も仕様の一部として保存される
    print(f"  保存: {p_path.name} ({p_path.stat().st_size:,} B), {r_path.name} ({r_path.stat().st_size:,} B)")

    loaded_portfolio = TypedPipeline.load(p_path)
    loaded_router = TypedPipeline.load(r_path)

    check(
        "読込後のポートフォリオ構造（ノード・エッジ・制御フロー）が元と同一",
        structure(loaded_portfolio.model) == structure(portfolio.model),
    )
    check(
        "読込後の分岐構造が元と同一",
        structure(loaded_router.model) == structure(router.model),
    )

    print("\n  ノードごとの再現性クラス（元の実行 vs 読込モデルの再実行; 論理並列 workers=2）:")
    rerun = loaded_portfolio.run(problem, parallel_workers=2)
    classes: Dict[str, str] = {}
    for key, ref in original.items():
        verdict = verify_result_reproducibility(ref, rerun[key])
        classes[ref.algorithm] = verdict["reproducibility"]
        print(f"    {ref.algorithm:<30} -> {verdict['reproducibility']:<12} ({verdict['reason']})")
    check("厳密解法ノードは exact 再現", classes["classical.exact"] == "exact")
    check("seed 固定の SA ノードは exact 再現", classes["annealing.simulated_annealing"] == "exact")
    check(
        "全ノードが再現不能（unreproducible）にはなっていない",
        all(c != "unreproducible" for c in classes.values()),
    )

    for flag in (True, False):
        loaded_router.model.context["small_instance"] = flag
        out = loaded_router.run(problem)
        verdict = verify_result_reproducibility(routed[flag], out)
        print(f"    router small_instance={flag!s:<5} {out.algorithm:<30} -> {verdict['reproducibility']}")
        check(f"分岐 small_instance={flag} が再現（選択アルゴリズムも同一）",
              out.algorithm == routed[flag].algorithm and verdict["reproducibility"] == "exact")

    # ------------------------------------------------------------------
    failed = [n for n, ok in CHECKS if not ok]
    print(f"\n検証 {len(CHECKS)} 件中 失敗 {len(failed)} 件")
    if failed:
        raise SystemExit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    main()
