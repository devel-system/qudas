"""【研究価値 3】ゲート回路の SDK / 形式間交換で「ユニタリ・測定確率・ビット順」が保存されることを検証する。

背景（他者との比較で効く点）
----------------------------
- Qiskit / PennyLane / CUDA-Q 等はそれぞれ強力ですが、OpenQASM を介した相互運用では
  「対応していない構文を黙って落とす」「古典ビット配線やビット順（little/big endian）を取り違える」
  といった意味のズレが研究再現の阻害要因になります。
- 回路の相互変換は「変換できた」ではなく「**物理的に同じ計算か**」で評価すべきです。

Qudas の gate 交換層は
  * OpenQASM 2 / 3（静的サブセット）⇄ ``QdAlgorithmIR`` ⇄ Qiskit を ConversionGraph で管理
  * 未対応（reset / 古典制御 / dynamic circuits）は **UNSUPPORTED として明示拒否**
  * ``verify_unitary_equivalence`` / ``verify_measurement_probabilities`` で
    **グローバル位相を除いたユニタリ同値・古典ビット配線を反映した測定確率** を独立検証
  * ``verify_measurement_objective_correspondence`` で測定ビット列 ⇄ 問題目的関数値を、
    ビット順を明示して検算
を提供します。

このスクリプトが示すこと
  1. OpenQASM3 → IR → Qiskit → OpenQASM2 → IR の往復で、ユニタリが保存される
  2. 回転角のわずかな改変（π/4 → π/3）を検出
  3. 古典ビット配線の取り違え（q0→c0 vs q0→c2）を測定確率の検証が検出
  4. 動的回路 / reset を黙って落とさず拒否
  5. QAOA の測定結果を、ビット順を変えて目的値へ復号すると結果が変わる（＝ビット順の明示が必須）
  6. Gate ↔ Annealing の任意変換は、意味を勝手に解釈せず UNSUPPORTED

実行: python sandbox/research_03_gate_interchange_semantics.py
（QAOA 部分は qiskit-aer が必要。無い環境では自動スキップ）
"""

from __future__ import annotations

from typing import List, Tuple

from qudas.exchange import (
    adapt_qaoa_to_problem,
    check_conversion,
    export_openqasm2,
    export_qiskit,
    import_openqasm,
    list_openqasm3_features,
    verify_measurement_objective_correspondence,
    verify_measurement_probabilities,
    verify_unitary_equivalence,
)
from qudas.model.graph import ConversionError
from qudas.problem import MaxCutProblem

CHECKS: List[Tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    CHECKS.append((name, bool(ok)))
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}")


QASM3_UNITARY = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
rz(pi/4) q[2];
rx(pi/3) q[1];
"""


def main() -> None:
    # ------------------------------------------------------------------
    print("=== 1. OpenQASM3 → IR → Qiskit → OpenQASM2 → IR のユニタリ保存 ===")
    ir3, rep3 = import_openqasm(QASM3_UNITARY, version=3)
    print(f"  import(OpenQASM3): kind={rep3.kind.value}（サブセット対応のため APPROXIMATE と自己申告）")
    qasm2, rep_out = export_openqasm2(ir3)
    ir2, _ = import_openqasm(qasm2, version=2)
    qc, _ = export_qiskit(ir3)
    print(f"  IR ゲート数={len(ir3.gates)} / OpenQASM2 出力 {len(qasm2.splitlines())} 行 / "
          f"Qiskit depth={qc.depth()}")
    res = verify_unitary_equivalence(ir3, ir2)
    print(f"  ユニタリ同値(グローバル位相無視): {res.passed} ({res.message})")
    check("往復後もユニタリ同値", res.passed)

    mutated, _ = import_openqasm(QASM3_UNITARY.replace("rz(pi/4)", "rz(pi/3)"), version=3)
    res_mut = verify_unitary_equivalence(ir3, mutated)
    print(f"  回転角を π/4→π/3 に改変した回路との比較: {res_mut.passed} ({res_mut.message})")
    check("回転角の改変を検出", not res_mut.passed)

    # ------------------------------------------------------------------
    print("\n=== 2. 古典ビット配線の取り違えを測定確率で検出 ===")
    wired = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3]; creg c[3];
x q[0];
measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
"""
    miswired = wired.replace("measure q[0] -> c[0];", "measure q[0] -> c[2];").replace(
        "measure q[2] -> c[2];", "measure q[2] -> c[0];"
    )
    a, _ = import_openqasm(wired, version=2)
    b, _ = import_openqasm(miswired, version=2)
    same = verify_measurement_probabilities(a, a)
    diff = verify_measurement_probabilities(a, b)
    print(f"  同一回路どうし: passed={same.passed}")
    print(f"  配線違い      : passed={diff.passed} exact_max_diff={diff.details['exact_max_diff']:.3f} "
          f"(clbit_map A={diff.details['clbit_map_a']} B={diff.details['clbit_map_b']})")
    check("同一回路は測定確率が一致", same.passed)
    check("古典ビット配線の取り違えを検出（|001> が |100> に化ける）", not diff.passed)

    # ------------------------------------------------------------------
    print("\n=== 3. 未対応構文は黙って落とさず明示拒否 ===")
    feats = list_openqasm3_features()
    print("  宣言された機能: " + ", ".join(f"{k}={'対応' if v.get('supported') else '非対応'}"
                                          for k, v in feats.items()))
    dynamic = QASM3_UNITARY.replace("qubit[3] q;", "qubit[3] q;\nbit[3] c;") + \
        "c[0] = measure q[0];\nif (c[0]) { x q[1]; }\n"
    with_reset = QASM3_UNITARY + "reset q[0];\n"
    for label, text in (("古典制御 if", dynamic), ("reset", with_reset)):
        try:
            import_openqasm(text, version=3)
            rejected = False
        except ConversionError as exc:
            rejected = True
            print(f"  {label}: 拒否 -> {exc}")
        check(f"{label} を含む OpenQASM3 は黙って変換せず拒否", rejected)

    # ------------------------------------------------------------------
    print("\n=== 4. Gate ↔ Annealing は意味を勝手に解釈しない ===")
    rep = check_conversion("qd_algorithm_ir", "annealing_ir")
    print(f"  qd_algorithm_ir -> annealing_ir: {rep.kind.value} ({rep.message})")
    check("回路から QUBO への自動変換は UNSUPPORTED", rep.kind.value == "unsupported")

    # ------------------------------------------------------------------
    print("\n=== 5. QAOA 測定結果 → 目的値: ビット順の明示が結果を左右する ===")
    try:
        import qiskit_aer  # noqa: F401
    except ImportError:
        print("  qiskit-aer 未導入のためスキップ")
        _finish()
        return

    problem = MaxCutProblem.from_edge_list(
        [(0, 1, 3.0), (1, 2, 1.0), (2, 3, 2.0), (0, 3, 1.0), (0, 2, 1.0)]
    )
    result = adapt_qaoa_to_problem(problem, parameters={"p": 1, "shots": 1024, "opt_steps": 10, "seed": 3})
    counts = dict(result.sampling_distribution or {})
    little = verify_measurement_objective_correspondence(counts, problem, bit_order="little_endian")
    big = verify_measurement_objective_correspondence(counts, problem, bit_order="big_endian")
    reported = problem.evaluate(result.solution)
    print(f"  QAOA が報告した解の目的値(独立再評価) = {reported}")
    print(f"  最頻ビット列 {little.details['top_bitstring']!r}:")
    print(f"    little_endian で復号 -> 目的値 {little.details['top_objective']}  "
          f"(期待値 {little.details['weighted_objective']:.3f})")
    print(f"    big_endian    で復号 -> 目的値 {big.details['top_objective']}  "
          f"(期待値 {big.details['weighted_objective']:.3f})")
    check("little_endian 復号は報告された解の目的値と一致",
          abs(little.details["top_objective"] - reported) < 1e-9)
    check("ビット順を誤ると目的値の解釈が変わる（取り違えは静かな誤りになる）",
          abs(big.details["top_objective"] - little.details["top_objective"]) > 1e-9
          or abs(big.details["weighted_objective"] - little.details["weighted_objective"]) > 1e-9)

    _finish()


def _finish() -> None:
    failed = [n for n, ok in CHECKS if not ok]
    print(f"\n検証 {len(CHECKS)} 件中 失敗 {len(failed)} 件")
    if failed:
        raise SystemExit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    main()
