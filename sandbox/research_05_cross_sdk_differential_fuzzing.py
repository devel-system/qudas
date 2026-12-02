"""【研究価値 5】Qiskit / PennyLane / OpenQASM 2 の間で、ランダム回路の等価性を差分テストする（v0.3.11）。

背景（他者との比較で効く点）
----------------------------
量子 SDK 間の回路変換の正しさは、通常「代表的な数個の回路で動いた」程度でしか示されません。
特に危険なのは次の 2 点です。
  - ビット順（Qiskit はリトルエンディアン、PennyLane はビッグエンディアン）の取り違え
  - 位相・符号・ゲート定義の微小なずれ（振幅は同じでも相対位相が違う、など）
どちらも「出力の分布がそれらしく見える」ため、目視や少数テストでは見逃されます。

Qudas は SDK 固有の回路を共通 IR（``QdAlgorithmIR``）に載せ、PennyLane Adapter
（``qudas.exchange.pennylane_io``）と OpenQASM I/O でビット順を一箇所で吸収します。
このスクリプトは、ランダム回路を大量に生成し、独立な 3 経路の状態ベクトルを Qiskit の結果と
忠実度（|<ψ|φ>|²）で比較します（グローバル位相は忠実度で自動的に無視される）。

  経路 A: IR → PennyLane で状態ベクトルを直接シミュレーション
  経路 B: IR → OpenQASM 2 → IR → Qiskit
  経路 C: IR → PennyLane tape → IR → Qiskit（往復）

さらに負例（検出力の確認）を入れ、「差分テストが本当に誤りを検出できる」ことを示します。
  - PennyLane の状態ベクトルのビット順を反転 → 忠実度が下がる
  - 1 つのゲート角度を 1e-2 rad だけ変更 → ユニタリ忠実度が下がる
    （|0…0> 入力の状態では位相のみで見えない変更もあるため、ユニタリ全体で比較）

このスクリプトが示すこと
  1. 全ランダム回路で 3 経路の最小忠実度が 1 - 1e-9 以上
  2. 負例が確実に検出される（検出率を表示）
  3. ゲート種別・量子ビット数・深さの分布を明示（テストの網羅範囲を自己申告）

注意: 状態ベクトル比較による検証であり、「全回路での等価性の証明」ではない（サンプリング検証）。

実行: python sandbox/research_05_cross_sdk_differential_fuzzing.py
"""

from __future__ import annotations

import time
from collections import Counter
from typing import List, Tuple

import numpy as np
from qiskit.quantum_info import Operator, Statevector

from qudas.exchange import export_openqasm2, import_openqasm
from qudas.exchange.pennylane_io import (
    ir_to_pennylane_tape,
    pennylane_tape_to_ir,
    simulate_ir_statevector_pennylane,
)
from qudas.gate.gate_ir import QdGateIR
from qudas.gate.ir import QdAlgorithmIR

ONE = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx"]
ROT = ["rx", "ry", "rz", "p"]
TWO = ["cx", "cy", "cz", "swap"]

N_CIRCUITS = 40
FID_TOL = 1e-9


def random_ir(rng: np.random.Generator, n: int, depth: int) -> QdAlgorithmIR:
    gates: List[QdGateIR] = []
    for _ in range(depth):
        kind = rng.choice(3)
        if kind == 0:
            gates.append(QdGateIR(str(rng.choice(ONE)), targets=[int(rng.integers(n))]))
        elif kind == 1:
            gates.append(
                QdGateIR(
                    str(rng.choice(ROT)),
                    targets=[int(rng.integers(n))],
                    params=[float(rng.uniform(-np.pi, np.pi))],
                )
            )
        else:
            a, b = (int(v) for v in rng.choice(n, 2, replace=False))
            name = str(rng.choice(TWO))
            if name == "swap":
                gates.append(QdGateIR("swap", targets=[a, b]))
            else:
                gates.append(QdGateIR(name, controls=[a], targets=[b]))
    return QdAlgorithmIR(gates=gates, num_qubits=n)


def qiskit_state(ir: QdAlgorithmIR) -> np.ndarray:
    return np.asarray(Statevector.from_instruction(ir.to_qiskit()).data)


def fid(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.vdot(a, b)) ** 2)


def unitary_fid(a: QdAlgorithmIR, b: QdAlgorithmIR) -> float:
    """ユニタリ忠実度 |tr(U†V)|²/d²（|0...0> 入力だけでは見えない差も検出）。"""
    ua, ub = Operator(a.to_qiskit()).data, Operator(b.to_qiskit()).data
    return float(abs(np.trace(ua.conj().T @ ub)) ** 2 / ua.shape[0] ** 2)


def reverse_bits(state: np.ndarray, n: int) -> np.ndarray:
    return state.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)


def mutate_angle(ir: QdAlgorithmIR, delta: float) -> QdAlgorithmIR:
    gates = [QdGateIR(g.gate, controls=list(g.controls), targets=list(g.targets), params=list(g.params)) for g in ir.gates]
    for g in gates:
        if g.params:
            g.params[0] += delta
            break
    return QdAlgorithmIR(gates=gates, num_qubits=ir.num_qubits)


def main() -> None:
    rng = np.random.default_rng(2026)
    gate_counter: Counter = Counter()
    fids: Tuple[List[float], List[float], List[float]] = ([], [], [])
    neg_rev: List[float] = []
    neg_mut: List[float] = []
    sizes: Counter = Counter()

    t0 = time.perf_counter()
    for _ in range(N_CIRCUITS):
        n = int(rng.integers(2, 6))
        depth = int(rng.integers(8, 28))
        ir = random_ir(rng, n, depth)
        sizes[n] += 1
        gate_counter.update(g.gate for g in ir.gates)

        ref = qiskit_state(ir)
        pl = simulate_ir_statevector_pennylane(ir)
        qasm2, _ = export_openqasm2(ir)
        ir_q2, _ = import_openqasm(qasm2, version=2)
        ir_tape = pennylane_tape_to_ir(ir_to_pennylane_tape(ir))

        fids[0].append(fid(ref, pl))
        fids[1].append(fid(ref, qiskit_state(ir_q2)))
        fids[2].append(fid(ref, qiskit_state(ir_tape)))

        neg_rev.append(fid(ref, reverse_bits(pl, n)))
        if any(g.params for g in ir.gates):
            neg_mut.append(unitary_fid(ir, mutate_angle(ir, 1e-2)))
    elapsed = time.perf_counter() - t0

    print(f"ランダム回路 {N_CIRCUITS} 本（量子ビット数分布 {dict(sorted(sizes.items()))}、"
          f"総ゲート数 {sum(gate_counter.values())}）, {elapsed:.1f} 秒")
    print("使用ゲート:", ", ".join(f"{k}:{v}" for k, v in sorted(gate_counter.items())))

    labels = ["A: IR→PennyLane sv", "B: IR→OpenQASM2→IR→Qiskit", "C: IR→PL tape→IR→Qiskit"]
    print(f"\n  {'route':<28} {'最小忠実度':>14}")
    for lab, f in zip(labels, fids):
        print(f"  {lab:<28} {min(f):>14.12f}")

    # 負例: 反転ビット順は回路によっては偶然一致し得る（対称状態）ので、検出率で評価する
    det_rev = np.mean(np.asarray(neg_rev) < 1 - 1e-6)
    det_mut = np.mean(np.asarray(neg_mut) < 1 - 1e-9)
    print(f"\n負例の検出率: ビット順反転 {det_rev:.0%}（{len(neg_rev)} 本）, 角度 1e-2 rad 変更 {det_mut:.0%}（{len(neg_mut)} 本）")
    print("  （ビット順反転が一致するのは回路出力がビット反転対称な場合のみ。検出率が 100% 未満でも異常ではない）")

    checks = {
        "A/B/C すべて最小忠実度 >= 1-1e-9": all(min(f) >= 1 - FID_TOL for f in fids),
        "ビット順反転の検出率が 60% 以上": det_rev >= 0.6,
        "角度 1e-2 rad 変更を 90% 以上検出": det_mut >= 0.9,
    }
    print()
    for name, ok in checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
