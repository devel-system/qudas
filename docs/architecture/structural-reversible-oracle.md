# Structural Reversible CNF Oracle（v0.3.18）

## 目的

宣言的 CNF から、合成時に古典全 \(2^n\) 列挙を行わずに可逆 Oracle

\[
U_f|x\rangle|a\rangle|b\rangle = |x\rangle|0\rangle|b \oplus f(x)\rangle
\]

を構築する。位相 Oracle は objective を \(|-\rangle\) にした kickback で得る。

## 合成手順

1. 各 clause \(C_j\) について De Morgan: 不充足条件で Multi-controlled X → clause ancilla
2. 全 clause ancilla が充足を示すとき objective へ XOR
3. clause 評価を uncompute（ancilla → \(|0\rangle\)）
4. 入力レジスタは保持

## 方式の区別

| `oracle_synthesis` | 合成時の \(2^n\) | M の扱い |
|--------------------|------------------|----------|
| `truth_table`（既定） | あり（`enumerate_marked_states`） | marked リストから既知 |
| `reversible_cnf` | **なし**（`EnumerationGuard` で禁止） | BBHT または明示 `marked_count` / `iterations` |

## 複雑度の分離

- **Oracle Query Complexity**: Grover/BBHT の ideal query（フラグ方式では回路あたり \(2k+1\)）
- **Gate Complexity**: 1 回の \(U_f\) の論理/分解後ゲート数・深さ・ancilla 数
- Query が小さくても実行時間・回路サイズが優れるとは限らない

## 検証

- 小規模: 全基底で \(U_f\) / \(O_f\) を独立検証（合成コード外）
- Qiskit / PennyLane: 同一 spec から合成し状態ベクトルを global phase 差まで同値確認
- BBHT: 候補を CNF 古典評価で検証。予算内未発見 ≠ UNSAT 証明
