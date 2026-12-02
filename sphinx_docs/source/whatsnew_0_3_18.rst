What's New in Qudas 0.3.18
==========================

**Qudas 0.3.18** （ローカル開発チェックポイント・審査完了まで未公開）は、
構造化 Boolean 制約からの可逆 Oracle 合成を追加します。

主な変更点
----------

- **BooleanOracleSpec**: CNF（および構造的 AMO / EO / implies 等）を JSON 安全に保持
- **reversible_cnf 合成**: 合成時に古典全 \(2^n\) 列挙を行わず \(U_f|x\rangle|b\rangle=|x\rangle|b\oplus f(x)\rangle\) を構築
- **EnumerationGuard**: 合成経路での ``enumerate_marked_states`` 呼び出しをテストで禁止
- **Grover / BBHT**: ``oracle_synthesis`` に ``reversible_cnf`` を選択可能。未知 M で marked リストを事前計算しない
- **資源評価**: ancilla 数・論理/分解後ゲート数・深さ・構築時間を Query Complexity と分離して記録
- **後方互換**: 既定の truth_table（全列挙）経路は維持

既知の制限
----------

- 量子シミュレータ実行が古典 SAT より遅い場合がある（公平に報告し、優位性は主張しない）
- 高度な cardinality の一般合成は未対応（構造的に CNF 展開できるもののみ）
- Quantum Counting は未実装
