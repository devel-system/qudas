# Algorithm × Application × Framework(SDK) 対応マトリクス（v0.3.27 → v0.3.28）

最終更新: 2026-12-02 / 対象: v0.3.28  
検証: `tests/test_v0327_catalog_matrix.py`、`tests/test_v0328_catalog_deps_errors.py`、`tests/test_v0327_three_layer_io_acceptance.py`、`tests/e2e/test_v0327_representative_e2e.py`  
関連: [`io-contract.md`](io-contract.md) / [`interoperability.md`](interoperability.md) / [`../guides/v0.3.27-user-guides.md`](../guides/v0.3.27-user-guides.md)

> CURRENT（実装事実）のみを記す。TARGET ではない。新しい Algorithm / Application / SDK は追加していない。

## 1. 入力メタデータ

`qudas.api.catalog()` の次のフィールドだけから分類する（コード側の個別判断は入れない）。

| 出典 | フィールド |
|------|-----------|
| Algorithm | `algorithm_id`, `compatible_problems`, `conditional_problems`, `support_conditions`, `supported_backends`, `required_dependencies`, `required_dependencies_by_backend` |
| Application | `adapter_id`, `problem_id`, `supported_algorithms`, `opt_in_algorithms`, `supported_backends` |

マトリクスの行は **(Algorithm, Application, Framework)** である。Framework は
`Algorithm.supported_backends ∩ Application.supported_backends` の各要素。共通 backend が空のペアは Framework=`None` の 1 行。

対象は `qudas.` 配下に定義された built-in クラスのみ（ユーザー登録の `custom.*` は除外し、テスト実行順序に依存しない）。

## 2. 分類規則

| 分類 | 条件 |
|------|------|
| **Supported** | `Algorithm ∈ Application.supported_algorithms` **かつ** `Application.problem_id ∈ Algorithm.compatible_problems` **かつ** 共通 backend が非空（双方宣言・無条件） |
| **Supported with Conditions** | `Application.opt_in_algorithms` に Algorithm が **条件付きで**明示（例: `qaoa.qiskit (problem_scope='general_qubo', ...)`）。`supported_algorithms` には含めない |
| **Partially Supported** | 片側のみ宣言（`supported_algorithms` と `compatible_problems` の不一致）、または双方宣言だが共通 backend が空 |
| **Unsupported** | どちらも宣言なし。実行時は `ContractViolationError` で明示拒否される（黙って成功しない） |
| **Not Tested** | 上記のうち Unsupported 以外で、このテスト環境で実行されなかった行（Optional SDK 欠如によるスキップ含む） |

不変条件（テストで検証）:

1. `Supported` の行は fixture 実行（`adapter.execute` → `validate_output == []`）に **pass** していなければならない。SDK 欠如時は `Not Tested` に降格し、`Supported` とは表示しない。
2. `Application.supported_algorithms` の全要素は `Algorithm.compatible_problems` に Application の `problem_id` を含む（片側宣言の無条件サポートを禁止）。
3. `opt_in_algorithms` の要素は `supported_algorithms` に重複せず、条件を `( ... )` で明記する。
4. `default_algorithm ∈ supported_algorithms`。
5. Unsupported ペアは `ContractViolationError`（Contract による明示拒否）。

## 3. 結果（Python 3.10 + qiskit / qiskit-aer / pennylane / dimod / neal / sklearn 全導入環境）

9 Algorithm × 10 Application = 90 ペア、134 行。

| 分類 | 行数 | ペア数 |
|------|-----:|-------:|
| Supported | 27 | 17 |
| Supported with Conditions | 4 | 2 |
| Partially Supported | 0 | 0 |
| Unsupported | 103 | 71 |
| Not Tested | 0 | 0 |

（Unsupported の行数がペア数より多いのは、共通 backend を持つペアが Framework ごとに 1 行ずつ展開されるため。）

### 3.1 Supported（17 ペア）

| Algorithm | Application | Framework（実行確認済み） |
|-----------|-------------|--------------------------|
| `classical.exact` | `maxcut.network_partition` / `knapsack.resource_allocation` / `tsp.route_optimization` | numpy_exact |
| `annealing.dimod_exact` | 同上 3 件 | dimod_exact |
| `annealing.simulated_annealing` | 同上 3 件 | dwave_neal_sa |
| `qaoa.qiskit` | `maxcut.network_partition` | qiskit, pennylane |
| `qae.iterative` | `probability.risk_estimation` | qiskit, pennylane |
| `aa.grover` | `search.boolean_feasibility` | qiskit, pennylane |
| `vqe.qiskit` | `vqe.ground_state` | qiskit, pennylane |
| `quantum_kernel.qiskit` | `classification.quantum_kernel` / `clustering.quantum_kernel` | qiskit, pennylane |
| `fmqa.hybrid` | `fmqa.design_optimization` / `fmqa.feature_selection` | dimod_exact, simulated_annealing, random_search |

Optional SDK を要する行は SDK が無い環境では `Not Tested`（`importorskip` 相当）になる。

### 3.2 Supported with Conditions（2 ペア）

| Algorithm | Application | 条件 |
|-----------|-------------|------|
| `qaoa.qiskit` | `knapsack.resource_allocation` | `problem_scope='general_qubo'`、総 qubit（items + slack）≤ 12 |
| `qaoa.qiskit` | `tsp.route_optimization` | `problem_scope='general_qubo'`、N ≤ 3（9 qubit）。N ≥ 4 は明示拒否 |

条件なし（既定 `problem_scope='maxcut'`）の QAOA × Knapsack は `ContractViolationError` で拒否されることをテストで確認している。

### 3.3 Partially Supported

現在の catalog では該当なし（空）。将来、片側のみの宣言が追加されると自動的にここへ分類される。

### 3.4 Unsupported（例）

`classical.exact` × `probability.risk_estimation`、`aa.grover` × `knapsack.resource_allocation`、
`vqe.qiskit` × `maxcut.network_partition`、Gate ↔ Annealing の任意変換など。

## 4. Findings

| ID | Status (v0.3.28) | 内容 |
|----|-----------------|------|
| F-01 | **Resolved** | `conditional_problems` / `support_conditions` を Algorithm と catalog に追加。QAOA×Knapsack/TSP は無条件 Supported ではない。`catalog_gaps=[]` |
| F-02 | **Resolved** | `required_dependencies_by_backend` と `dependencies_for_backend()` を追加。PennyLane 経路は Qiskit を必須としない |
| F-03 | **Resolved** | `PipelineRuntimeError` が `ValueError` を多重継承。`materialize()` / `run()` とも同型で拒否 |
| F-04 | Open（低） | `list_algorithms()` の CSV と catalog list の表現差（ドキュメントで catalog list を正とする） |
| F-05 | Open（低） | Acceptance B1–B10 の正式定義を `.cursor/docs/` へ移すのは PM 作業 |

## 5. 再生成方法

```python
import sys; sys.path.insert(0, "tests")
import test_v0327_catalog_matrix as m

executed = {m._row_id(r): m.execute_row(r) for r in m.EXECUTABLE}
print(m.matrix_summary(executed))
```

`matrix_summary` は `by_status` / `supported_pairs` / `conditional_pairs` / `catalog_gaps` を返す。
