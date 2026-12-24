"""v0.3.23 Cross-SDK Resource Contract."""

from __future__ import annotations

import pytest

from qudas.application.boolean_oracle_spec import BooleanOracleSpec
from qudas.application.business_constraints import compile_business_problem
from qudas.application.oracle_resource import (
    ResourceBudget,
    ResourceBudgetExceeded,
    compare_synthesis_strategies,
)
from qudas.application.resource_contract import (
    RESOURCE_STAGE_COMPILED,
    RESOURCE_STAGE_DECOMPOSED,
    RESOURCE_STAGE_LOGICAL,
    STATUS_NOT_AVAILABLE,
    are_resources_comparable,
    compare_resource_snapshots,
    measure_compiled_resources_qiskit,
    snapshot_from_synthesis_result,
)
from qudas.application.reversible_oracle import (
    synthesize_reversible_cnf,
    verify_bit_oracle_on_basis_qiskit,
)
from qudas.result import (
    visualize_oracle_scaling,
    visualize_resource_contract_comparison,
)


def _small_spec():
    return BooleanOracleSpec.from_cnf(
        variable_names=["a", "b", "c"],
        clauses=[[1, 2], [-1, 3]],
    )


def test_resource_stages_distinguished():
    pytest.importorskip("qiskit")
    syn = synthesize_reversible_cnf(
        _small_spec(), backend="qiskit", include_state_prep=False
    )
    snap = snapshot_from_synthesis_result(syn)
    logical = snap.get("logical_gate_count", resource_stage=RESOURCE_STAGE_LOGICAL)
    decomp = snap.get("decomposed_gate_count", resource_stage=RESOURCE_STAGE_DECOMPOSED)
    compiled = snap.get("compiled_gate_count", resource_stage=RESOURCE_STAGE_COMPILED)
    assert logical is not None and logical.value is not None
    assert decomp is not None and decomp.value is not None
    assert compiled is not None
    assert compiled.measurement_status == STATUS_NOT_AVAILABLE
    assert compiled.value is None  # 未測定を 0 にしない
    assert "resource_contract" in syn.resources


def test_qiskit_pennylane_snapshots_and_comparability():
    pytest.importorskip("qiskit")
    pytest.importorskip("pennylane")
    spec = _small_spec()
    q = synthesize_reversible_cnf(spec, backend="qiskit", include_state_prep=False)
    p = synthesize_reversible_cnf(spec, backend="pennylane", include_state_prep=False)
    sq = snapshot_from_synthesis_result(q)
    sp = snapshot_from_synthesis_result(p)
    # Logical: 比較可（注意付き）
    logical = are_resources_comparable(sq, sp, resource_stage=RESOURCE_STAGE_LOGICAL)
    assert logical["comparable"] is True
    # Decomposed: SDK/basis が異なれば不可比になり得る
    decomp = are_resources_comparable(sq, sp, resource_stage=RESOURCE_STAGE_DECOMPOSED)
    assert "comparison_kind" in decomp
    report = compare_resource_snapshots(
        [sq, sp],
        resource_stage=RESOURCE_STAGE_DECOMPOSED,
        metric_name="decomposed_gate_count",
    )
    assert len(report["rows"]) == 2
    assert report["rows"][0]["value"] is not None
    # 数値は保持しつつ all_comparable は条件次第
    assert "all_comparable" in report


def test_compiled_measurement_and_budget_rejection():
    pytest.importorskip("qiskit")
    spec = _small_spec()
    syn = synthesize_reversible_cnf(
        spec,
        backend="qiskit",
        include_state_prep=False,
        resource_budget=ResourceBudget(
            resource_stage=RESOURCE_STAGE_COMPILED,
            measure_compiled=True,
            max_compiled_depth=10**9,
            target_basis=("u3", "cx"),
        ),
    )
    assert "compiled" in syn.resources
    assert syn.resources["compiled"].get("compiled_gate_count") is not None

    with pytest.raises(ResourceBudgetExceeded):
        synthesize_reversible_cnf(
            spec,
            backend="qiskit",
            include_state_prep=False,
            resource_budget=ResourceBudget(
                resource_stage=RESOURCE_STAGE_COMPILED,
                measure_compiled=True,
                max_compiled_depth=0,
                target_basis=("u3", "cx"),
            ),
        )


def test_budget_stage_uses_decomposed_by_default():
    pytest.importorskip("qiskit")
    spec = _small_spec()
    # 分解後ゲートが確実に超える小さい上限
    with pytest.raises(ResourceBudgetExceeded) as ei:
        synthesize_reversible_cnf(
            spec,
            backend="qiskit",
            include_state_prep=False,
            resource_budget=ResourceBudget(
                max_gate_count=0, resource_stage="decomposed"
            ),
        )
    assert ei.value.details.get("resource_stage") == "decomposed"


def test_semantics_preserved_across_strategies():
    pytest.importorskip("qiskit")
    spec = _small_spec()
    for strat in ("standard", "min_ancilla"):
        ver = verify_bit_oracle_on_basis_qiskit(spec, synthesis_strategy=strat)
        assert ver["ok"] is True


def test_cardinality_scaling_rows_and_viz(tmp_path):
    pytest.importorskip("qiskit")
    rows = []
    for n, k in [(4, 2), (6, 3), (8, 4)]:
        items = [f"x{i}" for i in range(n)]
        for card in ("binomial", "reversible_counter"):
            if card == "binomial" and n >= 16:
                continue
            try:
                spec = compile_business_problem(
                    items=items,
                    constraints=[{"type": "exactly_k", "items": items, "k": k}],
                    cardinality_synthesis=card,
                )
            except ValueError:
                continue
            syn = synthesize_reversible_cnf(
                spec,
                backend="qiskit",
                include_state_prep=False,
                synthesis_strategy="standard",
            )
            rows.append(
                {
                    "n": n,
                    "num_variables": n,
                    "k": k,
                    "series_key": card,
                    "oracle_decomposed_gate_count": syn.resources.get(
                        "oracle_decomposed_gate_count"
                    ),
                    "ancilla_qubits": syn.num_ancilla,
                    "build_time_s": syn.build_time_s,
                }
            )
    assert any(r["series_key"] == "reversible_counter" for r in rows)
    fig = visualize_oracle_scaling(
        rows,
        metric="oracle_decomposed_gate_count",
        show=False,
        save_path=tmp_path / "scale.png",
    )
    assert fig is not None

    snaps = []
    for backend in ("qiskit", "pennylane"):
        pytest.importorskip(backend if backend != "pennylane" else "pennylane")
        syn = synthesize_reversible_cnf(
            _small_spec(), backend=backend, include_state_prep=False
        )
        snaps.append(snapshot_from_synthesis_result(syn))
    cmp = compare_resource_snapshots(
        snaps,
        resource_stage=RESOURCE_STAGE_LOGICAL,
        metric_name="logical_qubits",
    )
    fig2 = visualize_resource_contract_comparison(
        cmp, show=False, save_path=tmp_path / "contract.png"
    )
    assert fig2 is not None


def test_measure_compiled_helper_standalone():
    pytest.importorskip("qiskit")
    syn = synthesize_reversible_cnf(
        _small_spec(), backend="qiskit", include_state_prep=False
    )
    compiled = measure_compiled_resources_qiskit(syn.circuit, optimization_level=0)
    assert compiled["measurement_status"] == "measured"
    assert compiled["compiled_gate_count"] >= 0
    assert (
        "Physical QPU" not in compiled.get("note", "")
        or "not a Physical" in compiled["note"]
    )


def test_select_strategies_still_works_with_extended_budget():
    pytest.importorskip("qiskit")
    cmp = compare_synthesis_strategies(
        _small_spec(),
        backend="qiskit",
        strategies=["standard", "min_ancilla"],
        resource_budget=ResourceBudget(optimize_for="ancilla", max_ancilla=100),
    )
    assert cmp["selected_strategy"] in ("standard", "min_ancilla")
