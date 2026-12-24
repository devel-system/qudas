"""v0.3.7 Phase A 回帰テスト:
1. 多段 Conversion における定数項欠落・情報損失の伝播と独立全割当て検証
2. 報告された 10 経路の修復および中間 QUBO 経由時の虚偽 Lossless 防止
3. 定数項ゼロ vs 非ゼロ、相殺・二重計上防止、APPROXIMATE vs constant_shift_only 区別
4. TSP / Knapsack / MaxCut の共通評価情報（timing / resources）と未計測非補完契約
"""

from __future__ import annotations

import itertools
import pytest

from qudas import QdAnnealingIR
from qudas.algorithms import ClassicalExact
from qudas.application import (
    KnapsackResourceAllocationAdapter,
    MaxCutNetworkPartitionAdapter,
    TSPRouteOptimizationAdapter,
)
from qudas.core.contract import DataContract, IOLayer, check_contract_compatibility
from qudas.exchange import (
    check_conversion,
    convert,
    port_annealing,
    safe_convert,
    verify_annealing_equivalence,
)
from qudas.model.conversion import ConversionError
from qudas.model.graph import ConversionGraph
from qudas.model.schema import ConversionKind
from qudas.problem import TSPProblem
from qudas.result.common import QdExperimentResult, ResourceInfo, TimingBreakdown


def _independent_eval_qubo_dict(
    qubo: dict, assignment: dict, offset: float = 0.0
) -> float:
    """変換器コードとは完全に独立した E(x) = sum Q_{ij} x_i x_j + c 計算。"""
    total = float(offset)
    for (i, j), coeff in qubo.items():
        total += float(coeff) * int(assignment[str(i)]) * int(assignment[str(j)])
    return total


def _make_sample_ir(offset: float = 4.5) -> QdAnnealingIR:
    qubo = {
        ("v0", "v0"): -1.5,
        ("v1", "v1"): 2.0,
        ("v2", "v2"): -0.75,
        ("v0", "v1"): 3.25,
        ("v1", "v2"): -2.5,
        ("v0", "v2"): 1.25,
    }
    return QdAnnealingIR(qubo=qubo, offset=offset)


def _all_assignments(vars_list):
    for bits in itertools.product((0, 1), repeat=len(vars_list)):
        yield dict(zip(vars_list, bits))


# ---------------------------------------------------------------------------
# 1. 報告された 10 経路を含む全 30 経路の独立全割当て検証
# ---------------------------------------------------------------------------
REPORTED_10_PATHS = [
    ("dimod_bqm", "annealing_ir"),
    ("dimod_bqm", "ising"),
    ("dimod_bqm", "amplify"),
    ("dimod_bqm", "pyqubo"),
    ("dimod_bqm", "sympy"),
    ("ising", "dimod_bqm"),
    ("ising", "amplify"),
    ("pyqubo", "dimod_bqm"),
    ("pyqubo", "ising"),
    ("pyqubo", "amplify"),
]


@pytest.mark.parametrize("src,dst", REPORTED_10_PATHS)
def test_reported_10_paths_preserve_exact_energy_and_match_independent_audit(src, dst):
    pytest.importorskip("dimod")
    pytest.importorskip("amplify")
    pytest.importorskip("pyqubo")
    pytest.importorskip("sympy")

    truth = _make_sample_ir(offset=4.5)
    src_obj, _ = safe_convert(truth, "annealing_ir", src)

    out, rep = safe_convert(src_obj, src, dst)
    assert rep.success
    assert rep.kind == ConversionKind.LOSSLESS
    assert rep.semantic_equivalence == "exact_energy"
    assert rep.preserves_energy is True
    assert rep.preserves_argmin is True
    assert rep.is_constant_shift_only is False
    assert "qubo" not in (rep.details.get("formats") or [])[1:-1]

    verdict = verify_annealing_equivalence(truth, "annealing_ir", out, dst)
    assert verdict.passed, f"{src}->{dst} failed independent audit: {verdict.message}"
    assert abs(verdict.details["constant_delta"]) < 1e-9


def test_all_30_annealing_format_permutations_zero_false_lossless():
    pytest.importorskip("dimod")
    pytest.importorskip("amplify")
    pytest.importorskip("pyqubo")
    pytest.importorskip("sympy")

    formats = ["annealing_ir", "dimod_bqm", "ising", "amplify", "pyqubo", "sympy"]
    truth = _make_sample_ir(offset=4.5)
    objs = {"annealing_ir": truth}
    for fmt in formats[1:]:
        objs[fmt], _ = safe_convert(truth, "annealing_ir", fmt)

    for src, dst in itertools.permutations(formats, 2):
        out, rep = safe_convert(objs[src], src, dst)
        verdict = verify_annealing_equivalence(truth, "annealing_ir", out, dst)
        # 自己申告が exact_energy なら独立検証も必ず一致する（虚偽 Lossless ゼロ）
        if rep.preserves_energy:
            assert verdict.passed, f"False lossless on {src}->{dst}: {rep.details}"


# ---------------------------------------------------------------------------
# 2. 中間 QUBO 経由の多段変換で情報損失を伝播・追跡・拒否できること
# ---------------------------------------------------------------------------
def _build_qubo_forced_multihop_graph() -> ConversionGraph:
    """意図的に annealing_ir 直結を省き、中間 'qubo' 経由のみを通る多段グラフ。"""
    from qudas.exchange.capabilities import _build_converters

    convs = _build_converters()
    g = ConversionGraph()
    g.register(
        "dimod_bqm",
        "qubo",
        ConversionKind.LOSSLESS,
        converter=convs[("dimod_bqm", "qubo")],
        may_drop_constant=True,
    )
    g.register(
        "ising",
        "qubo",
        ConversionKind.LOSSLESS,
        converter=convs[("ising", "qubo")],
        may_drop_constant=True,
    )
    g.register(
        "pyqubo",
        "qubo",
        ConversionKind.LOSSLESS,
        converter=convs[("pyqubo", "qubo")],
        may_drop_constant=True,
    )
    g.register(
        "qubo",
        "annealing_ir",
        ConversionKind.LOSSLESS,
        converter=convs[("qubo", "annealing_ir")],
    )
    g.register(
        "qubo",
        "dimod_bqm",
        ConversionKind.LOSSLESS,
        converter=convs[("qubo", "dimod_bqm")],
    )
    g.register(
        "qubo", "ising", ConversionKind.LOSSLESS, converter=convs[("qubo", "ising")]
    )
    g.register(
        "annealing_ir",
        "dimod_bqm",
        ConversionKind.LOSSLESS,
        converter=convs[("annealing_ir", "dimod_bqm")],
    )
    return g


@pytest.mark.parametrize(
    "src,dst",
    [
        ("dimod_bqm", "annealing_ir"),
        ("dimod_bqm", "ising"),
        ("ising", "dimod_bqm"),
        ("ising", "annealing_ir"),
        ("pyqubo", "dimod_bqm"),
        ("pyqubo", "ising"),
    ],
)
def test_multihop_intermediate_qubo_tracks_constant_drop_and_refuses_lossless(src, dst):
    pytest.importorskip("dimod")
    pytest.importorskip("pyqubo")

    truth = _make_sample_ir(offset=4.5)
    src_obj, _ = safe_convert(truth, "annealing_ir", src)
    g = _build_qubo_forced_multihop_graph()

    # 既定の safe_convert は途中エッジでの定数項欠落を必ず拒否する
    with pytest.raises(ConversionError) as exc_info:
        g.safe_convert(src_obj, src, dst)
    err_rep = exc_info.value.report
    assert err_rep is not None
    assert err_rep.success is False
    assert err_rep.is_constant_shift_only is True
    assert err_rep.preserves_energy is False
    assert err_rep.preserves_argmin is True
    assert err_rep.constant_offset_dropped == pytest.approx(4.5)
    assert err_rep.details["has_intermediate_loss"] is True

    # allow_constant_shift=True で明示許可した場合は数値・符号・位置・規則が正確に記録される
    out, rep = g.safe_convert(src_obj, src, dst, allow_constant_shift=True)
    assert rep.success is True
    assert rep.kind == ConversionKind.APPROXIMATE
    assert rep.semantic_equivalence == "constant_shift_only"
    assert rep.is_constant_shift_only is True
    assert rep.preserves_energy is False
    assert rep.preserves_argmin is True
    assert rep.constant_offset_dropped == pytest.approx(4.5)
    assert rep.details["total_energy_shift"] == pytest.approx(-4.5)
    assert rep.details["declared_kind"] == "lossless"
    assert rep.details["path_kind"] == "approximate"
    assert len(rep.details["constant_shifts"]) == 1
    shift0 = rep.details["constant_shifts"][0]
    assert shift0["edge"] == f"{src}->qubo"
    assert shift0["edge_index"] == 0
    assert shift0["sign"] == "subtracted"
    assert shift0["dropped_constant"] == pytest.approx(4.5)
    assert "normalization_rule" in shift0

    # 各エッジ区分と経路区分の分離確認
    edges = rep.details["edges"]
    assert edges[0]["declared_kind"] == "lossless"
    assert edges[0]["runtime_kind"] == "approximate"
    assert edges[0]["semantic_equivalence"] == "constant_shift_only"
    assert edges[1]["runtime_kind"] == "lossless"
    assert edges[1]["semantic_equivalence"] == "exact_energy"

    # 独立全割当て列挙: 厳密エネルギーは不一致、定数シフト許容では一致・ΔE=4.5
    strict = verify_annealing_equivalence(
        truth, "annealing_ir", out, dst, allow_constant_shift=False
    )
    shifted = verify_annealing_equivalence(
        truth, "annealing_ir", out, dst, allow_constant_shift=True
    )
    assert strict.passed is False
    assert shifted.passed is True
    assert shifted.details["argmin_match"] is True
    assert shifted.details["constant_delta"] == pytest.approx(4.5)

    # さらに独自の全 2^n 列挙でも直接検算
    for assign in _all_assignments(["v0", "v1", "v2"]):
        e_orig = _independent_eval_qubo_dict(truth.qubo, assign, offset=truth.offset)
        if dst == "annealing_ir":
            e_conv = _independent_eval_qubo_dict(out.qubo, assign, offset=out.offset)
        elif dst == "dimod_bqm":
            e_conv = float(out.energy(assign))
        else:
            s_assign = {k: (1 if v == 1 else -1) for k, v in assign.items()}
            e_conv = float(out["offset"])
            for k, h in out["linear"].items():
                e_conv += float(h) * s_assign[k]
            for (u, v), j in out["quadratic"].items():
                e_conv += float(j) * s_assign[u] * s_assign[v]
        assert (e_orig - e_conv) == pytest.approx(4.5, abs=1e-9)


def test_zero_offset_vs_nonzero_offset_distinction_on_multihop():
    pytest.importorskip("dimod")

    g = _build_qubo_forced_multihop_graph()
    ir_zero = _make_sample_ir(offset=0.0)
    bqm_zero = ir_zero.to_dimod_bqm()

    # offset == 0 なら qubo を経由してもエネルギー厳密一致（exact_energy）
    out_zero, rep_zero = g.safe_convert(bqm_zero, "dimod_bqm", "annealing_ir")
    assert rep_zero.kind == ConversionKind.LOSSLESS
    assert rep_zero.semantic_equivalence == "exact_energy"
    assert rep_zero.preserves_energy is True
    assert rep_zero.preserves_argmin is True
    assert rep_zero.is_constant_shift_only is False
    assert rep_zero.constant_offset_dropped == pytest.approx(0.0)
    assert verify_annealing_equivalence(
        ir_zero, "annealing_ir", out_zero, "annealing_ir"
    ).passed

    # offset != 0 なら拒否される
    ir_neg = _make_sample_ir(offset=-2.25)
    bqm_neg = ir_neg.to_dimod_bqm()
    with pytest.raises(ConversionError):
        g.safe_convert(bqm_neg, "dimod_bqm", "annealing_ir")
    _, rep_neg = g.safe_convert(
        bqm_neg, "dimod_bqm", "annealing_ir", allow_constant_shift=True
    )
    assert rep_neg.constant_offset_dropped == pytest.approx(-2.25)
    assert rep_neg.details["constant_shifts"][0]["sign"] == "added"
    assert rep_neg.details["total_energy_shift"] == pytest.approx(2.25)


# ---------------------------------------------------------------------------
# 3. 複数損失の合成: 不正相殺・二重計上防止、APPROXIMATE と constant_shift_only の区別
# ---------------------------------------------------------------------------
def test_multiple_shifts_do_not_silently_cancel_or_double_count():
    g = ConversionGraph()
    g.register(
        "f0",
        "f1",
        ConversionKind.LOSSLESS,
        converter=lambda x: {"v": x["v"] - 5.0},
        may_drop_constant=True,
        loss_inspector=lambda _a, _b: [{"loss_type": "constant_offset", "amount": 5.0}],
    )
    g.register(
        "f1",
        "f2",
        ConversionKind.LOSSLESS,
        converter=lambda x: {"v": x["v"] + 5.0},
        may_drop_constant=True,
        loss_inspector=lambda _a, _b: [
            {"loss_type": "constant_offset", "amount": -5.0}
        ],
    )

    # +5.0 と -5.0 の正味和は 0.0 だが、中間で 2 回のシフトが起きたため無損失扱いしない
    with pytest.raises(ConversionError):
        g.safe_convert({"v": 10.0}, "f0", "f2")

    _, rep = g.safe_convert({"v": 10.0}, "f0", "f2", allow_constant_shift=True)
    assert rep.is_constant_shift_only is True
    assert rep.preserves_energy is False
    assert rep.preserves_argmin is True
    assert rep.constant_offset_dropped == pytest.approx(0.0)
    assert rep.details["cumulative_abs_constant_shift"] == pytest.approx(10.0)
    assert rep.details["constant_shifts_canceled"] is True
    assert len(rep.details["constant_shifts"]) == 2

    # 2 重計上されないことも確認（qubo -> annealing_ir -> qubo で offset は 2 回目 0）
    g2 = ConversionGraph()
    g2.register(
        "annealing_ir",
        "qubo",
        ConversionKind.LOSSLESS,
        converter=lambda ir: dict(ir.qubo),
        may_drop_constant=True,
    )
    g2.register(
        "qubo",
        "mid_ir",
        ConversionKind.LOSSLESS,
        converter=lambda q: QdAnnealingIR(qubo=dict(q), offset=0.0),
    )
    g2.register(
        "mid_ir",
        "qubo2",
        ConversionKind.LOSSLESS,
        converter=lambda ir: dict(ir.qubo),
        may_drop_constant=True,
    )
    ir = _make_sample_ir(offset=3.5)
    _, rep2 = g2.convert(ir, "annealing_ir", "qubo2")
    assert rep2.constant_offset_dropped == pytest.approx(3.5)
    assert len(rep2.details["constant_shifts"]) == 1


def test_approximate_and_constant_shift_only_are_distinct():
    g = ConversionGraph()
    g.register(
        "a",
        "qubo",
        ConversionKind.LOSSLESS,
        converter=lambda ir: dict(ir.qubo),
        may_drop_constant=True,
    )
    g.register(
        "qubo", "approx_tgt", ConversionKind.APPROXIMATE, converter=lambda q: dict(q)
    )

    # 一般 APPROXIMATE を含む経路は allow_constant_shift=True だけでは許可されない
    ir = _make_sample_ir(offset=2.0)
    with pytest.raises(ConversionError):
        g.safe_convert(
            ir, "a", "approx_tgt", allow_constant_shift=True, allow_approximate=False
        )

    _, rep = g.safe_convert(ir, "a", "approx_tgt", allow_approximate=True)
    assert rep.kind == ConversionKind.APPROXIMATE
    assert rep.semantic_equivalence == "approximate"
    assert rep.is_constant_shift_only is False
    assert rep.preserves_energy is False
    assert rep.preserves_argmin is False


def test_contract_distinguishes_energy_vs_argmin_preservation():
    src = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="annealing_model",
        conversion_format="annealing_ir",
        semantics={"preserve_energy": True},
    )
    tgt_qubo = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="qubo_model",
        conversion_format="qubo",
    )
    compat_energy = check_contract_compatibility(src, tgt_qubo)
    assert compat_energy.compatible is False

    src_argmin = DataContract(
        layer=IOLayer.FRAMEWORK,
        data_kind="annealing_model",
        conversion_format="annealing_ir",
        semantics={"preserve_argmin": True},
    )
    compat_argmin = check_contract_compatibility(src_argmin, tgt_qubo)
    assert compat_argmin.compatible is True
    assert compat_argmin.preserves_energy is False
    assert compat_argmin.preserves_argmin is True


def test_unsupported_conversion_refused_and_single_step_api_compatible():
    assert check_conversion("gate", "annealing").kind == ConversionKind.UNSUPPORTED
    with pytest.raises(ConversionError):
        safe_convert(
            {}, "gate", "annealing", allow_approximate=True, allow_constant_shift=True
        )

    # 単一 Step 互換 API (convert / port_annealing) が動作維持
    ir = _make_sample_ir(offset=2.5)
    bqm, rep = port_annealing(ir, "annealing_ir", "dimod_bqm")
    assert rep.kind == ConversionKind.LOSSLESS
    assert verify_annealing_equivalence(ir, "annealing_ir", bqm, "dimod_bqm").passed
    q, rep_q = convert(ir, "annealing_ir", "qubo")
    assert rep_q.is_constant_shift_only is True
    assert rep_q.constant_offset_dropped == pytest.approx(2.5)
    assert isinstance(q, dict)


# ---------------------------------------------------------------------------
# 4. TSP / MaxCut / Knapsack 共通評価情報（timing / resources）の整合
# ---------------------------------------------------------------------------
def test_tsp_maxcut_knapsack_common_evaluation_timing_and_resources():
    mc_out = MaxCutNetworkPartitionAdapter().execute(
        {"nodes": ["a", "b", "c"], "edges": [("a", "b", 1.0), ("b", "c", 2.0)]},
        ClassicalExact(),
    )
    ks_out = KnapsackResourceAllocationAdapter().execute(
        {
            "items": [
                {"name": "x", "value": 5, "weight": 2},
                {"name": "y", "value": 4, "weight": 3},
            ],
            "capacity": 4,
        },
        ClassicalExact(),
    )
    tsp_out = TSPRouteOptimizationAdapter().execute(
        {
            "cities": [
                {"name": "HQ", "x": 0, "y": 0},
                {"name": "A", "x": 3, "y": 0},
                {"name": "B", "x": 3, "y": 4},
            ],
            "constraints": {"start_city": "HQ"},
        },
        ClassicalExact(),
    )

    for label, adapter, out in (
        ("maxcut", MaxCutNetworkPartitionAdapter(), mc_out),
        ("knapsack", KnapsackResourceAllocationAdapter(), ks_out),
        ("tsp", TSPRouteOptimizationAdapter(), tsp_out),
    ):
        ev = out["evaluation"]
        assert "timing" in ev, f"{label} missing evaluation.timing"
        assert "resources" in ev, f"{label} missing evaluation.resources"
        assert isinstance(ev["timing"], dict)
        assert isinstance(ev["resources"], dict)
        assert isinstance(ev["timing"].get("total_s"), float)
        assert ev["timing"]["total_s"] >= 0.0
        req_fields = set(adapter.output_schema["properties"]["evaluation"]["required"])
        assert {"algorithm", "backend", "timing", "resources"} <= req_fields


def test_tsp_unmeasured_timing_is_not_coerced_to_zero():
    """未計測の TimingBreakdown フィールドを 0.0 で補完しないこと。"""
    prob = TSPProblem(distances=[[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    # total_s を未計測 (None) のままにした QdExperimentResult を渡す
    res = QdExperimentResult(
        solution={"tour": [0, 1, 2]},
        problem_objective=4.0,
        objective_value=4.0,
        feasibility=True,
        timing=TimingBreakdown(total_s=None),
        resources=ResourceInfo(),
        algorithm="classical.exact",
        backend="mock",
    )
    out = TSPRouteOptimizationAdapter().from_result(res, problem=prob)
    assert out["evaluation"]["timing"] == {}
    assert "total_s" not in out["evaluation"]["timing"]
    assert out["evaluation"]["resources"] == {}
