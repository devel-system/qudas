"""Tier-1 Public API docstring Examples の実行検証。

optional SDK が必要な例は docstring 側で ``doctest: +SKIP`` としている。
ここではコア依存で動く例だけを対象にする。
"""

from __future__ import annotations

import doctest

import qudas.algorithms.fmqa as fmqa
import qudas.algorithms.solvers as solvers
import qudas.api as api
import qudas.application.boolean_search as boolean_search
import qudas.application.fmqa_app as fmqa_app
import qudas.application.knapsack as knapsack
import qudas.application.maxcut as maxcut
import qudas.application.tsp as tsp
import qudas.pipeline.model as pipeline_model
import qudas.pipeline.pipeline as pipeline
import qudas.qudata.qudata as qudata
import qudas.result.compare as compare_mod


def _assert_doctest(module) -> None:
    failures, tests = doctest.testmod(
        module,
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE,
        raise_on_error=False,
    )
    assert tests > 0, f"no doctests found in {module.__name__}"
    assert failures == 0, f"{failures} doctest failure(s) in {module.__name__}"


def test_api_docstring_examples() -> None:
    _assert_doctest(api)


def test_classical_exact_docstring_examples() -> None:
    _assert_doctest(solvers)


def test_fmqa_algorithm_docstring_examples() -> None:
    _assert_doctest(fmqa)


def test_maxcut_adapter_docstring_examples() -> None:
    _assert_doctest(maxcut)


def test_knapsack_adapter_docstring_examples() -> None:
    _assert_doctest(knapsack)


def test_tsp_adapter_docstring_examples() -> None:
    _assert_doctest(tsp)


def test_boolean_feasibility_docstring_examples() -> None:
    _assert_doctest(boolean_search)


def test_fmqa_application_docstring_examples() -> None:
    _assert_doctest(fmqa_app)


def test_pipeline_model_docstring_examples() -> None:
    _assert_doctest(pipeline_model)


def test_qd_pipeline_docstring_examples() -> None:
    _assert_doctest(pipeline)


def test_qudata_docstring_examples() -> None:
    _assert_doctest(qudata)


def test_comparison_result_docstring_examples() -> None:
    _assert_doctest(compare_mod)
