"""VQE 基底状態エネルギー推定 Application Adapter (`vqe.ground_state`) およびユーザー向けファサード。

Hamiltonian 定義（Pauli 項リストまたは辞書）から VQE 実行・基底状態エネルギー推定・
独立固有値検証までを共通 3 階層 I/O と Pipeline 上で提供する。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from qudas.algorithms.base import QdAlgorithm
from qudas.algorithms.vqe import VQE
from qudas.problem.hamiltonian import HamiltonianProblem
from qudas.result.common import QdExperimentResult

from .base import (
    COMMON_EVALUATION_PROPERTIES,
    COMMON_EVALUATION_REQUIRED,
    ApplicationAdapter,
    build_common_evaluation,
    register_application_adapter,
)


@register_application_adapter("vqe.ground_state")
class VQEGroundStateAdapter(ApplicationAdapter):
    """Pauli ハミルトニアンの基底状態エネルギーを VQE で推定する Application Adapter。"""

    adapter_id: str = "vqe.ground_state"
    problem_id: str = "hamiltonian"
    schema_version: str = "1.0.0"
    category: str = "variational_eigenvalue"
    problem_data_kind: str = "hamiltonian_problem"
    required_problem_attrs: Tuple[str, ...] = ("validate", "to_dict", "q0_left_terms")
    default_algorithm: str = "vqe.qiskit"

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["pauli_terms"],
            "properties": {
                "system_name": {"type": "string"},
                "qubit_order": {"type": "string"},
                "pauli_terms": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["pauli", "coeff"],
                        "properties": {
                            "pauli": {"type": "string"},
                            "coeff": {"type": "number"},
                        },
                    },
                },
            },
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": [
                "system_name",
                "num_qubits",
                "estimated_ground_energy",
                "optimal_parameters",
                "global_optimality_guaranteed",
                "convergence_history",
                "evaluation",
            ],
            "properties": {
                "system_name": {"type": "string"},
                "num_qubits": {"type": "integer"},
                "estimated_ground_energy": {"type": "number"},
                "optimal_parameters": {"type": "array"},
                "exact_ground_energy": {"type": ["number", "null"]},
                "gap_to_exact": {"type": ["number", "null"]},
                "exact_energy_at_optimal_params": {"type": ["number", "null"]},
                "global_optimality_guaranteed": {"type": "boolean"},
                "convergence_history": {"type": "array"},
                "ansatz_summary": {"type": "object"},
                "evaluation": {
                    "type": "object",
                    "required": list(COMMON_EVALUATION_REQUIRED),
                    "properties": dict(COMMON_EVALUATION_PROPERTIES),
                },
            },
        }

    def _validate_business_input(self, app_input: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        qorder = str(app_input.get("qubit_order", "q0_left"))
        if qorder not in ("q0_left", "qiskit_little_endian"):
            errors.append(
                f"qubit_order must be 'q0_left' or 'qiskit_little_endian', got {qorder!r}"
            )
        terms = app_input.get("pauli_terms") or []
        lengths = set()
        for idx, item in enumerate(terms):
            pstr = str(item.get("pauli", "")).upper().strip()
            if not pstr or any(ch not in ("I", "X", "Y", "Z") for ch in pstr):
                errors.append(f"pauli_terms[{idx}].pauli invalid: {pstr!r}")
            else:
                lengths.add(len(pstr))
            c = item.get("coeff")
            if (
                isinstance(c, bool)
                or not isinstance(c, (int, float))
                or not math.isfinite(float(c))
            ):
                errors.append(f"pauli_terms[{idx}].coeff must be finite number")
        if len(lengths) > 1:
            errors.append(
                f"All pauli strings must have equal length, got lengths {sorted(lengths)}"
            )
        return errors

    def _build_problem(self, app_input: Dict[str, Any]) -> HamiltonianProblem:  # type: ignore[override]
        terms = [
            (str(t["pauli"]).upper().strip(), float(t["coeff"]))
            for t in app_input["pauli_terms"]
        ]
        return HamiltonianProblem(
            terms=terms,
            name=str(app_input.get("system_name", "hamiltonian_system")),
            qubit_order=str(app_input.get("qubit_order", "q0_left")),
            metadata={
                "system_name": str(app_input.get("system_name", "hamiltonian_system"))
            },
        )

    def _build_output(
        self,
        result: QdExperimentResult,
        problem: HamiltonianProblem,  # type: ignore[override]
        *,
        app_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sol = result.solution if isinstance(result.solution, dict) else {}
        raw = result.raw or {}
        sys_name = str(
            (app_input or {}).get(
                "system_name", problem.metadata.get("system_name", problem.name)
            )
        )
        ansatz_ir = raw.get("ansatz_ir") or {}
        return {
            "system_name": sys_name,
            "num_qubits": problem.num_qubits,
            "estimated_ground_energy": float(sol["ground_energy"]),
            "optimal_parameters": [
                float(v) for v in sol.get("optimal_parameters") or []
            ],
            "exact_ground_energy": sol.get("exact_ground_energy"),
            "gap_to_exact": sol.get("gap_to_exact"),
            "exact_energy_at_optimal_params": sol.get("exact_energy_at_optimal_params"),
            "global_optimality_guaranteed": False,
            "convergence_history": list(raw.get("convergence_history") or []),
            "ansatz_summary": {
                "ansatz": (result.parameters or {}).get("ansatz"),
                "reps": (result.parameters or {}).get("reps"),
                "optimizer": (result.parameters or {}).get("optimizer"),
                "expectation_mode": (result.parameters or {}).get("expectation_mode"),
                "num_gates": ansatz_ir.get("num_gates"),
            },
            "evaluation": build_common_evaluation(result),
        }


class VQEGroundState:
    """Hamiltonian 定義から VQE 基底状態エネルギー推定を実行する高レベル Application クラス。

    Examples
    --------
    >>> from qudas.applications import VQEGroundState  # doctest: +SKIP
    >>> app = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8})  # doctest: +SKIP
    >>> out = app.solve(  # doctest: +SKIP
    ...     backend="pennylane", expectation_mode="exact", max_iter=20, seed=0
    ... )
    >>> out["estimated_ground_energy"]  # doctest: +SKIP
    -1.0
    """

    def __init__(
        self,
        pauli_terms: Union[
            Mapping[str, float], Sequence[Tuple[str, float]], Sequence[Dict[str, Any]]
        ],
        *,
        system_name: str = "hamiltonian_system",
        qubit_order: str = "q0_left",
    ) -> None:
        self.adapter = VQEGroundStateAdapter()
        normalized: List[Dict[str, Any]] = []
        if isinstance(pauli_terms, Mapping):
            for p, c in pauli_terms.items():
                normalized.append({"pauli": str(p), "coeff": float(c)})
        else:
            for item in pauli_terms:
                if isinstance(item, Mapping):
                    normalized.append(
                        {"pauli": str(item["pauli"]), "coeff": float(item["coeff"])}
                    )
                else:
                    normalized.append({"pauli": str(item[0]), "coeff": float(item[1])})
        self.app_input: Dict[str, Any] = {
            "system_name": str(system_name),
            "qubit_order": str(qubit_order),
            "pauli_terms": normalized,
        }
        self.adapter.assert_valid_input(self.app_input)

    def to_problem(self) -> HamiltonianProblem:
        return self.adapter.to_problem(self.app_input)

    def build_pipeline_model(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **algorithm_params: Any,
    ) -> Any:
        eff_alg = (
            algorithm
            if algorithm is not None
            else VQE(**algorithm_params) if algorithm_params else "vqe.qiskit"
        )
        return self.adapter.build_pipeline_model(eff_alg)

    def solve(
        self,
        algorithm: Union[QdAlgorithm, str, None] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """VQE を実行して Application Output を返す。

        ``algorithm is None`` のとき ``**params`` は ``VQE(**params)`` に渡る
        （例: ``backend`` / ``expectation_mode`` / ``max_iter`` / ``seed``）。

        Returns
        -------
        dict
            Adapter の ``output_schema`` 準拠の Application Output。主に読むキー:

            - ``estimated_ground_energy`` / ``optimal_parameters``
            - ``global_optimality_guaranteed`` / ``convergence_history``
            - ``exact_ground_energy`` / ``gap_to_exact`` （参照可能な場合）
            - ``evaluation``

            完全な必須キー一覧は ``self.adapter.output_schema``。

        Examples
        --------
        >>> from qudas.applications import VQEGroundState  # doctest: +SKIP
        >>> app = VQEGroundState(pauli_terms={"Z": 0.6, "X": 0.8})  # doctest: +SKIP
        >>> out = app.solve(  # doctest: +SKIP
        ...     backend="pennylane", expectation_mode="exact", max_iter=20, seed=0
        ... )
        >>> out["estimated_ground_energy"]  # doctest: +SKIP
        -1.0
        """
        if algorithm is None:
            alg_obj: Union[QdAlgorithm, str] = VQE(**params) if params else VQE()
            return self.adapter.execute(self.app_input, algorithm=alg_obj)
        return self.adapter.execute(self.app_input, algorithm=algorithm, **params)


__all__ = [
    "VQEGroundStateAdapter",
    "VQEGroundState",
]
