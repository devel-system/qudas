"""量子カーネル計算アルゴリズム (`QuantumKernel`, algorithm_id="quantum_kernel.qiskit")。

Fidelity Quantum Kernel:
    K(x, x') = |<0| U_phi(x)^dagger U_phi(x') |0>|^2

検証・保証する性質:
- 対称性 (K == K^T) と対角要素 (理論値 1.0) の明示診断
- 有限 shots 時の数値誤差・半正定値性 (PSD) の最小固有値診断と opt-in PSD 射影
- 学習データ (X_train) と推論データ (X_test) の分離計算
- サンプル順序 (`train_sample_ids`, `test_sample_ids`) の厳密保持
- 古典カーネル (RBF / Linear) との定量比較
- Pipeline 経由で後段の古典機械学習 (クラスタリング / 分類等) へ接続可能
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qudas.algorithm.registry import register_algorithm
from qudas.algorithm.runners import _build_runner_provenance, register_runner
from qudas.gate.gate_ir import QdGateIR
from qudas.gate.ir import QdAlgorithmIR
from qudas.problem.kernel import QuantumKernelProblem
from qudas.result.common import QdExperimentResult, ResourceInfo, Timer, TimingBreakdown

from .base import (
    QdAlgorithm,
    _check_optional_seed,
    _check_positive_int,
    register_algorithm_class,
)

SUPPORTED_FEATURE_MAPS = ("zz_feature_map", "angle_ry", "pauli_xyz")


def build_feature_map_ir(
    x: Sequence[float],
    *,
    feature_map: str = "zz_feature_map",
    reps: int = 2,
) -> QdAlgorithmIR:
    """単一サンプル ``x`` の量子特徴マップ回路 U_phi(x) を ``QdAlgorithmIR`` で構築する。"""
    vals = [float(v) for v in x]
    n = len(vals)
    if n < 1:
        raise ValueError("Feature vector must be non-empty")

    gates: List[QdGateIR] = []
    for _ in range(reps):
        if feature_map == "zz_feature_map":
            for q in range(n):
                gates.append(QdGateIR("h", targets=[q]))
                gates.append(QdGateIR("rz", targets=[q], params=[2.0 * vals[q]]))
            for q in range(n - 1):
                angle = 2.0 * (math.pi - vals[q]) * (math.pi - vals[q + 1])
                gates.append(QdGateIR("cx", controls=[q], targets=[q + 1]))
                gates.append(QdGateIR("rz", targets=[q + 1], params=[angle]))
                gates.append(QdGateIR("cx", controls=[q], targets=[q + 1]))
        elif feature_map == "angle_ry":
            for q in range(n):
                gates.append(QdGateIR("ry", targets=[q], params=[vals[q]]))
            for q in range(n - 1):
                gates.append(QdGateIR("cx", controls=[q], targets=[q + 1]))
        elif feature_map == "pauli_xyz":
            for q in range(n):
                gates.append(QdGateIR("rx", targets=[q], params=[vals[q]]))
                gates.append(QdGateIR("ry", targets=[q], params=[vals[q]]))
                gates.append(QdGateIR("rz", targets=[q], params=[vals[q]]))
            for q in range(n - 1):
                gates.append(QdGateIR("cx", controls=[q], targets=[q + 1]))
        else:
            raise ValueError(
                f"Unsupported feature_map: {feature_map!r} (expected one of {SUPPORTED_FEATURE_MAPS})"
            )
    return QdAlgorithmIR(gates=gates, num_qubits=n)


def _diagnose_kernel_matrix(K: np.ndarray) -> Dict[str, Any]:
    """対称性・対角要素・半正定値性 (PSD) を厳密診断する。"""
    sym_err = float(np.max(np.abs(K - K.T))) if K.size else 0.0
    diag = np.diag(K)
    diag_min = float(np.min(diag)) if diag.size else 1.0
    diag_max = float(np.max(diag)) if diag.size else 1.0
    diag_dev = float(np.max(np.abs(diag - 1.0))) if diag.size else 0.0
    K_sym = 0.5 * (K + K.T)
    eigvals = np.linalg.eigvalsh(K_sym)
    min_eig = float(np.min(eigvals)) if eigvals.size else 0.0
    max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
    return {
        "shape": list(K.shape),
        "symmetry_max_error": sym_err,
        "is_symmetric": sym_err <= 1e-8,
        "diagonal_min": diag_min,
        "diagonal_max": diag_max,
        "diagonal_max_deviation_from_one": diag_dev,
        "min_eigenvalue": min_eig,
        "max_eigenvalue": max_eig,
        "is_psd": min_eig >= -1e-8,
    }


def _project_psd(K: np.ndarray) -> Tuple[np.ndarray, float]:
    """対称行列の負固有値を 0 へクリップして最寄りの PSD 行列へ射影する。"""
    K_sym = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K_sym)
    clipped = np.maximum(eigvals, 0.0)
    K_psd = (eigvecs * clipped) @ eigvecs.T
    K_psd = 0.5 * (K_psd + K_psd.T)
    delta = float(np.linalg.norm(K_psd - K, ord="fro"))
    return K_psd, delta


def _kernel_alignment(Ka: np.ndarray, Kb: np.ndarray) -> float:
    """2 つのカーネル行列間のコサイン類似度（Kernel Alignment）を算出する。"""
    num = float(np.sum(Ka * Kb))
    den = float(np.linalg.norm(Ka, ord="fro") * np.linalg.norm(Kb, ord="fro"))
    if den <= 1e-15:
        return 0.0
    return num / den


def _compute_kernel_exact(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray],
    *,
    feature_map: str,
    reps: int,
    backend: str = "qiskit",
) -> Tuple[np.ndarray, Optional[np.ndarray], int, int, int]:
    """状態ベクトル内積二乗で厳密量子カーネル行列を計算する。"""
    n_features = X_a.shape[1]
    states_a: List[np.ndarray] = []
    sample_gate_count = 0
    sample_depth = 0

    if backend == "qiskit":
        from qiskit.quantum_info import Statevector

        for row in X_a:
            ir = build_feature_map_ir(row, feature_map=feature_map, reps=reps)
            qc = ir.to_qiskit()
            sample_gate_count = int(qc.size())
            sample_depth = int(qc.depth())
            states_a.append(
                np.asarray(Statevector.from_instruction(qc).data, dtype=complex)
            )
    elif backend == "pennylane":
        from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane

        for row in X_a:
            ir = build_feature_map_ir(row, feature_map=feature_map, reps=reps)
            sample_gate_count = len(ir.gates)
            sample_depth = reps
            states_a.append(simulate_ir_statevector_pennylane(ir))
    else:
        raise ValueError(f"Unsupported QuantumKernel backend: {backend!r}")

    M_a = np.vstack(states_a)  # (n_a, 2^n)
    overlaps_train = M_a.conj() @ M_a.T
    K_train = np.abs(overlaps_train) ** 2
    K_train = 0.5 * (K_train + K_train.T)
    circuits_run = len(states_a)

    K_test: Optional[np.ndarray] = None
    if X_b is not None:
        states_b: List[np.ndarray] = []
        if backend == "qiskit":
            from qiskit.quantum_info import Statevector

            for row in X_b:
                ir = build_feature_map_ir(row, feature_map=feature_map, reps=reps)
                qc = ir.to_qiskit()
                states_b.append(
                    np.asarray(Statevector.from_instruction(qc).data, dtype=complex)
                )
        else:
            from qudas.exchange.pennylane_io import simulate_ir_statevector_pennylane

            for row in X_b:
                ir = build_feature_map_ir(row, feature_map=feature_map, reps=reps)
                states_b.append(simulate_ir_statevector_pennylane(ir))
        M_b = np.vstack(states_b)
        K_test = np.abs(M_b.conj() @ M_a.T) ** 2
        circuits_run += len(states_b)

    return K_train, K_test, circuits_run, sample_gate_count, sample_depth


def _compute_kernel_shots(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray],
    *,
    feature_map: str,
    reps: int,
    shots: int,
    seed: Optional[int],
    backend: str = "qiskit",
) -> Tuple[np.ndarray, Optional[np.ndarray], int, int, int]:
    """Compute-Uncompute 回路 U(x)^dagger U(x')|0> の |0...0> 頻度でカーネルを推定する。"""
    n_a, n_feat = X_a.shape
    zero_key = "0" * n_feat
    K_train = np.zeros((n_a, n_a), dtype=float)
    circuits_run = 0
    sample_gate_count = 0
    sample_depth = 0

    if backend == "qiskit":
        from qiskit_aer import AerSimulator

        sim = AerSimulator()
        qcs_a = [
            build_feature_map_ir(r, feature_map=feature_map, reps=reps).to_qiskit()
            for r in X_a
        ]

        def eval_pair(qc_left, qc_right, pair_idx: int) -> float:
            nonlocal circuits_run, sample_gate_count, sample_depth
            qc = qc_right.compose(qc_left.inverse())
            qc.measure_all()
            sample_gate_count = int(qc.size())
            sample_depth = int(qc.depth())
            rkw: Dict[str, Any] = {"shots": int(shots)}
            if seed is not None:
                rkw["seed_simulator"] = int(seed) + pair_idx * 131
            counts = sim.run(qc, **rkw).result().get_counts()
            circuits_run += 1
            return float(counts.get(zero_key, 0)) / float(shots)

        pidx = 0
        for i in range(n_a):
            for j in range(i, n_a):
                val = eval_pair(qcs_a[i], qcs_a[j], pidx)
                pidx += 1
                K_train[i, j] = val
                K_train[j, i] = val

        K_test: Optional[np.ndarray] = None
        if X_b is not None:
            n_b = X_b.shape[0]
            qcs_b = [
                build_feature_map_ir(r, feature_map=feature_map, reps=reps).to_qiskit()
                for r in X_b
            ]
            K_test = np.zeros((n_b, n_a), dtype=float)
            for i in range(n_b):
                for j in range(n_a):
                    K_test[i, j] = eval_pair(qcs_b[i], qcs_a[j], pidx)
                    pidx += 1
        return K_train, K_test, circuits_run, sample_gate_count, sample_depth

    if backend == "pennylane":
        from qudas.exchange.pennylane_io import compute_fidelity_shots_pennylane

        irs_a = [
            build_feature_map_ir(r, feature_map=feature_map, reps=reps) for r in X_a
        ]
        pidx = 0
        for i in range(n_a):
            for j in range(i, n_a):
                p_seed = (int(seed) + pidx * 131) if seed is not None else None
                val = compute_fidelity_shots_pennylane(
                    irs_a[i], irs_a[j], shots=shots, seed=p_seed
                )
                pidx += 1
                circuits_run += 1
                K_train[i, j] = val
                K_train[j, i] = val
        sample_gate_count = 2 * len(irs_a[0].gates)
        sample_depth = 2 * reps

        K_test = None
        if X_b is not None:
            n_b = X_b.shape[0]
            irs_b = [
                build_feature_map_ir(r, feature_map=feature_map, reps=reps) for r in X_b
            ]
            K_test = np.zeros((n_b, n_a), dtype=float)
            for i in range(n_b):
                for j in range(n_a):
                    p_seed = (int(seed) + pidx * 131) if seed is not None else None
                    K_test[i, j] = compute_fidelity_shots_pennylane(
                        irs_b[i], irs_a[j], shots=shots, seed=p_seed
                    )
                    pidx += 1
                    circuits_run += 1
        return K_train, K_test, circuits_run, sample_gate_count, sample_depth

    raise ValueError(f"Unsupported QuantumKernel backend: {backend!r}")


@register_runner("quantum_kernel.qiskit")
def run_quantum_kernel(
    problem: Any,
    params: Dict[str, Any],
    package: Any = None,
) -> QdExperimentResult:
    """Fidelity Quantum Kernel Runner。"""
    if (
        not isinstance(problem, QuantumKernelProblem)
        or getattr(problem, "problem_id", None) != "quantum_kernel"
    ):
        raise ValueError(
            "quantum_kernel.qiskit requires QuantumKernelProblem "
            f"(problem_id='quantum_kernel'), got {type(problem).__name__}"
        )
    prob_errors = problem.validate()
    if prob_errors:
        raise ValueError("Invalid QuantumKernelProblem: " + "; ".join(prob_errors))

    timer = Timer()
    feature_map = str(params.get("feature_map", "zz_feature_map"))
    reps = int(params.get("reps", 2))
    execution_mode = str(params.get("execution_mode", "exact")).lower()
    shots = int(params.get("shots", 1024))
    enforce_psd = bool(params.get("enforce_psd", False))
    classical_baseline = str(params.get("classical_baseline", "rbf")).lower()
    seed = params.get("seed", None)
    backend = str(params.get("backend", "qiskit")).lower()

    try:
        if backend == "qiskit":
            import qiskit  # noqa: F401

            if execution_mode == "shots":
                import qiskit_aer  # noqa: F401
        elif backend == "pennylane":
            import pennylane  # noqa: F401
    except ImportError as exc:
        return QdExperimentResult(
            status="error",
            message=f"Required dependency unavailable for QuantumKernel ({backend}/{execution_mode}): {exc}",
            algorithm="quantum_kernel.qiskit",
            backend=backend,
            parameters=dict(params),
            random_seed=seed,
            sense="none",
            provenance=_build_runner_provenance(
                problem=problem,
                package=package,
                algorithm_id="quantum_kernel.qiskit",
                params=params,
                backend=backend,
                backend_capabilities={"paradigm": "gate", "requires_qpu": False},
                conversion_path=["quantum_kernel_problem", f"quantum_kernel:{backend}"],
                conversion_kind="problem_level",
                dependencies=(
                    ("qiskit", "numpy") if backend == "qiskit" else (backend, "numpy")
                ),
                extra={"failure_info": {"status": "error", "message": str(exc)}},
            ),
        )

    if execution_mode == "exact":
        K_train, K_test, circuits_run, gate_count, depth = _compute_kernel_exact(
            problem.X_train,
            problem.X_test,
            feature_map=feature_map,
            reps=reps,
            backend=backend,
        )
    else:
        K_train, K_test, circuits_run, gate_count, depth = _compute_kernel_shots(
            problem.X_train,
            problem.X_test,
            feature_map=feature_map,
            reps=reps,
            shots=shots,
            seed=seed,
            backend=backend,
        )

    raw_frob = float(np.linalg.norm(K_train, ord="fro"))
    raw_diag = _diagnose_kernel_matrix(K_train)
    K_raw = K_train.copy()
    psd_applied = False
    psd_delta = 0.0
    if enforce_psd and not raw_diag["is_psd"]:
        K_train, psd_delta = _project_psd(K_train)
        psd_applied = True
    final_diag = _diagnose_kernel_matrix(K_train)
    final_diag["psd_projection_applied"] = psd_applied
    final_diag["psd_projection_frobenius_delta"] = psd_delta
    final_diag["psd_projection_relative_delta"] = float(
        psd_delta / max(raw_frob, 1e-15)
    )
    final_diag["pre_post_psd_alignment"] = (
        _kernel_alignment(K_raw, K_train) if psd_applied else 1.0
    )
    final_diag["values_in_unit_interval"] = bool(
        np.min(K_train) >= -1e-9 and np.max(K_train) <= 1.0 + 1e-9
    )
    final_diag["train_test_feature_space_consistent"] = (
        True if K_test is None else (not psd_applied)
    )
    final_diag["raw_min_eigenvalue"] = raw_diag["min_eigenvalue"]
    final_diag["raw_is_psd"] = raw_diag["is_psd"]
    final_diag["raw_diagonal_max_deviation_from_one"] = raw_diag[
        "diagonal_max_deviation_from_one"
    ]

    # 古典カーネルとの比較
    classical = problem.classical_kernel_matrix(kernel=classical_baseline)
    K_cls = classical["train_kernel"]
    alignment = _kernel_alignment(K_train, K_cls)
    frob_diff = float(np.linalg.norm(K_train - K_cls, ord="fro"))

    elapsed = timer.elapsed()
    backend_label = (
        f"qiskit_{'statevector' if execution_mode == 'exact' else 'aer'}"
        if backend == "qiskit"
        else f"{backend}_{execution_mode}"
    )

    eff_params = {
        "feature_map": feature_map,
        "reps": reps,
        "execution_mode": execution_mode,
        "shots": shots,
        "enforce_psd": enforce_psd,
        "classical_baseline": classical_baseline,
        "seed": seed,
        "backend": backend,
    }
    prov = _build_runner_provenance(
        problem=problem,
        package=package,
        algorithm_id="quantum_kernel.qiskit",
        params=eff_params,
        backend=backend_label,
        backend_capabilities={
            "paradigm": "gate",
            "simulator": True,
            "requires_qpu": False,
            "num_qubits": problem.num_features,
            "execution_mode": execution_mode,
            "sdk": backend,
        },
        conversion_path=[
            "quantum_kernel_problem",
            f"feature_map:{feature_map}",
            "qd_algorithm_ir",
            backend_label,
        ],
        conversion_kind="problem_level",
        dependencies=("qiskit", "numpy") if backend == "qiskit" else (backend, "numpy"),
        verification_results={
            "is_symmetric": final_diag["is_symmetric"],
            "is_psd": final_diag["is_psd"],
            "psd_projection_applied": psd_applied,
            "diagonal_max_deviation_from_one": final_diag[
                "diagonal_max_deviation_from_one"
            ],
        },
        extra={
            "train_sample_ids": list(problem.train_sample_ids),
            "test_sample_ids": (
                list(problem.test_sample_ids)
                if problem.test_sample_ids is not None
                else None
            ),
            "quantum_role": "kernel_estimation_only",
        },
    )

    solution_payload = {
        "kernel_matrix": K_train.tolist(),
        "test_kernel_matrix": K_test.tolist() if K_test is not None else None,
        "train_sample_ids": list(problem.train_sample_ids),
        "test_sample_ids": (
            list(problem.test_sample_ids)
            if problem.test_sample_ids is not None
            else None
        ),
        "diagnostics": final_diag,
        "classical_comparison": {
            "classical_kernel": classical_baseline,
            "kernel_alignment": alignment,
            "frobenius_distance": frob_diff,
        },
    }

    return QdExperimentResult(
        solution=solution_payload,
        objective_value=None,
        problem_objective=None,
        feasibility=bool(final_diag["is_symmetric"]),
        timing=TimingBreakdown(total_s=elapsed, qpu_s=None),
        backend=backend_label,
        algorithm="quantum_kernel.qiskit",
        parameters=eff_params,
        random_seed=seed,
        resources=ResourceInfo(
            num_qubits=problem.num_features,
            num_variables=problem.num_features,
            shots=(shots * circuits_run if execution_mode == "shots" else None),
            gate_count=gate_count,
            circuit_depth=depth,
            extra={
                "num_circuits_executed": circuits_run,
                "shots_per_circuit": shots if execution_mode == "shots" else None,
                "num_train_samples": problem.num_train,
                "num_test_samples": problem.num_test,
                "feature_map": feature_map,
                "reps": reps,
            },
        ),
        sense="none",
        message=(
            f"QuantumKernel ({feature_map}, {execution_mode}) computed "
            f"{K_train.shape[0]}x{K_train.shape[1]} train kernel"
            + (
                f" and {K_test.shape[0]}x{K_test.shape[1]} test kernel"
                if K_test is not None
                else ""
            )
            + f" (min_eig={final_diag['min_eigenvalue']:.4e}, psd={final_diag['is_psd']})."
        ),
        provenance=prov,
        raw={
            "diagnostics": final_diag,
            "classical_kernel_matrix": K_cls.tolist(),
            "classical_comparison": {
                "classical_kernel": classical_baseline,
                "kernel_alignment": alignment,
                "frobenius_distance": frob_diff,
            },
        },
    )


@register_algorithm_class
class QuantumKernel(QdAlgorithm):
    """Fidelity 量子カーネル計算アルゴリズム（``quantum_kernel.qiskit``）。

    Notes
    -----
    ``run`` は ``QdExperimentResult`` を返す。``solution`` で主に読むキー:

    - ``kernel_matrix`` / ``test_kernel_matrix``
    - ``diagnostics`` （例: ``shape`` / ``is_psd``）
    - ``classical_comparison`` / ``train_sample_ids`` / ``test_sample_ids``

    Examples
    --------
    >>> from qudas.algorithms import QuantumKernel  # doctest: +SKIP
    >>> from qudas.problem import QuantumKernelProblem  # doctest: +SKIP
    >>> problem = QuantumKernelProblem(  # doctest: +SKIP
    ...     X_train=[[0.1, 0.2], [0.2, 0.1], [2.4, 2.5], [2.5, 2.3]],
    ... )
    >>> result = QuantumKernel(  # doctest: +SKIP
    ...     feature_map="zz_feature_map", reps=1, execution_mode="exact", backend="qiskit"
    ... ).run(problem)
    >>> result.solution["diagnostics"]["shape"], result.solution["diagnostics"]["is_psd"]  # doctest: +SKIP
    ([4, 4], True)
    """

    algorithm_id = "quantum_kernel.qiskit"
    name = "Quantum Fidelity Kernel"
    version = "0.1.0"
    description = (
        "Fidelity quantum kernel matrix estimator supporting ZZFeatureMap/AngleRY/PauliXYZ, "
        "exact and shot-based execution, PSD diagnostics, and train/test separation."
    )
    category = "quantum_kernel"
    compatible_problems = ("quantum_kernel",)
    required_dependencies = ("qiskit", "numpy")
    required_dependencies_by_backend = {
        "qiskit": ("qiskit", "numpy"),
        "pennylane": ("pennylane", "numpy"),
    }
    backend_requirements = ("gate", "qiskit")
    required_problem_attrs = ("validate", "X_train", "train_sample_ids")
    problem_data_kind = "quantum_kernel_problem"
    io_semantics = {"task": "kernel_estimation", "quantum_role": "kernel_matrix_only"}
    pipeline_step_type_id = "qudas.algorithm.runner"

    _ALLOWED_KEYS = frozenset(
        {
            "feature_map",
            "reps",
            "execution_mode",
            "shots",
            "enforce_psd",
            "classical_baseline",
            "seed",
            "backend",
        }
    )

    def __init__(
        self,
        feature_map: str = "zz_feature_map",
        reps: int = 2,
        execution_mode: str = "exact",
        shots: int = 1024,
        enforce_psd: bool = False,
        classical_baseline: str = "rbf",
        seed: Optional[int] = None,
        backend: str = "qiskit",
    ) -> None:
        super().__init__(
            feature_map=feature_map,
            reps=reps,
            execution_mode=execution_mode,
            shots=shots,
            enforce_psd=enforce_psd,
            classical_baseline=classical_baseline,
            seed=seed,
            backend=backend,
        )
        if self.backend == "pennylane":
            self.required_dependencies = ("pennylane", "numpy")
            self.backend_requirements = ("gate", "pennylane")
        elif self.execution_mode == "shots":
            self.required_dependencies = ("qiskit", "qiskit-aer", "numpy")

    @property
    def feature_map(self) -> str:
        return str(self._parameters["feature_map"])

    @property
    def reps(self) -> int:
        return int(self._parameters["reps"])

    @property
    def execution_mode(self) -> str:
        return str(self._parameters["execution_mode"])

    @property
    def shots(self) -> int:
        return int(self._parameters["shots"])

    @property
    def enforce_psd(self) -> bool:
        return bool(self._parameters["enforce_psd"])

    @property
    def seed(self) -> Optional[int]:
        return self._parameters["seed"]

    @property
    def backend(self) -> str:
        return str(self._parameters["backend"])

    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        super().validate_parameters(params)
        unknown = sorted(set(params.keys()) - cls._ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"QuantumKernel received unknown parameters: {unknown} "
                f"(allowed={sorted(cls._ALLOWED_KEYS)})"
            )
        feature_map = str(params.get("feature_map", "zz_feature_map"))
        if feature_map not in SUPPORTED_FEATURE_MAPS:
            raise ValueError(
                f"feature_map must be one of {SUPPORTED_FEATURE_MAPS}, got {feature_map!r}"
            )
        reps = _check_positive_int("reps", params.get("reps", 2))
        execution_mode = str(params.get("execution_mode", "exact")).lower()
        if execution_mode not in ("exact", "shots"):
            raise ValueError(
                f"execution_mode must be 'exact' or 'shots', got {execution_mode!r}"
            )
        shots = _check_positive_int("shots", params.get("shots", 1024))
        enforce_psd = bool(params.get("enforce_psd", False))
        classical_baseline = str(params.get("classical_baseline", "rbf")).lower()
        if classical_baseline not in ("rbf", "linear"):
            raise ValueError(
                f"classical_baseline must be 'rbf' or 'linear', got {classical_baseline!r}"
            )
        seed = _check_optional_seed(params.get("seed", None))
        backend = str(params.get("backend", "qiskit")).lower()
        if backend not in ("qiskit", "pennylane"):
            raise ValueError(
                f"backend must be 'qiskit' or 'pennylane', got {backend!r}"
            )
        return {
            "feature_map": feature_map,
            "reps": reps,
            "execution_mode": execution_mode,
            "shots": shots,
            "enforce_psd": enforce_psd,
            "classical_baseline": classical_baseline,
            "seed": seed,
            "backend": backend,
        }


QUANTUM_KERNEL_SPEC = register_algorithm(
    QuantumKernel.build_spec(
        default_parameters={
            "feature_map": "zz_feature_map",
            "reps": 2,
            "execution_mode": "exact",
            "shots": 1024,
            "enforce_psd": False,
            "classical_baseline": "rbf",
            "seed": None,
            "backend": "qiskit",
        }
    )
)

__all__ = [
    "QuantumKernel",
    "QUANTUM_KERNEL_SPEC",
    "SUPPORTED_FEATURE_MAPS",
    "build_feature_map_ir",
    "run_quantum_kernel",
]
