"""代表的 AlgorithmSpec の登録と Pipeline Model 生成。"""

from __future__ import annotations

from qudas.core.contract import (
    make_experiment_result_contract,
    make_problem_input_contract,
)
from qudas.pipeline.model import QdPipelineModel, ControlFlowSpec
from qudas.pipeline import builtins as _builtins  # noqa: F401 — Step 登録

from .base import AlgorithmSpec
from .registry import register_algorithm
from . import runners as _runners  # noqa: F401 — runner 登録


def _sequential_pipeline(
    name: str,
    type_id: str,
    params=None,
    *,
    input_schema=None,
    output_schema=None,
) -> QdPipelineModel:
    model = QdPipelineModel(
        name=name,
        control_flow=ControlFlowSpec(kind="sequential"),
        input_schema=input_schema,
        output_schema=output_schema,
    )
    model.add_node("solve", type_id, parameters=params or {})
    return model


_RESULT_SCHEMA = make_experiment_result_contract().to_schema_dict()

_CLASSICAL_INPUT_SCHEMA = make_problem_input_contract(
    ["maxcut", "knapsack", "tsp", "binary_optimization"],
    required_attrs=("evaluate", "classical_brute_force"),
).to_schema_dict()

CLASSICAL_EXACT = register_algorithm(
    AlgorithmSpec(
        algorithm_id="classical.exact",
        name="Classical Exact Enumeration",
        version="0.1.0",
        description="Brute-force enumeration for small binary problems (n<=20).",
        input_schema=_CLASSICAL_INPUT_SCHEMA,
        output_schema=_RESULT_SCHEMA,
        parameters={},
        compatible_problems=["maxcut", "knapsack", "tsp"],
        required_dependencies=[],
        backend_requirements=["classical"],
        pipeline_model=_sequential_pipeline(
            "classical_exact",
            "qudas.algorithm.classical_exact",
            input_schema=_CLASSICAL_INPUT_SCHEMA,
            output_schema=_RESULT_SCHEMA,
        ),
        paper={},
    )
)

_ANNEALING_INPUT_SCHEMA = make_problem_input_contract(
    ["maxcut", "knapsack", "tsp", "binary_optimization"],
    required_attrs=("evaluate", "to_model", "reevaluate"),
).to_schema_dict()

ANNEALING_DIMOD = register_algorithm(
    AlgorithmSpec(
        algorithm_id="annealing.dimod_exact",
        name="Annealing via dimod ExactSolver",
        version="0.1.0",
        description="QUBO solve using dimod.ExactSolver through QdAnnealingExecutor.",
        input_schema=_ANNEALING_INPUT_SCHEMA,
        output_schema=_RESULT_SCHEMA,
        parameters={},
        compatible_problems=["maxcut", "knapsack", "tsp", "binary_optimization"],
        required_dependencies=["dimod"],
        backend_requirements=["annealing", "dimod"],
        pipeline_model=_sequential_pipeline(
            "annealing_dimod",
            "qudas.algorithm.annealing_dimod",
            input_schema=_ANNEALING_INPUT_SCHEMA,
            output_schema=_RESULT_SCHEMA,
        ),
        paper={},
    )
)

_QAOA_INPUT_SCHEMA = make_problem_input_contract(
    ["maxcut"],
    required_attrs=("evaluate", "nodes", "edges", "cut_value"),
    semantics={"bit_order": "little_endian"},
).to_schema_dict()

QAOA_QISKIT = register_algorithm(
    AlgorithmSpec(
        algorithm_id="qaoa.qiskit",
        name="QAOA (Qiskit / PennyLane)",
        version="0.2.0",
        description=(
            "Gate-based QAOA supporting Qiskit and PennyLane backends via shared "
            "QUBO->Ising Hamiltonian and QdAlgorithmIR circuit representation."
        ),
        input_schema=_QAOA_INPUT_SCHEMA,
        output_schema=_RESULT_SCHEMA,
        parameters={
            "p": 1,
            "shots": 512,
            "opt_steps": 20,
            "lr": 0.4,
            "seed": None,
            "backend": "qiskit",
            "expectation_mode": "shots",
            "optimizer": "finite_diff",
            "init_params": None,
            "problem_scope": "maxcut",
            "max_qubits": None,
        },
        parameter_schema={
            "type": "object",
            "properties": {
                "p": {"type": "integer", "minimum": 1},
                "shots": {"type": "integer", "minimum": 1},
                "seed": {"type": ["integer", "null"]},
                "opt_steps": {"type": "integer", "minimum": 1},
                "lr": {"type": "number"},
                "backend": {"type": "string", "enum": ["qiskit", "pennylane"]},
                "expectation_mode": {"type": "string", "enum": ["shots", "exact"]},
                "optimizer": {
                    "type": "string",
                    "enum": ["finite_diff", "cobyla", "powell", "nelder-mead", "spsa"],
                },
                "init_params": {"type": ["array", "null"]},
                "problem_scope": {"type": "string", "enum": ["maxcut", "general_qubo"]},
                "max_qubits": {"type": ["integer", "null"], "minimum": 1},
            },
        },
        compatible_problems=["maxcut"],
        required_dependencies=["qiskit", "qiskit-aer", "numpy"],
        backend_requirements=["gate", "qiskit"],
        pipeline_model=_sequential_pipeline(
            "qaoa_qiskit",
            "qudas.algorithm.qaoa_qiskit",
            params={
                "p": 1,
                "shots": 512,
                "opt_steps": 20,
                "lr": 0.4,
                "seed": None,
                "backend": "qiskit",
                "expectation_mode": "shots",
                "optimizer": "finite_diff",
                "init_params": None,
                "problem_scope": "maxcut",
                "max_qubits": None,
            },
            input_schema=_QAOA_INPUT_SCHEMA,
            output_schema=_RESULT_SCHEMA,
        ),
        paper={
            "title": "A Quantum Approximate Optimization Algorithm",
            "authors": "Farhi, Goldstone, Gutmann",
            "arXiv": "1411.4028",
            "note": "Shared QdAlgorithmIR QUBO->Ising formulation across Qiskit and PennyLane.",
        },
    )
)

SIMULATED_ANNEALING = register_algorithm(
    AlgorithmSpec(
        algorithm_id="annealing.simulated_annealing",
        name="Simulated Annealing (dwave-neal)",
        version="0.1.0",
        description="Heuristic simulated annealing for QUBO using neal.SimulatedAnnealingSampler.",
        input_schema=_ANNEALING_INPUT_SCHEMA,
        output_schema=_RESULT_SCHEMA,
        parameters={
            "num_reads": 100,
            "num_sweeps": 1000,
            "beta_range": None,
            "seed": None,
        },
        parameter_schema={
            "type": "object",
            "properties": {
                "num_reads": {"type": "integer", "minimum": 1},
                "num_sweeps": {"type": "integer", "minimum": 1},
                "beta_range": {"type": ["array", "null"]},
                "seed": {"type": ["integer", "null"]},
            },
        },
        compatible_problems=["maxcut", "knapsack", "tsp", "binary_optimization"],
        required_dependencies=["dimod", "dwave-neal"],
        backend_requirements=["annealing", "dimod", "neal"],
        pipeline_model=_sequential_pipeline(
            "simulated_annealing",
            "qudas.algorithm.runner",
            params={
                "algorithm_id": "annealing.simulated_annealing",
                "algorithm_params": {
                    "num_reads": 100,
                    "num_sweeps": 1000,
                    "beta_range": None,
                    "seed": None,
                },
            },
            input_schema=_ANNEALING_INPUT_SCHEMA,
            output_schema=_RESULT_SCHEMA,
        ),
        paper={},
    )
)
