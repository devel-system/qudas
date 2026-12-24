"""利用者向け Algorithm クラス API。

Examples
--------
>>> from qudas.algorithms import ClassicalExact
>>> from qudas.problem import MaxCutProblem
>>> result = ClassicalExact().run(MaxCutProblem.from_edge_list([(0, 1), (1, 2), (2, 0)]))
>>> result.status, result.problem_objective
('ok', 2.0)
"""

from .base import (
    QdAlgorithm,
    ALGORITHM_CLASS_REGISTRY,
    register_algorithm_class,
    register_custom_algorithm,
    get_algorithm_class,
    list_algorithm_classes,
)
from .solvers import ClassicalExact, DimodExact, QAOA, SimulatedAnnealing
from .vqe import VQE
from .amplitude_estimation import IterativeAmplitudeEstimation
from .amplitude_amplification import AmplitudeAmplification
from .quantum_kernel import QuantumKernel
from .fmqa import FMQA

__all__ = [
    "QdAlgorithm",
    "ClassicalExact",
    "DimodExact",
    "QAOA",
    "SimulatedAnnealing",
    "VQE",
    "IterativeAmplitudeEstimation",
    "AmplitudeAmplification",
    "QuantumKernel",
    "FMQA",
    "ALGORITHM_CLASS_REGISTRY",
    "register_algorithm_class",
    "register_custom_algorithm",
    "get_algorithm_class",
    "list_algorithm_classes",
]
