"""利用者向け Algorithm クラス API。

Example
-------
>>> from qudas.algorithms import ClassicalExact, DimodExact, QAOA
>>> algorithms = [
...     ClassicalExact(),
...     DimodExact(),
...     QAOA(p=2, shots=1024, opt_steps=50, seed=42),
... ]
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
