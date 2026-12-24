"""Problem Library。"""

from .base import QdProblem, OptimizationProblem
from .binary import BinaryOptimizationProblem
from .maxcut import MaxCutProblem
from .knapsack import KnapsackProblem
from .tsp import TSPProblem
from .hamiltonian import HamiltonianProblem
from .amplitude import AmplitudeEstimationProblem
from .grover import GroverSearchProblem
from .kernel import QuantumKernelProblem
from .blackbox import BlackBoxBinaryProblem
from .registry import list_problems, get_problem_class, PROBLEM_REGISTRY

__all__ = [
    "QdProblem",
    "OptimizationProblem",
    "BinaryOptimizationProblem",
    "MaxCutProblem",
    "KnapsackProblem",
    "TSPProblem",
    "HamiltonianProblem",
    "AmplitudeEstimationProblem",
    "GroverSearchProblem",
    "QuantumKernelProblem",
    "BlackBoxBinaryProblem",
    "list_problems",
    "get_problem_class",
    "PROBLEM_REGISTRY",
]
