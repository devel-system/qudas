"""Model Exchange: Import / Port / Capability / Verify。"""

from .capabilities import (
    ConversionCapability,
    list_capabilities,
    check_conversion,
    convert,
    safe_convert,
    list_openqasm3_features,
    ensure_graph_initialized,
)
from .gate_io import (
    import_qiskit_circuit,
    import_openqasm,
    export_qiskit,
    export_openqasm2,
    export_openqasm3,
    port_gate,
    openqasm3_capability_report,
)
from .annealing_io import port_annealing
from .adapt import adapt_qaoa_to_problem
from .normalize import bitstring_to_assignment, normalize_framework_output
from .verify import (
    SemanticCheckResult,
    verify_annealing_equivalence,
    verify_qubo_equivalence,
    verify_qubo_energy,
    verify_ising_energy,
    verify_unitary_equivalence,
    verify_measurement_probabilities,
    verify_measurement_objective_correspondence,
    verify_framework_output_contract,
    verify_pipeline_types,
)
from .qir_contract import get_qir_contract

__all__ = [
    "ConversionCapability",
    "list_capabilities",
    "check_conversion",
    "convert",
    "safe_convert",
    "list_openqasm3_features",
    "ensure_graph_initialized",
    "import_qiskit_circuit",
    "import_openqasm",
    "export_qiskit",
    "export_openqasm2",
    "export_openqasm3",
    "port_gate",
    "openqasm3_capability_report",
    "port_annealing",
    "adapt_qaoa_to_problem",
    "bitstring_to_assignment",
    "normalize_framework_output",
    "SemanticCheckResult",
    "verify_annealing_equivalence",
    "verify_qubo_equivalence",
    "verify_qubo_energy",
    "verify_ising_energy",
    "verify_unitary_equivalence",
    "verify_measurement_probabilities",
    "verify_measurement_objective_correspondence",
    "verify_framework_output_contract",
    "verify_pipeline_types",
    "get_qir_contract",
]
