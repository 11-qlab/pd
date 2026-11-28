from purediscover.quantum_frontier_ext.loaders import (
    load_eliashberg_hydrides, load_eliashberg_all, load_ligo_events,
    load_muon_g2, load_hepdata_table, load_qdataset_calibration,
)
from purediscover.quantum_frontier_ext.benchmarks import (
    allen_dynes, kerr_qnm_fit, sisso_tc_formula, benchmark_dataset,
)
from purediscover.quantum_frontier_ext.pauli_router import (
    pauli_string_to_matrix, hamiltonian_to_expectations, sample_from_pauli_hamiltonian,
)
from purediscover.quantum_frontier_ext.residual_anomaly import (
    scan_residuals, classify_residual, AnomalyReport,
)
from purediscover.quantum_frontier_ext.experiment_discriminator import (
    propose_discriminating_experiment, grammar_gap_report,
)

__all__ = [
    "load_eliashberg_hydrides", "load_eliashberg_all", "load_ligo_events",
    "load_muon_g2", "load_hepdata_table", "load_qdataset_calibration",
    "allen_dynes", "kerr_qnm_fit", "sisso_tc_formula", "benchmark_dataset",
    "pauli_string_to_matrix", "hamiltonian_to_expectations", "sample_from_pauli_hamiltonian",
    "scan_residuals", "classify_residual", "AnomalyReport",
    "propose_discriminating_experiment", "grammar_gap_report",
]
