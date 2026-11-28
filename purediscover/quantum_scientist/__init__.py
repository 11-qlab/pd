"""Quantum scientist package.

Attributes are loaded lazily — `from purediscover.quantum_scientist import
QuantumScientist` still works, but `import purediscover.quantum_scientist`
does not eagerly trigger the full import chain.

This matters because loaders.py imports data_pull.py, which triggers
quantum_scientist.__init__ if it runs at module load. Lazy loading
removes that cycle regardless of import order.
"""

__all__ = ["DATASETS", "METHODS", "BASELINES", "QuantumScientist"]


def __getattr__(name):
    if name == "DATASETS":
        from purediscover.quantum_scientist.datasets import DATASETS
        return DATASETS
    if name == "METHODS":
        from purediscover.quantum_scientist.methods import METHODS
        return METHODS
    if name == "BASELINES":
        from purediscover.quantum_scientist.baselines import BASELINES
        return BASELINES
    if name == "QuantumScientist":
        from purediscover.quantum_scientist.core import QuantumScientist
        return QuantumScientist
    raise AttributeError(
        f"module 'purediscover.quantum_scientist' has no attribute {name!r}"
    )
