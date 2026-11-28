"""Quantum-domain law corpus for the autonomous discovery engine.

Every expression is a pure product of free symbols with integer powers,
so it lives inside the compose grammar of purediscover.
Constants are normalized to order 1 (hbar = 1, c = 1, kB = 1) so
numerical fits don't collapse to float noise.
"""

import sympy as sp

QUANTUM_LAWS = [
    # kinetic + relativistic
    {"name": "kinetic_energy",        "expr": sp.sympify("p**2 / (2*m)")},
    {"name": "relativistic_energy",   "expr": sp.sympify("p * c")},
    {"name": "einstein_mass_energy",  "expr": sp.sympify("m * c**2")},

    # de Broglie / Compton
    {"name": "de_broglie_wavelength", "expr": sp.sympify("1 / p")},
    {"name": "compton_wavelength",    "expr": sp.sympify("1 / m")},

    # hydrogen atom in atomic units
    {"name": "bohr_radius",           "expr": sp.sympify("n**2")},
    {"name": "hydrogen_level_abs",    "expr": sp.sympify("1 / n**2")},
    {"name": "angular_momentum",      "expr": sp.sympify("n")},

    # oscillator (natural units)
    {"name": "oscillator_freq_sq",    "expr": sp.sympify("k / m")},
    {"name": "oscillator_energy_quanta", "expr": sp.sympify("omega")},

    # photon
    {"name": "photon_energy_wavelength", "expr": sp.sympify("1 / lam")},
    {"name": "photon_momentum_wavelength", "expr": sp.sympify("1 / lam")},

    # black hole thermodynamics
    {"name": "hawking_temperature",   "expr": sp.sympify("1 / M")},
    {"name": "hawking_entropy",       "expr": sp.sympify("M**2")},

    # radiation
    {"name": "stefan_boltzmann",      "expr": sp.sympify("T**4")},
    {"name": "wien_peak",             "expr": sp.sympify("1 / T")},

    # uncertainty in one dimension
    {"name": "uncertainty_energy_time", "expr": sp.sympify("1 / dt")},
]
