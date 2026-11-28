"""Route Pauli-string Hamiltonians through matrix representation so SR
can work with them.  Addresses the 'cannot handle non-commutative algebra'
boundary directly: we convert the algebra to numbers before SR sees it.
"""
import numpy as np

_I = np.array([[1, 0], [0, 1]], dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULI = {"I": _I, "X": _X, "Y": _Y, "Z": _Z}


def pauli_string_to_matrix(pauli_string):
    """'XIZ' -> X ⊗ I ⊗ Z (2^3 x 2^3)."""
    mat = np.array([[1.0 + 0j]])
    for ch in pauli_string:
        if ch not in _PAULI:
            raise ValueError(f"unknown Pauli char {ch}")
        mat = np.kron(mat, _PAULI[ch])
    return mat


def hamiltonian_to_expectations(pauli_terms, states):
    """pauli_terms: [("XIZ", 0.5), ("ZII", -1.0), ...]
       states: list of statevectors |psi>
       returns: [<psi|H|psi> for each psi]
    """
    H = np.zeros((2 ** len(pauli_terms[0][0]),) * 2, dtype=complex)
    for ps, coeff in pauli_terms:
        H += coeff * pauli_string_to_matrix(ps)
    out = []
    for psi in states:
        psi = np.asarray(psi, dtype=complex)
        out.append(float(np.real(np.conj(psi) @ H @ psi)))
    return np.asarray(out)


def _param_state(theta, n_qubits, ansatz="ry"):
    """Build |psi(theta)> on n_qubits. Only RY product ansatz for now."""
    state = np.array([1.0 + 0j])
    for q in range(n_qubits):
        a = theta[q] if q < len(theta) else 0.0
        ry = np.array([[np.cos(a / 2), -np.sin(a / 2)],
                       [np.sin(a / 2),  np.cos(a / 2)]], dtype=complex)
        state = np.kron(state, ry @ np.array([1.0, 0.0], dtype=complex))
    return state


def sample_from_pauli_hamiltonian(pauli_terms, n_samples=200, seed=0):
    """Return X=angles, y=expectations for SR consumption.

    Each row: X[i] = (theta_0,...,theta_{n-1}), y[i] = <H>(theta).
    This produces numbers that SR (or PySR) can fit — the algebra is
    already evaluated.
    """
    if not pauli_terms:
        raise ValueError("no pauli terms")
    n_qubits = len(pauli_terms[0][0])
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(0, 2 * np.pi, size=(n_samples, n_qubits))
    states = [_param_state(t, n_qubits) for t in thetas]
    ys = hamiltonian_to_expectations(pauli_terms, states)
    return {
        "X": thetas,
        "y": ys,
        "columns": [f"theta_{i}" for i in range(n_qubits)],
        "target": "expectation",
        "n_qubits": n_qubits,
        "pauli_terms": pauli_terms,
        "provenance": {"dataset": "pauli_hamiltonian", "n_qubits": n_qubits},
    }
