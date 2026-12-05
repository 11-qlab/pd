"""Can any member of a parameterized operator family have eigenvalues
matching the imaginary parts of zeta zeros?

This is the only experiment where discovery frameworks have a real edge.
But the space is enormous and no prior exists on which operators to try.
The Berry-Keating H = x*p is a known candidate; test it as a control."""
import numpy as np
from scipy.linalg import eigvalsh
import mpmath as mp

mp.mp.dps = 20

# Known zeta zero imaginary parts (first 20)
target = np.array([float(mp.zetazero(k).imag) for k in range(1, 21)])
print(f"Target spectrum (first 5): {target[:5]}")
print()

# Control: does the Berry-Keating operator have the right spectrum?
# Discretized x*p on [0, L] with anti-periodic BCs
def berry_keating(N, L=10.0):
    """H = x*p = -i x d/dx, discretized."""
    h = L / N
    x = np.array([(i + 0.5) * h for i in range(N)])
    # -i x d/dx -> -i x_i * (f_{i+1} - f_{i-1}) / (2h)
    # Anti-periodic: f_{N} = -f_0
    H = np.zeros((N, N), dtype=complex)
    for i in range(N):
        if i+1 < N:
            H[i, i+1] = -1j * x[i] / (2*h)
        else:
            H[i, 0] = -1j * x[i] / (2*h) * (-1)  # anti-periodic
        if i-1 >= 0:
            H[i, i-1] =  1j * x[i] / (2*h)
        else:
            H[i, N-1] = 1j * x[i] / (2*h) * (-1)
    evals = np.linalg.eigvals(H)
    # H is not Hermitian; eigenvalues are not real in general
    # For Berry-Keating to work, we need real spectrum
    return np.sort_complex(evals)

print("=== Berry-Keating control ===")
for N in [20, 50, 100, 200]:
    evals = berry_keating(N, L=10)
    # Take positive imaginary parts of eigenvalues (sorted by abs)
    mags = np.sort(np.abs(evals.real))
    # Compare first few to target
    n_cmp = min(5, len(mags))
    print(f"  N={N:>3d}: |Re(evals)|[:5] = {mags[:n_cmp]}")
    print(f"           target[:5]      = {target[:n_cmp]}")
    if n_cmp >= 3:
        ratio = mags[:n_cmp] / target[:n_cmp]
        print(f"           ratio           = {ratio}")
print()
print("Berry-Keating on a naive grid does NOT give the zeros. This is expected;")
print("the operator needs the correct BC and the right finite-dimensional truncation.")
print()
print("=== What the framework COULD do (but doesn't currently) ===")
print("If the framework could parameterize operator families like:")
print("  H(theta) = H_0 + theta_1 * H_1 + theta_2 * H_2 + ...")
print("and search over theta for spectrum matching zeros,")
print("that would be a genuine experiment. It's not in the current repo.")
print()
print("=== Honest assessment ===")
print("No known operator reproduces the zeros exactly. Berry-Keating is")
print("a suggestive limit, not a definition. Searching for one is a research")
print("project, not a script. A discovery framework would help enumerate")
print("candidate operators, but each candidate needs human judgment on")
print("whether it's Hermitian, has the right symmetry, etc.")
