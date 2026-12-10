"""
qm_foundations.py

The quantum mechanics this project rests on, written in the same plain NumPy
style as the CHEM 550 problem sets (operators as matrices, commutators,
np.linalg.eigh, variational convergence with basis size).

Nothing here is new physics. It is here so each idea the circuit code relies on
can be checked on its own, in the way the problem sets check them.

  1. Spin-1/2 operators built from the alpha and beta vectors (PS2 style).
     These are the single-qubit Pauli matrices used in the H2 Hamiltonian.
  2. Commutators (PS3 style). The 8 Pauli strings in the H2 ansatz commute,
     which is why the optimization pass can reorder them.
  3. A Hamiltonian matrix in a particle-in-a-box basis, diagonalized with eigh
     (PS4 style). The ground state energy converges from above as the basis
     grows, which is the same variational principle VQE uses.

Run it with:   python qm_foundations.py
"""

import numpy as np

# ---------------------------------------------------------------- 1. spin-1/2

alpha = np.array([1.0, 0.0], dtype=complex)
beta = np.array([0.0, 1.0], dtype=complex)


def outer(a, b):
    """|a><b| as a matrix."""
    return np.outer(a, np.conj(b))


# Built from alpha and beta, the way you would write them from the definitions.
I2 = outer(alpha, alpha) + outer(beta, beta)
SX = outer(alpha, beta) + outer(beta, alpha)
SY = -1j * outer(alpha, beta) + 1j * outer(beta, alpha)
SZ = outer(alpha, alpha) - outer(beta, beta)

PAULI = {"I": I2, "X": SX, "Y": SY, "Z": SZ}


def pauli_string_matrix(pauli_string, n_qubits=4):
    """Matrix of a Pauli string such as ((0, 'X'), (1, 'Y'), (3, 'Z')).

    Qubit 0 is the leftmost factor, matching Cirq's LineQubit order.
    """
    ops = {q: p for q, p in pauli_string}
    matrix = np.array([[1.0 + 0j]])
    for q in range(n_qubits):
        matrix = np.kron(matrix, PAULI[ops.get(q, "I")])
    return matrix


# --------------------------------------------------------------- 2. commutators

def commutator(a, b):
    """[A, B] = AB - BA."""
    return a @ b - b @ a


def all_commute(matrices, tol=1e-10):
    """True if every pair of matrices has a zero commutator."""
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            if not np.allclose(commutator(matrices[i], matrices[j]), 0, atol=tol):
                return False
    return True


# ------------------------------------------- 3. particle in a box, variational

def box_ground_energy(n_basis, length=1.0, barrier=50.0, barrier_width=0.2):
    """Ground state energy of a particle in a box with a barrier in the middle.

    Units: hbar = m = 1. The basis is the first n_basis particle-in-a-box
    states, psi_n(x) = sqrt(2/L) sin(n pi x / L). The Hamiltonian matrix is
        H_ij = E_i delta_ij + <i|V|j>
    with V = barrier in a strip of width barrier_width at the center.
    Diagonalize with np.linalg.eigh and return the lowest eigenvalue.
    """
    x = np.linspace(0, length, 4001)
    dx = x[1] - x[0]
    n = np.arange(1, n_basis + 1)
    psi = np.sqrt(2 / length) * np.sin(np.outer(n, x) * np.pi / length)

    v = np.where(np.abs(x - length / 2) < barrier_width / 2, barrier, 0.0)

    h = (psi * v) @ psi.T * dx                    # <i|V|j>
    h += np.diag((n * np.pi / length) ** 2 / 2)   # E_n = (n pi / L)^2 / 2
    return np.linalg.eigh(h)[0][0]


def convergence_table(sizes=(1, 2, 3, 5, 8, 12, 20, 30)):
    """Ground state energy versus basis size. It should only go down."""
    return [(k, box_ground_energy(k)) for k in sizes]


def main():
    print("Spin matrices from alpha and beta")
    print("  XY - YX = 2i Z ?", np.allclose(commutator(SX, SY), 2j * SZ))

    print("\nGround state energy of a particle in a box with a barrier")
    print(f"{'basis size':>11}{'E1 (hartree)':>16}")
    previous = None
    for k, e in convergence_table():
        print(f"{k:>11}{e:>16.6f}")
        assert previous is None or e <= previous + 1e-12
        previous = e
    print("Energy only goes down as the basis grows (variational principle).")


if __name__ == "__main__":
    main()
