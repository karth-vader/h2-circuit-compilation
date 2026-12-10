"""
Tests for the H2 compilation project.

Run them with:   pytest

The most important test is the equivalence test: the optimized circuit has
to do exactly the same thing as the original, otherwise "fewer gates"
means nothing.
"""

import os
import sys

import numpy as np
import cirq
import pytest

# let the tests import the files in the project folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from h2_setup import get_h2, hamiltonian_matrix, exact_ground_energy_two_electrons
from circuits import (get_excitation_terms, pauli_rotation, build_circuit,
                      optimize, cancel_inverse_gates, count_two_qubit_gates)

QUBITS = cirq.LineQubit.range(4)

# the three single-qubit Pauli matrices, used to build exact answers
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])
PAULI_MATRIX = {"I": I, "X": X, "Y": Y, "Z": Z}


def pauli_string_matrix(pauli_string, n_qubits=4):
    """The 16 x 16 matrix for a Pauli string like ((0,'X'), (3,'Y'))."""
    letters = ["I"] * n_qubits
    for index, letter in pauli_string:
        letters[index] = letter
    matrix = np.array([[1.0]])
    for letter in letters:
        matrix = np.kron(matrix, PAULI_MATRIX[letter])
    return matrix


def exact_rotation(pauli_string, phi):
    """exp(-i * phi/2 * P) computed with plain linear algebra."""
    p = pauli_string_matrix(pauli_string)
    return np.cos(phi / 2) * np.eye(16) - 1j * np.sin(phi / 2) * p


# ---------------------------------------------------------------------------
# 1. The chemistry setup
# ---------------------------------------------------------------------------

def test_matrix_energy_matches_pyscf():
    """Our 2-electron ground energy should match PySCF's FCI energy."""
    h_qubit, fci_energy = get_h2(0.74)
    h_matrix = hamiltonian_matrix(h_qubit)
    assert exact_ground_energy_two_electrons(h_matrix) == pytest.approx(fci_energy, abs=1e-8)


# ---------------------------------------------------------------------------
# 2. One Pauli rotation block
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pauli_string", [
    ((0, "Z"), (1, "Z")),
    ((0, "X"), (2, "X")),
    ((1, "Y"), (3, "Y")),
    ((0, "X"), (1, "Y"), (2, "X"), (3, "Y")),
])
def test_pauli_rotation_is_correct(pauli_string):
    """The gates for one Pauli term should equal exp(-i phi/2 P)."""
    phi = 0.7
    circuit = cirq.Circuit(pauli_rotation(pauli_string, phi, QUBITS))
    # add identity gates so the circuit covers all 4 qubits, even if the string does not
    got = cirq.Circuit(cirq.I.on_each(*QUBITS), circuit).unitary(qubit_order=QUBITS)
    want = exact_rotation(pauli_string, phi)
    assert cirq.allclose_up_to_global_phase(got, want, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. The optimization pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("theta", [0.0, 0.1, -0.113, 0.9, 2.5])
def test_optimized_circuit_is_equivalent(theta):
    """Optimized circuit must have the same unitary as the original."""
    terms = get_excitation_terms()
    original = build_circuit(theta, terms, QUBITS)
    optimized = optimize(theta, terms, QUBITS)

    u_original = original.unitary(qubit_order=QUBITS)
    u_optimized = optimized.unitary(qubit_order=QUBITS)
    assert cirq.allclose_up_to_global_phase(u_original, u_optimized, atol=1e-8)


def test_cancel_only_is_equivalent():
    terms = get_excitation_terms()
    original = build_circuit(0.4, terms, QUBITS)
    cancelled = cancel_inverse_gates(original)

    u_original = original.unitary(qubit_order=QUBITS)
    u_cancelled = cancelled.unitary(qubit_order=QUBITS)
    assert cirq.allclose_up_to_global_phase(u_original, u_cancelled, atol=1e-8)


def test_optimization_reduces_two_qubit_gates():
    terms = get_excitation_terms()
    original = build_circuit(0.3, terms, QUBITS)
    optimized = optimize(0.3, terms, QUBITS)
    assert count_two_qubit_gates(optimized) < count_two_qubit_gates(original)


def test_cancel_removes_obvious_pairs():
    """A tiny hand-made case: two identical CNOTs in a row cancel."""
    a, b = QUBITS[0], QUBITS[1]
    circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.CNOT(a, b), cirq.H(a))
    result = cancel_inverse_gates(circuit)
    assert count_two_qubit_gates(result) == 0


def test_cancel_does_not_remove_blocked_pairs():
    """If a gate sits between two CNOTs on the same qubit, they must stay."""
    a, b = QUBITS[0], QUBITS[1]
    circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.H(b), cirq.CNOT(a, b))
    result = cancel_inverse_gates(circuit)
    assert count_two_qubit_gates(result) == 2


# ---------------------------------------------------------------------------
# 4. The variational result
# ---------------------------------------------------------------------------

def test_ansatz_can_reach_ground_state():
    """With the best angle, the circuit energy should equal the exact energy."""
    h_qubit, fci_energy = get_h2(0.74)
    h_matrix = hamiltonian_matrix(h_qubit)
    terms = get_excitation_terms()

    best_energy = 1e9
    for theta in np.linspace(-0.3, 0.1, 401):
        circuit = build_circuit(theta, terms, QUBITS)
        state = circuit.final_state_vector(qubit_order=QUBITS)
        energy = np.real(np.vdot(state, h_matrix @ state))
        best_energy = min(best_energy, energy)

    assert best_energy == pytest.approx(fci_energy, abs=1e-5)
    # variational principle: we should never go below the exact answer
    assert best_energy >= fci_energy - 1e-9
