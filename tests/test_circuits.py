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
                      optimize, cancel_inverse_gates, count_two_qubit_gates,
                      two_qubit_depth, to_native_cz)
from run_experiment import find_best_theta, add_noise, noisy_energy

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

@pytest.mark.parametrize("shape", ["chain", "tree"])
@pytest.mark.parametrize("pauli_string", [
    ((0, "Z"), (1, "Z")),
    ((0, "X"), (2, "X")),
    ((1, "Y"), (3, "Y")),
    ((0, "X"), (1, "Z"), (3, "Y")),
    ((0, "X"), (1, "Y"), (2, "X"), (3, "Y")),
])
def test_pauli_rotation_is_correct(pauli_string, shape):
    """The gates for one Pauli term should equal exp(-i phi/2 P), for both ladder shapes."""
    phi = 0.7
    circuit = cirq.Circuit(pauli_rotation(pauli_string, phi, QUBITS, shape))
    # add identity gates so the circuit covers all 4 qubits, even if the string does not
    got = cirq.Circuit(cirq.I.on_each(*QUBITS), circuit).unitary(qubit_order=QUBITS)
    want = exact_rotation(pauli_string, phi)
    assert cirq.allclose_up_to_global_phase(got, want, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. The optimization pass
# ---------------------------------------------------------------------------

RANDOM_THETAS = list(np.random.default_rng(0).uniform(-np.pi, np.pi, 10))


@pytest.mark.parametrize("shape", ["chain", "tree"])
@pytest.mark.parametrize("theta", [0.0, 0.1, -0.113, 0.9, 2.5] + RANDOM_THETAS)
def test_optimized_circuit_is_equivalent(theta, shape):
    """Optimized circuit must have the same unitary as the original."""
    terms = get_excitation_terms()
    original = build_circuit(theta, terms, QUBITS)
    optimized = optimize(theta, terms, QUBITS, shape)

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


def test_gate_counts_match_readme():
    """The numbers quoted in the README: 48 -> 40 CNOTs, and 34 CZs after Cirq."""
    terms = get_excitation_terms()
    assert count_two_qubit_gates(build_circuit(0.3, terms, QUBITS)) == 48
    assert count_two_qubit_gates(optimize(0.3, terms, QUBITS)) == 40
    assert count_two_qubit_gates(to_native_cz(optimize(0.3, terms, QUBITS))) == 34


def test_tree_ladder_is_shallower():
    """Same number of CNOTs, fewer time steps."""
    terms = get_excitation_terms()
    chain = build_circuit(0.3, terms, QUBITS, shape="chain")
    tree = build_circuit(0.3, terms, QUBITS, shape="tree")
    assert count_two_qubit_gates(tree) == count_two_qubit_gates(chain)
    assert two_qubit_depth(tree) < two_qubit_depth(chain)


def test_native_cz_circuit_is_equivalent():
    """After Cirq's CZ optimizer the circuit is unchanged, and the only 2-qubit gate is CZ."""
    terms = get_excitation_terms()
    optimized = optimize(-0.113, terms, QUBITS)
    native = to_native_cz(optimized)
    for op in native.all_operations():
        if len(op.qubits) == 2:
            assert op.gate == cirq.CZ
    assert cirq.allclose_up_to_global_phase(optimized.unitary(qubit_order=QUBITS),
                                            native.unitary(qubit_order=QUBITS), atol=1e-6)


@pytest.mark.parametrize("seed", range(30))
def test_cancel_on_random_circuits(seed):
    """Stress test: random circuits made of the gates our ansatz uses.

    Whatever the pass deletes, the unitary has to stay the same. Random
    circuits contain lots of near-misses (pairs that are almost cancellable
    but blocked by one gate), which is where a bug would show up.
    """
    rng = np.random.default_rng(seed)
    gates = []
    for _ in range(40):
        kind = rng.integers(4)
        if kind == 0:
            a, b = rng.choice(4, size=2, replace=False)
            gates.append(cirq.CNOT(QUBITS[a], QUBITS[b]))
        elif kind == 1:
            gates.append(cirq.H(QUBITS[rng.integers(4)]))
        elif kind == 2:
            sign = rng.choice([1, -1])
            gates.append(cirq.rx(sign * np.pi / 2)(QUBITS[rng.integers(4)]))
        else:
            gates.append(cirq.rz(rng.uniform(-1, 1))(QUBITS[rng.integers(4)]))
    original = cirq.Circuit(cirq.I.on_each(*QUBITS), gates)
    cancelled = cirq.Circuit(cirq.I.on_each(*QUBITS), cancel_inverse_gates(cirq.Circuit(gates)))
    assert cirq.allclose_up_to_global_phase(original.unitary(qubit_order=QUBITS),
                                            cancelled.unitary(qubit_order=QUBITS), atol=1e-8)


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


def test_best_theta_is_the_small_angle():
    """theta and theta + pi give the same energy. The scan has to pick the
    small one every time, or the noisy results change from run to run."""
    h_qubit, fci_energy = get_h2(0.74)
    h_matrix = hamiltonian_matrix(h_qubit)
    theta, energy = find_best_theta(get_excitation_terms(), QUBITS, h_matrix)
    assert abs(theta) <= np.pi / 2
    assert theta == pytest.approx(-0.1128, abs=1e-3)
    assert energy == pytest.approx(fci_energy, abs=1e-8)


# --- the noise model ---------------------------------------------------
#
# These check the part of the project that decides what a circuit costs.
# The important one is the first: with idle and readout error switched off,
# the new moment-by-moment model has to give back exactly the gate-only
# numbers the project started with, or every result in the README changes
# meaning.

def test_noise_model_reduces_to_gate_only_model():
    """With no idle and no readout error, charge only for gates."""
    theta, _ = 0.3, None
    terms = get_excitation_terms()
    circuit = build_circuit(theta, terms, QUBITS)

    # the gate-only model this project started with, written out by hand
    p = 0.002
    old_ops = []
    for op in circuit.all_operations():
        old_ops.append(op)
        if len(op.qubits) == 2:
            old_ops.append(cirq.depolarize(p, n_qubits=2).on(*op.qubits))
        else:
            old_ops.append(cirq.depolarize(p / 10.0).on(*op.qubits))
    old = cirq.Circuit(old_ops)

    new = add_noise(circuit, p, qubits=QUBITS)

    sim = cirq.DensityMatrixSimulator()
    rho_old = sim.simulate(old, qubit_order=QUBITS).final_density_matrix
    rho_new = sim.simulate(new, qubit_order=QUBITS).final_density_matrix
    assert np.allclose(rho_old, rho_new, atol=1e-6)


def test_idle_noise_costs_something():
    """An idling qubit is not free once T1 and T2 are finite.

    b is put in a superposition and then left alone while a keeps working.
    It has to be a superposition: |0> is the state amplitude damping decays
    towards and it has no phase to lose, so an idle qubit sitting in |0>
    really does cost nothing and would make this test pass for the wrong
    reason.
    """
    a, b = QUBITS[0], QUBITS[1]
    circuit = cirq.Circuit([cirq.Moment([cirq.X(a), cirq.H(b)]),
                            cirq.Moment([cirq.X(a)]),
                            cirq.Moment([cirq.X(a)])])

    sim = cirq.DensityMatrixSimulator()
    free = add_noise(circuit, 0.0, qubits=[a, b])
    charged = add_noise(circuit, 0.0, qubits=[a, b], t_over_t1=0.1, t_over_t2=0.1)

    rho_free = sim.simulate(free, qubit_order=[a, b]).final_density_matrix
    rho_charged = sim.simulate(charged, qubit_order=[a, b]).final_density_matrix
    assert not np.allclose(rho_free, rho_charged, atol=1e-6)


def test_depth_changes_the_energy_only_when_idling_costs():
    """Two circuits, same gates, different depth.

    This is the whole point of the change. Under a gate-only model the two
    score the same; once idling costs something they do not.
    """
    a, b = QUBITS[0], QUBITS[1]
    # one X on a and one on b, together or one after the other
    shallow = cirq.Circuit([cirq.Moment([cirq.X(a), cirq.X(b)])])
    deep = cirq.Circuit([cirq.Moment([cirq.X(a)]), cirq.Moment([cirq.X(b)])])

    sim = cirq.DensityMatrixSimulator()

    def rho(circuit, **kw):
        noisy = add_noise(circuit, 0.001, qubits=[a, b], **kw)
        return sim.simulate(noisy, qubit_order=[a, b]).final_density_matrix

    assert np.allclose(rho(shallow), rho(deep), atol=1e-6)
    assert not np.allclose(rho(shallow, t_over_t1=0.05),
                           rho(deep, t_over_t1=0.05), atol=1e-6)


def test_readout_error_is_applied_at_the_end():
    """A bit flip before the energy is taken moves a Z expectation value."""
    q = QUBITS[0]
    circuit = cirq.Circuit([cirq.I(q)])
    z = np.array([[1.0, 0.0], [0.0, -1.0]])

    sim = cirq.DensityMatrixSimulator()
    clean = sim.simulate(add_noise(circuit, 0.0, qubits=[q]),
                         qubit_order=[q]).final_density_matrix
    flipped = sim.simulate(add_noise(circuit, 0.0, qubits=[q], readout_error=0.1),
                           qubit_order=[q]).final_density_matrix

    # |0> has <Z> = 1; a 10% bit flip should pull it to 1 - 2*0.1 = 0.8
    assert np.isclose(np.real(np.trace(clean @ z)), 1.0, atol=1e-6)
    assert np.isclose(np.real(np.trace(flipped @ z)), 0.8, atol=1e-6)


def test_short_moments_cost_less_idle_time():
    """A waiting qubit pays for the length of the moment it waits through."""
    a, b, c = cirq.LineQubit.range(3)
    start = cirq.Circuit(cirq.H(c))
    fast = start + cirq.Circuit(cirq.Moment(cirq.X(a)))
    slow = start + cirq.Circuit(cirq.Moment(cirq.CNOT(a, b)))
    sim = cirq.DensityMatrixSimulator(dtype=np.complex128)

    def coherence(circuit, one_qubit_time):
        noisy = add_noise(circuit, 0.0, qubits=[a, b, c], t_over_t1=0.1, t_over_t2=0.1,
                          one_qubit_time=one_qubit_time)
        rho = sim.simulate(noisy, qubit_order=[a, b, c]).final_density_matrix
        reduced = cirq.partial_trace(rho.reshape([2] * 6), [2])
        return abs(reduced[0, 1])

    # exp(-t/T1)^(1/2) * exp(-t/T2)^(1/2) on the off-diagonal term, so exp(-0.1 * time) here
    assert np.isclose(coherence(fast, 1.0), 0.5 * np.exp(-0.1))
    assert np.isclose(coherence(fast, 0.2), 0.5 * np.exp(-0.02))
    assert np.isclose(coherence(slow, 0.2), 0.5 * np.exp(-0.1))


def test_equal_gate_counts_do_not_mean_equal_energy():
    """sort + cancel and its tree version both have 40 two-qubit gates, but
    errors spread through them differently, so they do not score the same
    even when only gates are charged. The README once said they did."""
    h_qubit, _ = get_h2(0.74)
    h_matrix = hamiltonian_matrix(h_qubit)
    terms = get_excitation_terms()
    theta, _ = find_best_theta(terms, QUBITS, h_matrix)
    chain, tree = optimize(theta, terms, QUBITS), optimize(theta, terms, QUBITS, shape="tree")
    assert count_two_qubit_gates(chain) == count_two_qubit_gates(tree) == 40
    gap = noisy_energy(tree, 0.002, QUBITS, h_matrix) - noisy_energy(chain, 0.002, QUBITS, h_matrix)
    assert np.isclose(gap, 0.0036, atol=2e-4)
