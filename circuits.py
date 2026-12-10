"""
circuits.py

Step 2 and 3 of the project:
  - build the H2 ansatz circuit (a "trial state" with one adjustable angle)
  - write an optimization pass that removes unnecessary two-qubit gates

Big picture
-----------
The ansatz is exp(theta * T), where T is the "double excitation" operator
that moves both electrons from the occupied orbitals (0, 1) to the empty
orbitals (2, 3). After the Jordan-Wigner mapping, T is a sum of 8 Pauli
strings like X X X Y. Each Pauli string becomes a little block of gates:

    basis change -> CNOT ladder -> Rz -> CNOT ladder (reversed) -> undo basis change

The CNOTs are the noisy, expensive part. When two blocks sit next to each
other, a lot of those CNOTs and basis changes undo each other, so we can
delete them without changing what the circuit does.
"""

import itertools

import numpy as np
import cirq
from openfermion import FermionOperator, hermitian_conjugated, jordan_wigner


# ---------------------------------------------------------------------------
# Building the circuit
# ---------------------------------------------------------------------------

def get_excitation_terms():
    """Pauli strings of the double excitation operator for H2.

    T = a3^ a2^ a1 a0 - (its Hermitian conjugate)

    Returns a list of (pauli_string, a) where pauli_string looks like
    ((0, 'X'), (1, 'X'), (2, 'X'), (3, 'Y')) and the term in T is i * a * P.
    """
    t = FermionOperator("2^ 3^ 1 0")
    t = t - hermitian_conjugated(t)
    t_qubit = jordan_wigner(t)

    terms = []
    for pauli_string, coefficient in t_qubit.terms.items():
        # T is anti-Hermitian, so every coefficient is purely imaginary
        terms.append((pauli_string, coefficient.imag))
    return terms


def cnot_ladder(support, qubits, shape="chain"):
    """CNOTs that collect the parity of the `support` qubits onto the last one.

    shape="chain": 0->1, 1->2, 2->3. Each CNOT has to wait for the one
    before it, so 4 qubits take 3 time steps.

    shape="tree": pair up neighbours first (0->1 and 2->3 at the same
    time), then combine the pairs (1->3). Same number of CNOTs, but only
    2 time steps for 4 qubits. This works because parity (adding bits
    mod 2) does not care about the order or grouping, which is the same
    point the neutral-atom paper makes about arranging CX ladders.
    """
    ladder = []
    current = list(support)
    while len(current) > 1:
        if shape == "chain":
            # one CNOT from the first qubit onto the second, then repeat
            ladder.append(cirq.CNOT(qubits[current[0]], qubits[current[1]]))
            current = current[1:]
        else:
            # one CNOT for every neighbouring pair, all in the same layer
            next_round = []
            for i in range(0, len(current) - 1, 2):
                ladder.append(cirq.CNOT(qubits[current[i]], qubits[current[i + 1]]))
                next_round.append(current[i + 1])
            if len(current) % 2 == 1:
                next_round.append(current[-1])  # odd one out waits a round
            current = next_round
    return ladder


def pauli_rotation(pauli_string, phi, qubits, shape="chain"):
    """Gates that implement exp(-i * phi/2 * P) for one Pauli string P.

    Recipe:
      1. Rotate every X or Y qubit so that it looks like a Z.
         (X uses a Hadamard, Y uses an Rx(pi/2).)
      2. CNOT ladder: collect the parity of all the qubits onto the last one.
      3. Rz(phi) on that last qubit.
      4. Reverse the CNOT ladder.
      5. Undo step 1.
    """
    # which qubits does this string touch
    support = []
    for index, letter in pauli_string:
        support.append(index)
    support.sort()

    gates = []

    # 1. basis change
    for index, letter in pauli_string:
        q = qubits[index]
        if letter == "X":
            gates.append(cirq.H(q))
        elif letter == "Y":
            gates.append(cirq.rx(np.pi / 2)(q))

    # 2. CNOT ladder (both shapes end with the parity on the last qubit)
    ladder = cnot_ladder(support, qubits, shape)
    gates.extend(ladder)

    # 3. the actual rotation
    gates.append(cirq.rz(phi)(qubits[support[-1]]))

    # 4. reversed ladder
    gates.extend(reversed(ladder))

    # 5. undo basis change
    for index, letter in pauli_string:
        q = qubits[index]
        if letter == "X":
            gates.append(cirq.H(q))
        elif letter == "Y":
            gates.append(cirq.rx(-np.pi / 2)(q))

    return gates


def build_circuit(theta, terms, qubits, shape="chain"):
    """The full H2 trial circuit for a given angle theta.

    First we prepare the Hartree-Fock state |1100> (electrons in orbitals
    0 and 1), then apply exp(theta * T) one Pauli term at a time, in the
    order given by `terms`.
    """
    gates = [cirq.X(qubits[0]), cirq.X(qubits[1])]

    for pauli_string, a in terms:
        # term in T is i * a * P, so exp(theta * i * a * P) = exp(-i * phi/2 * P)
        phi = -2.0 * theta * a
        gates.extend(pauli_rotation(pauli_string, phi, qubits, shape))

    return cirq.Circuit(gates)


# ---------------------------------------------------------------------------
# The optimization pass
# ---------------------------------------------------------------------------

def sort_terms(terms):
    """Put the Pauli terms in sorted order.

    The 8 terms of the double excitation all commute with each other, so
    their order does not change the final result. Sorting puts terms that
    look alike next to each other, which gives the cancel pass more to cancel.
    """
    return sorted(terms, key=lambda term: term[0])


def cancel_inverse_gates(circuit):
    """Delete pairs of neighboring gates that undo each other.

    Examples: H then H, CNOT then the same CNOT, Rx(pi/2) then Rx(-pi/2).

    How it works: go through the gates one by one. For each new gate, find
    the most recent gate we kept that touches any of the same qubits. If that
    gate is on exactly the same qubits and is the inverse of the new gate,
    nothing happened in between on those qubits, so both can go.
    Otherwise keep the new gate.
    """
    kept = []

    for op in circuit.all_operations():
        # find the last kept gate that shares a qubit with this one
        last_index = None
        for i in range(len(kept) - 1, -1, -1):
            if set(kept[i].qubits) & set(op.qubits):
                last_index = i
                break

        if last_index is not None:
            previous = kept[last_index]
            same_qubits = previous.qubits == op.qubits
            if same_qubits and cirq.inverse(previous) == op:
                kept.pop(last_index)  # remove the pair
                continue

        kept.append(op)

    return cirq.Circuit(kept)


def optimize(theta, terms, qubits, shape="chain"):
    """Sort the terms, build the circuit, then cancel inverse gates."""
    sorted_terms = sort_terms(terms)
    circuit = build_circuit(theta, sorted_terms, qubits, shape)
    return cancel_inverse_gates(circuit)


def best_order(terms, qubits, shape="chain"):
    """Try every ordering of the terms and keep the one with fewest CNOTs.

    There are 8! = 40,320 orderings, so this takes about half a minute.
    It is a check on how good the simple sort is, not something you would
    do for a big molecule. The angle does not matter for which gates
    cancel, so we build the circuits at a fixed test angle.
    """
    best_terms = list(terms)
    best_count = None
    for ordering in itertools.permutations(terms):
        circuit = cancel_inverse_gates(build_circuit(0.3, list(ordering), qubits, shape))
        count = count_two_qubit_gates(circuit)
        if best_count is None or count < best_count:
            best_count = count
            best_terms = list(ordering)
    return best_terms, best_count


def to_native_cz(circuit):
    """Rewrite the circuit in a CZ + single-qubit gate set.

    Infleqtion's neutral-atom machines use CZ as their two-qubit gate
    (Deep Optimization of Quantum Programs, section II.B). Cirq has a
    built-in optimizer for this gate set: it merges neighbouring gates on
    the same pair of qubits into one 2-qubit unitary and re-synthesizes it
    with at most 3 CZs (the KAK decomposition), then merges single-qubit
    gates. We use it as an off-the-shelf comparison and as a final step
    after our own pass.
    """
    return cirq.optimize_for_target_gateset(circuit, gateset=cirq.CZTargetGateset())


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def count_two_qubit_gates(circuit):
    """How many gates act on two qubits (these are the noisy ones)."""
    count = 0
    for op in circuit.all_operations():
        if len(op.qubits) == 2:
            count += 1
    return count


def count_all_gates(circuit):
    return len(list(circuit.all_operations()))


def two_qubit_depth(circuit):
    """Number of time steps needed for the two-qubit gates alone.

    Gates on different qubits can run at the same time. Fewer steps means
    less time for the qubits to sit around and pick up idle errors.
    """
    two_qubit_ops = []
    for op in circuit.all_operations():
        if len(op.qubits) == 2:
            two_qubit_ops.append(op)
    return len(cirq.Circuit(two_qubit_ops))
