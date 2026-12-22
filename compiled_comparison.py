"""
compiled_comparison.py

Which version of the circuit is best once waiting costs something? A fair
answer needs every version compiled the same way. run_experiment.py and
idle_sensitivity.py compare CNOT circuits with one CZ circuit, and leave out
the tree ladder compiled to CZ.

Here all four versions go through Cirq's CZ optimizer and are then repacked
so that nothing waits when it does not have to. Every qubit is charged for
all the time it spends idle, including the rest of a long moment after a
short gate. Three values I picked are varied: the idle cost, the length of a
single-qubit gate, and how noisy single-qubit gates are next to two-qubit ones.
A second, smaller sweep varies T2 against T1. "Best" means best of these four:
other term orders can beat them.

Run it with:   python compiled_comparison.py     (about a minute and a half)
"""
from collections import Counter

import cirq

from h2_setup import get_h2, hamiltonian_matrix
from circuits import (get_excitation_terms, build_circuit, optimize, best_order,
                      cancel_inverse_gates, to_native_cz, count_two_qubit_gates, two_qubit_depth)
from run_experiment import find_best_theta, noisy_energy

READOUT_ERROR = 0.01
ERROR_RATIO = [0.1, 0.2, 0.3, 1.0]            # single-qubit gate error / two-qubit gate error
ONE_QUBIT_TIME = [0.1, 0.2]                   # single-qubit gate time / two-qubit gate time
IDLE = [0.0005, 0.001, 0.002, 0.004]          # t/T1 = t/T2 for a two-qubit moment
GATE_ERROR = [0.0005, 0.002, 0.004]
T2_OVER_T1 = [0.5, 1.5, 2.0]


def compiled(circuit):
    """CZ gates, with every gate moved as early as it can go."""
    return cirq.Circuit(to_native_cz(circuit).all_operations())


def waiting_time(circuit, one_qubit_time):
    """Total time qubits spend waiting, in units of one two-qubit gate."""
    total = 0.0
    for m in circuit:
        slow = any(len(op.qubits) == 2 for op in m)
        total += (4 - len(m.qubits)) * (1.0 if slow else one_qubit_time)
        if slow:
            total += sum(1.0 - one_qubit_time for op in m if len(op.qubits) == 1)
    return total


def versions(theta, terms, qubits):
    tree_terms, _ = best_order(terms, qubits, shape="tree")
    return {"original": compiled(build_circuit(theta, terms, qubits)),
            "sort + cancel": compiled(optimize(theta, terms, qubits)),
            "tree sort + cancel": compiled(optimize(theta, terms, qubits, shape="tree")),
            "tree best order": compiled(cancel_inverse_gates(build_circuit(theta, tree_terms, qubits, shape="tree")))}


def main():
    qubits = cirq.LineQubit.range(4)
    h_qubit, exact = get_h2(0.74)
    h_matrix = hamiltonian_matrix(h_qubit)
    terms = get_excitation_terms()
    theta, _ = find_best_theta(terms, qubits, h_matrix)
    circuits = versions(theta, terms, qubits)
    same = circuits["original"].unitary(qubit_order=qubits)
    print(f"{'all compiled to CZ':<20}{'CZ':>5}{'depth':>7}{'waits during two-qubit moments':>32}"
          + "".join(f"{f'waiting time at {s}':>22}" for s in ONE_QUBIT_TIME))
    for name, c in circuits.items():
        assert cirq.allclose_up_to_global_phase(same, c.unitary(qubit_order=qubits), atol=1e-6), name
        waits = sum(4 - len(m.qubits) for m in c if any(len(op.qubits) == 2 for op in m))
        print(f"{name:<20}{count_two_qubit_gates(c):>5}{two_qubit_depth(c):>7}{waits:>32}"
              + "".join(f"{waiting_time(c, s):>22.1f}" for s in ONE_QUBIT_TIME))

    rows = []
    for ratio in ERROR_RATIO:
        for p in GATE_ERROR:                  # nothing but gate errors, for comparison
            rows.append((ratio, 0, 0, p, {n: noisy_energy(c, p, qubits, h_matrix, one_qubit_error_ratio=ratio) - exact
                                          for n, c in circuits.items()}))
        for short in ONE_QUBIT_TIME:
            for idle in IDLE:
                for p in GATE_ERROR:
                    rows.append((ratio, short, idle, p, {
                        n: noisy_energy(c, p, qubits, h_matrix, idle, idle, READOUT_ERROR, short, ratio, True) - exact
                        for n, c in circuits.items()}))
    with open("results_compiled.csv", "w") as f:
        f.write("one_qubit_error_ratio,one_qubit_time,t_over_T,p_two_qubit," + ",".join(circuits) + "\n")
        for *key, e in rows:
            f.write(",".join(map(str, key)) + "," + ",".join(f"{e[n]:.6f}" for n in circuits) + "\n")

    print("\nhow often each version has the smallest energy error")
    for ratio in ERROR_RATIO:
        for short in [0] + ONE_QUBIT_TIME:
            part = [min(e, key=e.get) for r, s, _, _, e in rows if (r, s) == (ratio, short)]
            label = "gate errors only" if short == 0 else f"one-qubit time {short}"
            print(f"  one-qubit error {ratio} of two-qubit, {label:<18} {dict(Counter(part))}")
    waiting = [(r, s, i, p, e) for r, s, i, p, e in rows if s]
    for name in ("sort + cancel", "tree sort + cancel"):
        wins = [i / p for r, s, i, p, e in waiting if min(e, key=e.get) == name]
        print(f"{name}: best in {len(wins)} of {len(waiting)}; idle cost / gate error from {min(wins):.3f} to {max(wins):.2f}")


    # T2 as a lab would measure it, from half of T1 up to its limit of 2 T1
    print("\nT2 against T1, one-qubit time and error both 0.1")
    with open("results_compiled_t2.csv", "w") as f:
        f.write("T2_over_T1,t_over_T1,p_two_qubit," + ",".join(circuits) + "\n")
        for k in T2_OVER_T1:
            best = []
            for idle in IDLE:
                for p in GATE_ERROR:
                    e = {n: noisy_energy(c, p, qubits, h_matrix, idle, idle * (2.0 / k - 1.0), READOUT_ERROR, 0.1, 0.1, True) - exact
                         for n, c in circuits.items()}
                    best.append(min(e, key=e.get))
                    f.write(f"{k},{idle},{p}," + ",".join(f"{e[n]:.6f}" for n in circuits) + "\n")
            print(f"  T2 = {k} T1: {dict(Counter(best))}")


if __name__ == "__main__":
    main()
