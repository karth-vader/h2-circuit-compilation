"""
idle_sensitivity.py

run_experiment.py charges for idle time with values I picked, and counts
every moment as equally long. Does the ranking of the circuits survive other
choices? This repeats it over a grid of idle cost, gate error and the length
of a single-qubit moment, and saves every number.

Run it with:   python idle_sensitivity.py     (about 15 seconds)
"""
import cirq

from h2_setup import get_h2, hamiltonian_matrix
from circuits import get_excitation_terms, build_circuit, optimize, to_native_cz
from run_experiment import find_best_theta, noisy_energy

READOUT_ERROR = 0.01
ONE_QUBIT_TIME = [1.0, 0.2, 0.1]
IDLE = [0.0005, 0.001, 0.002, 0.004]          # t/T1 = t/T2 for a two-qubit moment
GATE_ERROR = [0.0005, 0.002, 0.004]


def main():
    qubits = cirq.LineQubit.range(4)
    h_qubit, exact = get_h2(0.74)
    h_matrix = hamiltonian_matrix(h_qubit)
    terms = get_excitation_terms()
    theta, _ = find_best_theta(terms, qubits, h_matrix)
    ours = optimize(theta, terms, qubits)
    circuits = {"baseline": build_circuit(theta, terms, qubits), "sort + cancel": ours,
                "tree sort + cancel": optimize(theta, terms, qubits, shape="tree"),
                "ours + Cirq CZ": to_native_cz(ours)}
    for name, circuit in circuits.items():
        waits = [(4 - len(m.qubits), any(len(op.qubits) == 2 for op in m)) for m in circuit]
        print(f"{name:<20} idle slots {sum(w for w, _ in waits):>4}, in two-qubit moments {sum(w for w, slow in waits if slow):>4}")
    rows = []
    for short in ONE_QUBIT_TIME:
        for idle in IDLE:
            for p in GATE_ERROR:
                rows.append((short, idle, p, {n: noisy_energy(c, p, qubits, h_matrix, idle, idle, READOUT_ERROR, short) - exact
                                              for n, c in circuits.items()}))
    with open("results_idle_sensitivity.csv", "w") as f:
        f.write("one_qubit_time,t_over_T,p_two_qubit," + ",".join(circuits) + "\n")
        for short, idle, p, e in rows:
            f.write(f"{short},{idle},{p}," + ",".join(f"{e[n]:.6f}" for n in circuits) + "\n")
    for short in ONE_QUBIT_TIME:
        part = [e for s, _, _, e in rows if s == short]
        best = [min(e, key=e.get) for e in part]
        print(f"single-qubit moment = {short} of a two-qubit one, {len(part)} settings")
        print("   sort + cancel worse than baseline:", sum(e["sort + cancel"] > e["baseline"] for e in part))
        print("   best version:", {n: best.count(n) for n in circuits if n in best})


if __name__ == "__main__":
    main()
