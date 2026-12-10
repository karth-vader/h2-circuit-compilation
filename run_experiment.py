"""
run_experiment.py

Run the whole project from start to finish:

  1. Get the H2 Hamiltonian and the exact energy.
  2. Find the best angle theta with a noiseless simulation (this is the VQE part).
  3. Build three versions of the circuit at that angle:
       - baseline        (no optimization)
       - cancel only     (delete gates that undo each other)
       - sort + cancel   (sort the terms first, then delete)
  4. Run each version with noise on the gates and compare the energy to the exact answer.
  5. Save a plot and a table.

Run it with:   python run_experiment.py
"""

import numpy as np
import cirq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from h2_setup import get_h2, hamiltonian_matrix
from circuits import (get_excitation_terms, build_circuit, optimize,
                      cancel_inverse_gates, count_two_qubit_gates,
                      count_all_gates)

CHEMICAL_ACCURACY = 0.0016  # Hartree, a common target for chemistry


def noiseless_energy(theta, terms, qubits, h_matrix):
    """Energy of the trial state, no noise."""
    circuit = build_circuit(theta, terms, qubits)
    state = circuit.final_state_vector(qubit_order=qubits)
    return np.real(np.vdot(state, h_matrix @ state))


def find_best_theta(terms, qubits, h_matrix):
    """The VQE step: find the angle that gives the lowest energy.

    There is only one angle, so we can scan a grid and then polish the best
    spot. (A bigger molecule would need a real optimizer.)
    """
    grid = np.linspace(-np.pi, np.pi, 361)
    energies = [noiseless_energy(t, terms, qubits, h_matrix) for t in grid]
    best = grid[int(np.argmin(energies))]

    result = minimize_scalar(
        lambda t: noiseless_energy(t, terms, qubits, h_matrix),
        bounds=(best - 0.05, best + 0.05),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return result.x, result.fun


def add_noise(circuit, p_two_qubit):
    """Put a depolarizing noise channel after every gate.

    Two-qubit gates get error probability p_two_qubit. Single-qubit gates
    get 10 times less, since they are much cleaner on real hardware.
    """
    p_one_qubit = p_two_qubit / 10.0
    noisy_ops = []
    for op in circuit.all_operations():
        noisy_ops.append(op)
        if len(op.qubits) == 2:
            noisy_ops.append(cirq.depolarize(p_two_qubit, n_qubits=2).on(*op.qubits))
        else:
            noisy_ops.append(cirq.depolarize(p_one_qubit).on(*op.qubits))
    return cirq.Circuit(noisy_ops)


def noisy_energy(circuit, p_two_qubit, qubits, h_matrix):
    """Energy from a density matrix simulation with noise."""
    noisy_circuit = add_noise(circuit, p_two_qubit)
    simulator = cirq.DensityMatrixSimulator()
    result = simulator.simulate(noisy_circuit, qubit_order=qubits)
    rho = result.final_density_matrix
    return np.real(np.trace(rho @ h_matrix))


def main(bond_length=0.74):
    qubits = cirq.LineQubit.range(4)

    # 1. molecule
    h_qubit, exact_energy = get_h2(bond_length)
    h_matrix = hamiltonian_matrix(h_qubit)
    print(f"Exact (FCI) energy: {exact_energy:.6f} Hartree")

    # 2. VQE angle
    terms = get_excitation_terms()
    theta, vqe_energy = find_best_theta(terms, qubits, h_matrix)
    print(f"Best theta: {theta:.5f}")
    print(f"Noiseless VQE energy: {vqe_energy:.6f} (error {vqe_energy - exact_energy:.2e})")

    # 3. three circuits
    baseline = build_circuit(theta, terms, qubits)
    cancel_only = cancel_inverse_gates(baseline)
    optimized = optimize(theta, terms, qubits)

    circuits = {
        "baseline": baseline,
        "cancel only": cancel_only,
        "sort + cancel": optimized,
    }

    print("\nGate counts")
    print(f"{'version':<16}{'two-qubit':>10}{'total':>8}")
    for name, circuit in circuits.items():
        print(f"{name:<16}{count_two_qubit_gates(circuit):>10}{count_all_gates(circuit):>8}")

    # 4. noise sweep
    # Real two-qubit gate errors on good hardware are around 0.001 to 0.01,
    # so this range covers the realistic case.
    noise_levels = np.linspace(0.0, 0.004, 9)
    errors = {name: [] for name in circuits}

    for p in noise_levels:
        for name, circuit in circuits.items():
            energy = noisy_energy(circuit, p, qubits, h_matrix)
            errors[name].append(energy - exact_energy)

    print("\nEnergy error (Hartree) = noisy energy - exact energy")
    header = f"{'p (2-qubit)':<14}" + "".join(f"{name:>16}" for name in circuits)
    print(header)
    for i, p in enumerate(noise_levels):
        row = f"{p:<14.4f}" + "".join(f"{errors[name][i]:>16.5f}" for name in circuits)
        print(row)

    # how much of the error did the optimization remove?
    print("\nError removed by sort + cancel, compared to baseline")
    for i, p in enumerate(noise_levels):
        if p == 0:
            continue
        removed = 1 - errors["sort + cancel"][i] / errors["baseline"][i]
        print(f"p = {p:.4f}: {100 * removed:.1f}%")

    # 5. plot
    plt.figure(figsize=(7, 4.5))
    for name in circuits:
        n2 = count_two_qubit_gates(circuits[name])
        plt.plot(noise_levels, errors[name], marker="o", label=f"{name} ({n2} two-qubit gates)")
    plt.axhline(CHEMICAL_ACCURACY, color="gray", linestyle="--", label="chemical accuracy")
    plt.xlabel("two-qubit gate error probability")
    plt.ylabel("energy error (Hartree)")
    plt.title("H2: energy error under noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nSaved plot to results.png")

    # save the numbers too
    with open("results.csv", "w") as f:
        f.write("p_two_qubit," + ",".join(circuits) + "\n")
        for i, p in enumerate(noise_levels):
            f.write(f"{p}," + ",".join(str(errors[name][i]) for name in circuits) + "\n")
    print("Saved numbers to results.csv")


if __name__ == "__main__":
    main()
