"""
run_experiment.py

Run the whole project from start to finish:

  1. Get the H2 Hamiltonian and the exact energy.
  2. Find the best angle theta with a noiseless simulation (this is the VQE part).
  3. Build several versions of the circuit at that angle:
       - baseline              (no optimization)
       - cancel only           (delete gates that undo each other)
       - sort + cancel         (sort the terms first, then delete)
       - Cirq CZ only          (Cirq's built-in optimizer for a CZ gate set)
       - sort + cancel + Cirq  (our pass first, then Cirq's)
     and print a gate count table, including the tree-shaped CNOT ladder.
  4. Run the main versions with noise on the gates and compare the energy to the exact answer.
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
                      count_all_gates, two_qubit_depth, best_order,
                      to_native_cz)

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

    The scan only covers -pi/2 to pi/2 on purpose. theta and theta + pi give
    the same final energy (up to rounding), but the gates in the middle of
    the circuit are different, so the noisy results are different too. An
    earlier version scanned -pi to pi and the choice between the two came
    down to rounding, which made the noisy numbers change between computers.
    Keeping the smallest angle makes the result the same everywhere.
    """
    grid = np.linspace(-np.pi / 2, np.pi / 2, 181)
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

    # 3. the different versions of the circuit
    baseline = build_circuit(theta, terms, qubits)
    cancel_only = cancel_inverse_gates(baseline)
    optimized = optimize(theta, terms, qubits)
    cirq_only = to_native_cz(baseline)
    ours_then_cirq = to_native_cz(optimized)

    # tree-shaped CNOT ladders: same idea, fewer time steps
    tree_baseline = build_circuit(theta, terms, qubits, shape="tree")
    tree_optimized = optimize(theta, terms, qubits, shape="tree")
    print("\nSearching all 40,320 term orderings for each ladder shape (about a minute)...")
    chain_terms, _ = best_order(terms, qubits, shape="chain")
    tree_terms, _ = best_order(terms, qubits, shape="tree")
    chain_best = cancel_inverse_gates(build_circuit(theta, chain_terms, qubits))
    tree_best = cancel_inverse_gates(build_circuit(theta, tree_terms, qubits, shape="tree"))

    table = {
        "baseline": baseline,
        "cancel only": cancel_only,
        "sort + cancel": optimized,
        "best order + cancel": chain_best,
        "tree baseline": tree_baseline,
        "tree sort + cancel": tree_optimized,
        "tree best order": tree_best,
        "Cirq CZ only": cirq_only,
        "ours + Cirq CZ": ours_then_cirq,
    }

    print("\nGate counts (two-qubit gates are CNOTs, or CZs for the Cirq rows)")
    print(f"{'version':<22}{'two-qubit':>10}{'2q depth':>10}{'total':>8}")
    for name, circuit in table.items():
        print(f"{name:<22}{count_two_qubit_gates(circuit):>10}"
              f"{two_qubit_depth(circuit):>10}{count_all_gates(circuit):>8}")

    # every version must still be the same circuit
    u_ref = baseline.unitary(qubit_order=qubits)
    for name, circuit in table.items():
        same = cirq.allclose_up_to_global_phase(u_ref, circuit.unitary(qubit_order=qubits), atol=1e-6)
        assert same, name
    print("All versions have the same unitary as the baseline (up to global phase).")

    # 4. noise sweep on the main versions
    # Real two-qubit gate errors on good hardware are around 0.001 to 0.01,
    # so this range covers the realistic case.
    circuits = {
        "baseline": baseline,
        "Cirq CZ only": cirq_only,
        "sort + cancel": optimized,
        "ours + Cirq CZ": ours_then_cirq,
    }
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

    # how much of the error did each optimization remove?
    print("\nError removed compared to baseline")
    print(f"{'p (2-qubit)':<14}" + "".join(f"{name:>16}" for name in list(circuits)[1:]))
    for i, p in enumerate(noise_levels):
        if p == 0:
            continue
        row = f"{p:<14.4f}"
        for name in list(circuits)[1:]:
            removed = 1 - errors[name][i] / errors["baseline"][i]
            row += f"{100 * removed:>15.1f}%"
        print(row)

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
