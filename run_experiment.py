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


def add_noise(circuit, p_two_qubit, qubits=None,
              t_over_t1=0.0, t_over_t2=0.0, readout_error=0.0,
              one_qubit_time=1.0, one_qubit_error_ratio=0.1, charge_rest=False):
    """Put noise channels into the circuit.

    Three kinds, which are the three things a real machine's calibration
    report keeps track of:

      1. Gate error. A depolarizing channel after every gate. Two-qubit
         gates get p_two_qubit, single-qubit gates get 10 times less by default, since
         they are much cleaner on real hardware.

      2. Idle error. A qubit that is sitting still is not safe: it loses
         energy on a timescale T1 and loses phase on a timescale T2. Each
         moment of the circuit takes some time t, so an idle qubit in that
         moment gets amplitude damping with probability 1 - exp(-t/T1) and
         phase damping with 1 - exp(-t/T2). The knobs here are the ratios
         t_over_t1 = t/T1 and t_over_t2 = t/T2, because only the ratio of
         moment duration to coherence time matters.

         This is why the function walks the circuit moment by moment rather
         than gate by gate. Walking the gates charges nothing for waiting,
         so a pass that cuts depth gets no credit for it. (The T2 a
         lab would measure follows 1/T2_lab = 1/(2 T1) + 1/(2 T2), with T2
         the value given here, because amplitude damping removes phase too.
         The two are equal when T1 = T2.)

      3. Readout error. A bit flip on each qubit at the end, with
         probability 1 - (readout fidelity), applied before the energy is
         taken. That is what imperfect measurement does to a Z-basis
         expectation value.

    With t_over_t1, t_over_t2 and readout_error all left at 0, no idle or
    readout channel is added at all and the result is the gate-only model
    this project started with.

    one_qubit_time is how long a moment holding only single-qubit gates
    lasts, as a fraction of a moment holding a two-qubit gate. The default
    of 1 charges both the same. Real single-qubit gates are usually several
    times faster, and idle_sensitivity.py shows that this matters.
    charge_rest=True also charges a qubit that finishes a short gate inside a
    long moment for the rest of that moment.

    one_qubit_error_ratio is the single-qubit gate error as a fraction of
    the two-qubit one. compiled_comparison.py varies it.
    """
    p_one_qubit = p_two_qubit * one_qubit_error_ratio
    if qubits is None:
        qubits = sorted(circuit.all_qubits())

    noisy = cirq.Circuit()
    for moment in circuit:
        slow = any(len(op.qubits) == 2 for op in moment.operations)
        time = 1.0 if slow else one_qubit_time
        gamma_amp = 1.0 - np.exp(-t_over_t1 * time)
        gamma_phase = 1.0 - np.exp(-t_over_t2 * time)
        busy = set()
        for op in moment.operations:
            busy.update(op.qubits)
        ops = list(moment.operations)
        for op in moment.operations:
            if len(op.qubits) == 2:
                ops.append(cirq.depolarize(p_two_qubit, n_qubits=2).on(*op.qubits))
            else:
                ops.append(cirq.depolarize(p_one_qubit).on(*op.qubits))
        for q in qubits:
            if q in busy:
                continue
            if gamma_amp > 0:
                ops.append(cirq.amplitude_damp(gamma_amp).on(q))
            if gamma_phase > 0:
                ops.append(cirq.phase_damp(gamma_phase).on(q))
        if charge_rest and slow and one_qubit_time < 1:
            rest = 1.0 - one_qubit_time
            for op in moment.operations:
                if len(op.qubits) == 1:
                    ops.append(cirq.amplitude_damp(1.0 - np.exp(-t_over_t1 * rest)).on(*op.qubits))
                    ops.append(cirq.phase_damp(1.0 - np.exp(-t_over_t2 * rest)).on(*op.qubits))
        noisy.append(ops, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)

    if readout_error > 0:
        noisy.append([cirq.bit_flip(readout_error).on(q) for q in qubits],
                     strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
    return noisy


def noisy_energy(circuit, p_two_qubit, qubits, h_matrix,
                 t_over_t1=0.0, t_over_t2=0.0, readout_error=0.0,
                 one_qubit_time=1.0, one_qubit_error_ratio=0.1, charge_rest=False):
    """Energy from a density matrix simulation with noise."""
    noisy_circuit = add_noise(circuit, p_two_qubit, qubits=qubits,
                              t_over_t1=t_over_t1, t_over_t2=t_over_t2,
                              readout_error=readout_error,
                              one_qubit_time=one_qubit_time,
                              one_qubit_error_ratio=one_qubit_error_ratio,
                              charge_rest=charge_rest)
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

    # 6. the same sweep again, but charging for idle time and readout
    #
    # The sweep above charges only for gates, so "sort + cancel" and
    # "tree sort + cancel" (40 two-qubit gates each) are compared on how
    # errors spread through them and nothing else. The tree ladder was
    # built to cut depth (40 -> 32), and it gets no credit for that. Charging idle qubits per moment makes depth cost
    # something, which is what this second sweep measures.
    #
    # The numbers below are ratios, not device data: t/T1 = t/T2 = 0.002
    # says one moment of circuit time costs a fifth of a percent of the
    # coherence time, and 0.99 readout fidelity is a plausible round number.
    # Nothing here is measured from hardware.
    depth_circuits = {
        "baseline": baseline,
        "sort + cancel": optimized,
        "tree sort + cancel": tree_optimized,
        "tree best order": tree_best,
        "ours + Cirq CZ": ours_then_cirq,
    }
    T_OVER_T1 = 0.002
    T_OVER_T2 = 0.002
    READOUT_ERROR = 0.01
    idle_errors = {name: [] for name in depth_circuits}
    for p in noise_levels:
        for name, circuit in depth_circuits.items():
            energy = noisy_energy(circuit, p, qubits, h_matrix,
                                  t_over_t1=T_OVER_T1, t_over_t2=T_OVER_T2,
                                  readout_error=READOUT_ERROR)
            idle_errors[name].append(energy - exact_energy)

    print(f"\nEnergy error (Hartree) with idle and readout error as well "
          f"(t/T1 = t/T2 = {T_OVER_T1}, readout fidelity {1 - READOUT_ERROR})")
    print(f"{'version':<22}{'two-qubit':>10}{'2q depth':>10}"
          + "".join(f"{p:>12.4f}" for p in noise_levels))
    for name, circuit in depth_circuits.items():
        row = (f"{name:<22}{count_two_qubit_gates(circuit):>10}"
               f"{two_qubit_depth(circuit):>10}")
        row += "".join(f"{e:>12.5f}" for e in idle_errors[name])
        print(row)

    gap = [t - s for s, t in zip(idle_errors["sort + cancel"],
                                 idle_errors["tree sort + cancel"])]
    print("\nsort + cancel vs tree sort + cancel: same 40 two-qubit gates, "
          "depth 40 vs 32.")
    gate_only = [noisy_energy(tree_optimized, p, qubits, h_matrix)
                 - noisy_energy(optimized, p, qubits, h_matrix) for p in noise_levels]
    print(f"  gate-only model:      difference ranges "
          f"{min(gate_only):+.5f} to {max(gate_only):+.5f} Hartree")
    print(f"  with idle + readout:  difference ranges "
          f"{min(gap):+.5f} to {max(gap):+.5f} Hartree")

    plt.figure(figsize=(7, 4.5))
    for name in depth_circuits:
        n2 = count_two_qubit_gates(depth_circuits[name])
        d2 = two_qubit_depth(depth_circuits[name])
        plt.plot(noise_levels, idle_errors[name], marker="o",
                 label=f"{name} ({n2} gates, depth {d2})")
    plt.axhline(CHEMICAL_ACCURACY, color="gray", linestyle="--",
                label="chemical accuracy")
    plt.xlabel("two-qubit gate error probability")
    plt.ylabel("energy error (Hartree)")
    plt.title(f"H2 with idle and readout error (t/T1 = {T_OVER_T1})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results_idle.png", dpi=150)
    print("Saved plot to results_idle.png")

    with open("results_idle.csv", "w") as f:
        f.write("p_two_qubit," + ",".join(depth_circuits) + "\n")
        for i, p in enumerate(noise_levels):
            f.write(f"{p}," + ",".join(str(idle_errors[name][i])
                                       for name in depth_circuits) + "\n")
    print("Saved numbers to results_idle.csv")


if __name__ == "__main__":
    main()
