# Reducing two-qubit gate count in an H2 VQE circuit

This project builds the variational circuit for the hydrogen molecule (H2), removes redundant two-qubit gates with a simple compiler pass, and measures how much the optimization improves the energy under gate noise. The optimized circuit is checked against the original for exact equivalence, and energies are checked against the full CI result from PySCF.

Everything is plain Python (Cirq, OpenFermion, PySCF, NumPy) and runs on a laptop in a few seconds.

![Energy error under noise](results.png)

## Summary

- The H2 ansatz compiles to 48 two-qubit gates. A sort-and-cancel pass reduces this to 40 (17% fewer).
- The optimized circuit is unitarily equivalent to the original (up to global phase), verified by tests at several angles.
- With depolarizing noise on every gate, the optimized circuit's energy error is about 14% lower across the noise range tested.
- The gain is modest, and the limitations section is explicit about why.

## Background

**The problem.** We want the ground-state energy of H2 in the STO-3G basis. After the Jordan-Wigner mapping, the electronic Hamiltonian is a sum of Pauli strings on 4 qubits (one per spin orbital). The exact answer from full CI is -1.137284 Hartree at 0.74 Angstrom.

**VQE.** The variational principle guarantees that the energy of any trial state is at least the ground-state energy. VQE exploits this by preparing a parameterized trial state on a quantum computer, measuring its energy, and tuning the parameters to lower it. The parameterized circuit is called the ansatz.

**The ansatz.** For H2 in a minimal basis, a single double excitation, exp(theta * T) with T = a3† a2† a1 a0 - h.c., is enough to reach the exact ground state. Under Jordan-Wigner, T becomes a sum of 8 mutually commuting Pauli strings, each with a coefficient of magnitude 1/8. Each term exp(-i phi/2 P) is implemented as a basis change (H for X, Rx(pi/2) for Y), a CNOT ladder that accumulates parity onto one qubit, an Rz rotation, the reversed ladder, and the inverse basis change. With 4-qubit strings, each term costs 6 CNOTs, so the circuit has 8 x 6 = 48.

**Why two-qubit gates matter.** On real hardware, two-qubit gates are typically one to two orders of magnitude noisier than single-qubit gates, so total two-qubit gate count is a good first proxy for how much noise a circuit accumulates.

## The optimization pass

Two steps, both in `circuits.py`:

1. **Sort the terms.** The 8 Pauli exponentials commute, so any ordering gives the same unitary. Sorting places terms with similar structure next to each other. Adjacent terms that share a basis change on a given qubit let the end of one block and the start of the next line up.
2. **Cancel inverse gate pairs.** Scan the gate list, and for each new gate, look at the most recent gate touching any of the same qubits. If that gate acts on exactly the same qubits and is the inverse of the new gate (H and H, the same CNOT twice, Rx(pi/2) and Rx(-pi/2)), nothing happened in between on those qubits, so both are removed. Removals cascade, because deleting one pair can expose another.

Cancellation alone removes no CNOTs, since the unsorted terms block each other with basis-change gates. The sort is what exposes the cancellations. An exhaustive check over all 8! = 40,320 term orderings shows 40 two-qubit gates is the minimum this ladder scheme can reach, so the simple sort is already optimal for it.

## Results

The best angle from a noiseless scan is theta = -0.1128, giving -1.137284 Hartree, which matches full CI to within numerical precision.

| Version | Two-qubit gates | All gates |
|---|---|---|
| Baseline | 48 | 122 |
| Cancel only | 48 | 98 |
| Sort + cancel | 40 | 90 |

Energy error (Hartree) with depolarizing noise after every gate (single-qubit error rate is one tenth of the two-qubit rate):

| Two-qubit error rate | Baseline | Sort + cancel | Error removed |
|---|---|---|---|
| 0.0005 | 0.0249 | 0.0213 | 14.8% |
| 0.0010 | 0.0492 | 0.0421 | 14.6% |
| 0.0020 | 0.0960 | 0.0824 | 14.2% |
| 0.0040 | 0.1828 | 0.1584 | 13.4% |

The error removed is slightly smaller than the 17% reduction in two-qubit gates because the single-qubit gates also contribute noise, and the pass removes fewer of those.

## Verification

Reducing gate count only matters if the circuit still computes the same thing. `tests/test_circuits.py` checks that:

- each Pauli-rotation block matches exp(-i phi/2 P) computed directly with linear algebra
- the optimized circuit has the same unitary as the original, up to global phase, at several angles
- two CNOTs cancel only when nothing sits between them on either qubit
- the 2-electron ground energy from the matrix agrees with PySCF's full CI energy
- the ansatz reaches the exact ground-state energy and never falls below it, as the variational principle requires

CI runs the tests on every push.

## Connection to coursework

I built this at the end of the autumn quarter to apply material from two graduate courses, CHEM 550 (Quantum Mechanics) and CHEM 542 (Machine Learning for Materials Science). The code reuses the Python and linear algebra habits from the CHEM 550 problem sets, and it is written in the same plain NumPy style.

**CHEM 550 (Quantum Mechanics, graduate course).**
- *Operators as matrices.* PS2 and PS3 represent operators as NumPy arrays, take adjoints, build the spin-1/2 matrices, and check commutators and shared eigenvectors with `np.linalg.eig`. The Hamiltonian here is a sum of Pauli strings, which are tensor products of those same spin matrices, and the eight terms in the ansatz commute for the reason PS3 covers. That commuting property is what makes reordering them safe in the optimization pass.
- *Expectation values.* PS2 computes quantities of the form <W|M|V> by hand. The energy here is the same calculation, <psi|H|psi>, with a density matrix version when noise is present.
- *Variational principle.* PS4 builds a Hamiltonian matrix in a particle-in-a-box basis, diagonalizes it with `np.linalg.eigh`, and watches the ground state energy approach the exact value from above as the basis grows. The VQE energy behaves the same way, and the tests check that it never goes below the exact value.
- *Equivalence checks.* The unitary checks in the test suite use the same `np.allclose` habit from the problem sets.

**CHEM 542 (Machine Learning for Materials Science, graduate course).**
- Tuning the ansatz angle to minimize the energy has the same structure as fitting a model by minimizing a loss. The circuit is the model, theta is the parameter, and the energy is the objective, much like the fitting workflow in HW2.
- Results are benchmarked against a trusted reference, here the full CI energy, the way machine-learned models are checked against higher-level quantum calculations.

At present the machine learning connection is about method and not about a trained model. The learned error mitigation idea under possible extensions would add a real one.

## Limitations

- Only H2 at one geometry (0.74 Angstrom, STO-3G). Larger molecules such as LiH need more qubits and have more terms to optimize, and are the natural next step.
- The ansatz has a single parameter. That suffices for H2 in a minimal basis, and the tests confirm it reaches full CI.
- The noise model is simple depolarizing noise on every gate. It ignores idle errors, measurement error, crosstalk, and the fact that some single-qubit rotations are effectively noiseless on real devices.
- theta is optimized without noise and then reused in the noisy runs. A real VQE would optimize in the presence of noise.
- The gain is modest (17% fewer two-qubit gates, about 14% lower energy error). Methods that diagonalize groups of commuting Pauli terms together can reduce the cost further.
- At the noise rates tested, no version reaches chemical accuracy (1.6 mHartree) without error mitigation.

## Possible extensions

- Extend to LiH, with more qubits and many more excitation terms.
- Compare the VQE energies against a machine-learned model of molecular energies to connect the quantum and ML sides.
- Learned error mitigation: train a regression model on noisy energies across bond lengths and noise levels to predict the exact energy, and compare it against zero-noise extrapolation.
- Group commuting Pauli terms and diagonalize them together to remove more two-qubit gates.
- Optimize theta under noise instead of reusing the noiseless angle.

## Running it

```
pip install -r requirements.txt
python run_experiment.py
pytest
```

`run_experiment.py` prints the tables above and saves `results.png` and `results.csv`.

## Background reading

The idea of rewriting circuits at the gate level to suit hardware is motivated by [Deep Optimization of Quantum Programs](https://arxiv.org/abs/2309.05157) (Campbell et al., 2023). This project is a small, from-scratch illustration of the same general idea. It does not reproduce that paper's methods or results.

## Files

| File | What it does |
|---|---|
| `h2_setup.py` | H2 Hamiltonian via PySCF and OpenFermion, exact energy |
| `circuits.py` | Ansatz circuit builder and the optimization pass |
| `run_experiment.py` | Angle scan, noise sweep, plot |
| `tests/test_circuits.py` | Correctness tests |
