# Reducing two-qubit gate count in an H2 VQE circuit

This project builds the variational circuit for the hydrogen molecule (H2), removes redundant two-qubit gates with a simple compiler pass, and measures how much the optimization improves the energy under gate noise. The optimized circuit is checked against the original for exact equivalence, and energies are checked against the full CI result from PySCF. It also compiles the circuit to a CZ gate set, the native two-qubit gate on neutral-atom hardware, and compares against Cirq's built-in optimizer.

Everything is plain Python (Cirq, OpenFermion, PySCF, NumPy, scikit-learn) and runs on a laptop in a few minutes.

![Energy error under noise](results.png)

## How this builds on my coursework

I built this project in December 2026, at the end of autumn quarter, to apply what I learned in two graduate courses, CHEM 550 (Quantum Mechanics) and CHEM 542 (Machine Learning for Materials Science). The problem sets and homeworks in those courses gave me the tools, and this project points them at a new problem: running a chemistry calculation on a quantum circuit. Each piece below is something I first did on a classical computer in those courses, and the code for it is in this repo, written in the same plain NumPy and scikit-learn style.

**CHEM 550 (Quantum Mechanics, graduate course).** `qm_foundations.py`
- *Spin operators from alpha and beta (PS2).* The spin-1/2 matrices are built from the alpha and beta vectors as sums of outer products. They are the single-qubit Pauli matrices that the H2 Hamiltonian is written in.
- *Commutators and shared eigenvectors (PS3).* The eight Pauli terms in the ansatz all commute, and a test checks that with explicit commutators. That is the property that makes reordering them safe in the optimization pass.
- *Expectation values (PS2).* The energy is <psi|H|psi>, computed as an inner product in the noiseless case and as tr(rho H) when there is noise.
- *Hamiltonian matrix and variational convergence (PS4).* `box_ground_energy` builds a Hamiltonian matrix for a particle in a box with a barrier, diagonalizes it with `np.linalg.eigh`, and shows the ground state energy only goes down as the basis grows. That is the variational principle, and it is why minimizing over the ansatz angle works. The VQE tests check the energy never falls below the exact value.
- *Equivalence checks.* The circuit tests use the same `np.allclose` checks as the problem sets.

**CHEM 542 (Machine Learning for Materials Science, graduate course).** `ml_error_mitigation.py`
- *Regression on molecular data (HW2).* I train a scikit-learn polynomial regression (with scaling and a ridge penalty) to predict the noise-induced error in the energy from bond length, noise level, and the noisy energy.
- *Train and test split, error metrics (HW2 to HW4).* The model trains on some H2 bond lengths and is tested on three it never saw, scored by mean absolute error against the exact full CI energy.
- *Benchmark against a physics-based reference.* It is compared with zero-noise extrapolation, the standard non-ML approach.

## What I learned

The last CHEM 550 problem set of the quarter (PS8) is on the linear variational principle: expand a wavefunction in a fixed basis, build the Hamiltonian matrix in that basis, and solve the secular equation det(H - ES) = 0 (with an orthonormal basis this is just diagonalizing H). Its lowest eigenvalue is an upper bound on the true ground state energy, and the bound can only improve as the basis grows. The problem set does this for a quartic oscillator in a harmonic oscillator basis of 5 to 50 functions, and also uses the virial theorem as a check on the result.

Working through it changed how I read this project:

- **Two ways to use the same principle.** The linear method varies the coefficients of a basis, so finding the best state is one matrix diagonalization. VQE varies the angle of a circuit, so finding the best state is an optimization over a nonlinear parameter, closer to the single-exponent trial functions in PS8 problem 3. Both are guaranteed to stay above the exact energy, which is why the tests here check that the VQE energy never goes below full CI.
- **The exact answer in this repo is itself a linear variational calculation.** `exact_ground_energy_two_electrons` builds the 6 x 6 Hamiltonian matrix in the basis of two-electron states and takes its lowest eigenvalue. In the STO-3G basis that is full CI, so it is the reference every circuit is compared against.
- **The ansatz is the basis.** In PS8 the answer depends on how big the basis is. In VQE it depends on what states the circuit can reach. A circuit that cannot reach the ground state stops above it, no matter how well the angle is tuned. For H2 in this basis one double excitation is enough, which is why a single angle reaches full CI.
- **Checks matter more than numbers.** The virial theorem in PS8 is a check on whether a result is physical, the same role the unitary-equivalence tests play here for the compiler pass.

These notes cover the concepts only. My PS8 answers are not in this repo.

## Machine learning result

Mean absolute energy error on the three held-out bond lengths (0.6, 0.9 and 1.2 Angstrom), averaged over noise levels from 0.0005 to 0.004:

| Method | Error (Hartree) | Noisy runs needed per new geometry |
|---|---|---|
| Raw noisy energy | 0.0765 | 1 |
| Zero-noise extrapolation | 0.0025 | 5 |
| Learned correction | 0.0008 | 1 |

On this data the learned correction removes about 99% of the noise error and does better than zero-noise extrapolation, with one noisy run instead of five. That sounds better than it is, and the reasons matter:

- The test bond lengths sit inside the training range (0.5 to 1.5 Angstrom), so this is interpolation. Nothing here says the model would work at a new molecule or far outside the range.
- The simulated noise is smooth depolarizing noise, so the error is close to a simple function of the noise level and the energy. Real hardware noise is messier.
- The data set is 55 points from one molecule. The model choice (degree-2 polynomial with a tiny ridge penalty) was fixed before looking at the test error.
- As a sanity check, a quadratic fit of the exact energy against bond length alone gives 0.015 Hartree on the same test points, so the model is using the noisy energy and not just memorizing the energy curve.

An earlier version of this table showed 0.0034 for the learned correction. That run had the angle bug described under "Reproducibility" below, which mixed two different circuits across bond lengths and made the data noisier. It is a proof of concept for the idea and not evidence that it works on real hardware.

## Summary

- The H2 ansatz compiles to 48 two-qubit gates. A sort-and-cancel pass reduces this to 40 (17% fewer).
- Compiled to a CZ gate set, Cirq's built-in optimizer alone gets the baseline to 46 CZs. Running my pass first and then Cirq's optimizer gets it to 34 (29% fewer than the original 48).
- A tree-shaped CNOT ladder keeps the same gate count but cuts the two-qubit depth from 48 to 32 time steps.
- Every version is checked to have the same unitary as the original (up to global phase), at 15 angles, plus a stress test of the cancel pass on 30 random circuits.
- With depolarizing noise on every gate, the energy error is about 14% lower after my pass and about 20% lower after my pass plus Cirq's CZ optimizer.
- The gains are modest, and the limitations section is explicit about why.

## Background

**The problem.** We want the ground-state energy of H2 in the STO-3G basis. After the Jordan-Wigner mapping, the electronic Hamiltonian is a sum of Pauli strings on 4 qubits (one per spin orbital). The exact answer from full CI is -1.137284 Hartree at 0.74 Angstrom.

**VQE.** The variational principle guarantees that the energy of any trial state is at least the ground-state energy. VQE exploits this by preparing a parameterized trial state on a quantum computer, measuring its energy, and tuning the parameters to lower it. The parameterized circuit is called the ansatz.

**The ansatz.** For H2 in a minimal basis, a single double excitation, exp(theta * T) with T = a3† a2† a1 a0 - h.c., is enough to reach the exact ground state. Under Jordan-Wigner, T becomes a sum of 8 mutually commuting Pauli strings, each with a coefficient of magnitude 1/8. Each term exp(-i phi/2 P) is implemented as a basis change (H for X, Rx(pi/2) for Y), a CNOT ladder that accumulates parity onto one qubit, an Rz rotation, the reversed ladder, and the inverse basis change. With 4-qubit strings, each term costs 6 CNOTs, so the circuit has 8 x 6 = 48.

**Why two-qubit gates matter.** On real hardware, two-qubit gates are typically one to two orders of magnitude noisier than single-qubit gates, so total two-qubit gate count is a good first proxy for how much noise a circuit accumulates. Infleqtion's recent neutral-atom paper reports CZ fidelities of about 98 to 99.5% next to single-qubit fidelities of 99.8% (local) and 99.96% (global).

## The optimization pass

Two steps, both in `circuits.py`:

1. **Sort the terms.** The 8 Pauli exponentials commute, so any ordering gives the same unitary. Sorting places terms with similar structure next to each other. Adjacent terms that share a basis change on a given qubit let the end of one block and the start of the next line up.
2. **Cancel inverse gate pairs.** Scan the gate list, and for each new gate, look at the most recent gate touching any of the same qubits. If that gate acts on exactly the same qubits and is the inverse of the new gate (H and H, the same CNOT twice, Rx(pi/2) and Rx(-pi/2)), nothing happened in between on those qubits, so both are removed. Removals cascade, because deleting one pair can expose another.

Cancellation alone removes no CNOTs, since the unsorted terms block each other with basis-change gates. The sort is what exposes the cancellations. An exhaustive check over all 8! = 40,320 term orderings (`best_order` in `circuits.py`) shows 40 two-qubit gates is the minimum this ladder scheme can reach, so the simple sort is already optimal for it.

Two more steps, both motivated by the papers below:

3. **Tree-shaped ladder.** The CNOT ladder only has to put the parity of the qubits on one qubit, and parity does not care about order or grouping. Instead of a chain (0 to 1, 1 to 2, 2 to 3, three time steps), a tree does 0 to 1 and 2 to 3 at the same time, then 1 to 3 (two time steps). Same number of CNOTs, less depth. With the tree ladder the simple sort is no longer optimal: it gives 40 CNOTs, while the exhaustive search finds an ordering with 36.
4. **Native CZ compilation.** `to_native_cz` hands the circuit to Cirq's built-in optimizer for a CZ plus single-qubit gate set. That optimizer merges runs of gates on the same pair of qubits into one two-qubit unitary and rebuilds it with at most three CZs (the KAK decomposition). On the raw circuit it only finds 2 CZs to remove. After my pass has cleaned up the circuit, it finds 6 more.

## Results

The best angle from a noiseless scan is theta = -0.1128, giving -1.137284 Hartree, which matches full CI to within numerical precision.

| Version | Two-qubit gates | Two-qubit depth | All gates |
|---|---|---|---|
| Baseline (chain ladder) | 48 CNOT | 48 | 122 |
| Cancel only | 48 CNOT | 48 | 98 |
| Sort + cancel | 40 CNOT | 40 | 90 |
| Tree ladder, sort + cancel | 40 CNOT | 32 | 90 |
| Tree ladder, best of all orderings | 36 CNOT | 32 | 82 |
| Cirq CZ optimizer only | 46 CZ | 46 | 132 |
| Sort + cancel, then Cirq CZ optimizer | 34 CZ | 34 | 92 |

Energy error (Hartree) with depolarizing noise after every gate (single-qubit error rate is one tenth of the two-qubit rate):

| Two-qubit error rate | Baseline | Cirq CZ only | Sort + cancel | Sort + cancel + Cirq CZ |
|---|---|---|---|---|
| 0.0005 | 0.0249 | 0.0258 | 0.0213 (14.8% lower) | 0.0197 (20.8% lower) |
| 0.0010 | 0.0492 | 0.0509 | 0.0421 (14.6% lower) | 0.0391 (20.6% lower) |
| 0.0020 | 0.0960 | 0.0992 | 0.0824 (14.2% lower) | 0.0768 (20.1% lower) |
| 0.0040 | 0.1828 | 0.1884 | 0.1584 (13.4% lower) | 0.1480 (19.1% lower) |

The error removed is smaller than the reduction in two-qubit gates because the single-qubit gates also contribute noise. Cirq's optimizer alone makes things slightly worse here (about 3% more error): it removes 2 two-qubit gates but adds single-qubit gates when it rebuilds the circuit, and with this noise model that is a bad trade. The tree ladder rows are not in the noise sweep because this noise model has no idle errors, so lower depth would not show up in the energy.

## Reproducibility

theta and theta + pi give the same noiseless energy, but they are different circuits in the middle, so they respond to noise differently. The first version of `run_experiment.py` scanned theta from -pi to pi, and which of the two minima it picked came down to rounding. On one machine it picked -0.113 (14% error reduction), on another 3.029 (about 19%). The scan now covers -pi/2 to pi/2 only, so it always picks -0.113, and a test checks that. All numbers in this README come from the fixed version.

## Verification

Reducing gate count only matters if the circuit still computes the same thing. `tests/test_circuits.py` checks that:

- each Pauli-rotation block matches exp(-i phi/2 P) computed directly with linear algebra, for both ladder shapes
- the optimized circuit has the same unitary as the original, up to global phase, at 15 angles (5 hand-picked, 10 random) and for both ladder shapes
- the Cirq CZ version is equivalent too, and its only two-qubit gate is CZ
- the cancel pass keeps the unitary unchanged on 30 random circuits built from CNOT, H, Rx(+-pi/2) and Rz gates (breaking the pass on purpose makes these tests fail, so they do catch bugs)
- two CNOTs cancel only when nothing sits between them on either qubit
- the gate counts quoted here (48, 40, 34) stay the same
- the angle scan always picks the small angle
- the 2-electron ground energy from the matrix agrees with PySCF's full CI energy
- the ansatz reaches the exact ground-state energy and never falls below it, as the variational principle requires

CI runs the tests on every push.

## Limitations

- Only H2 at one geometry (0.74 Angstrom, STO-3G). Larger molecules such as LiH need more qubits and have more terms to optimize, and are the natural next step.
- The ansatz has a single parameter. That suffices for H2 in a minimal basis, and the tests confirm it reaches full CI.
- The noise model is simple depolarizing noise on every gate. It ignores idle errors, measurement error, atom loss, crosstalk, and the fact that some single-qubit rotations are effectively noiseless on real devices. Because there are no idle errors, the depth savings from the tree ladder do not show up in the energy.
- The CZ comparison uses Cirq's general-purpose optimizer. It is not Superstaq, and it does not model Infleqtion's global rotation gates, where the cost depends on rotation angle and on how single-qubit gates are grouped.
- theta is optimized without noise and then reused in the noisy runs. A real VQE would optimize in the presence of noise.
- The gain is modest (48 to 34 two-qubit gates, about 20% lower energy error at best). Hand-built circuits for fermionic double excitations in the literature use far fewer CNOTs (around 13), so this pass is well short of the best known circuit.
- At the noise rates tested, no version reaches chemical accuracy (1.6 mHartree) without error mitigation.

## Possible extensions

- Extend to LiH, with more qubits and many more excitation terms.
- Try a small neural network (as in HW3) for the error correction, and test it on a noise model with correlated errors.
- Group commuting Pauli terms and diagonalize them together to remove more two-qubit gates.
- Add idle noise per time step, so the tree ladder's lower depth can be measured.
- Compile to Infleqtion's global rotation gates and minimize their total pulse area, as in section II.B of the Superstaq paper.
- Optimize theta under noise instead of reusing the noiseless angle.

## Running it

```
pip install -r requirements.txt
python run_experiment.py        # gate counts and noise sweep (about a minute)
python ml_error_mitigation.py   # learned error correction (about a minute)
python qm_foundations.py        # the quantum mechanics checks
pytest
```

`run_experiment.py` prints the tables above and saves `results.png` and `results.csv`.

## Connection to Infleqtion's papers

- [Superstaq: Deep Optimization of Quantum Programs](https://arxiv.org/abs/2309.05157) (Campbell et al., 2023). Two ideas from this paper show up here. First, decomposing to the hardware's native gates exposes cancellations that a higher-level view hides (their Qubit Coupled Cluster example, a chemistry circuit made of the same CNOT ladders). Second, on Infleqtion's neutral-atom device the native two-qubit gate is CZ and the error budget is dominated by two-qubit gates. That is why this project counts CZs after compiling, and why it compares against Cirq's own CZ optimizer, which the paper names as its first decomposition step.
- [Demonstration of a Logical Architecture Uniting Motion and In-Place Entanglement](https://arxiv.org/abs/2509.13247) (Rines et al., 2025). Section IV points out that a CX ladder only computes a parity, so it can be rearranged in any order, and uses that to build constant-depth logical ladders. The tree-shaped ladder here is a much simpler use of the same fact, on physical qubits, with no ancillas or mid-circuit measurement. The paper's gate fidelities also set the realistic range for the noise sweep.

This project is a small, from-scratch exercise built around those ideas. It does not reproduce either paper's methods or results.

## Files

| File | What it does |
|---|---|
| `h2_setup.py` | H2 Hamiltonian via PySCF and OpenFermion, exact energy |
| `circuits.py` | Ansatz circuit builder, ladder shapes, the optimization pass, CZ compilation |
| `run_experiment.py` | Angle scan, gate count table, noise sweep, plot |
| `qm_foundations.py` | Spin matrices, commutators, particle-in-a-box convergence (CHEM 550 style) |
| `ml_error_mitigation.py` | Learned noise correction vs zero-noise extrapolation (CHEM 542 style) |
| `tests/` | Correctness tests |
