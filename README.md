# Cutting two-qubit gates in an H2 quantum chemistry circuit

A small project that builds the quantum circuit for the hydrogen molecule (H2), removes the two-qubit gates it does not need, and measures how much that helps when the gates are noisy.

It is written in plain Python with Cirq, OpenFermion and PySCF, and everything runs on a laptop in a few seconds.

![Energy error under noise](results.png)

## The question

Two-qubit gates are the noisiest operations on a quantum computer. A circuit that gives the same answer with fewer of them should land closer to the true energy when the hardware is imperfect. This project checks that on the smallest real chemistry problem.

## How it works

1. **Molecule to qubits** (`h2_setup.py`). PySCF computes the H2 Hamiltonian in the STO-3G basis. The Jordan-Wigner mapping turns it into a sum of Pauli strings on 4 qubits. The exact ground-state energy comes from PySCF's full CI calculation.
2. **Trial circuit** (`circuits.py`). The ansatz is exp(theta * T), where T moves both electrons from the occupied orbitals to the empty ones. After the mapping, T is a sum of 8 Pauli strings, and each one becomes a block of gates: basis change, CNOT ladder, one rotation, reverse ladder, undo basis change. This gives 48 two-qubit gates.
3. **Optimization pass** (`circuits.py`). Two simple steps:
   - *Sort* the 8 Pauli terms. They all commute, so the order does not change the result, but sorting puts similar terms next to each other.
   - *Cancel* neighboring gates that undo each other (H then H, the same CNOT twice, Rx(pi/2) then Rx(-pi/2)). The pass only cancels a pair when no other gate touches those qubits in between.
4. **VQE angle** (`run_experiment.py`). With one parameter, a grid scan plus a small refinement finds the angle with the lowest noiseless energy. It matches the exact energy.
5. **Noise experiment** (`run_experiment.py`). The three versions of the circuit run in a density-matrix simulation with depolarizing noise after every gate. Energy error is measured against the exact answer.

## Results

At the best angle (theta = -0.1128), the noiseless energy matches the exact value of -1.137284 Hartree.

| Version | Two-qubit gates | All gates |
|---|---|---|
| Baseline | 48 | 122 |
| Cancel only | 48 | 98 |
| Sort + cancel | 40 | 90 |

Energy error under noise (Hartree):

| Two-qubit error rate | Baseline | Sort + cancel | Error removed |
|---|---|---|---|
| 0.0005 | 0.0249 | 0.0213 | 14.8% |
| 0.0010 | 0.0492 | 0.0421 | 14.6% |
| 0.0020 | 0.0960 | 0.0824 | 14.2% |
| 0.0040 | 0.1828 | 0.1584 | 13.4% |

Cancelling alone does not remove any two-qubit gates, because the terms in their original order block each other. Sorting is what lines the CNOT ladders up. I also tried all 40,320 possible orderings of the 8 terms, and 40 two-qubit gates is the best this scheme can reach, so sorting is already optimal here.

## Checking that the optimization is correct

Fewer gates only matters if the circuit still does the same thing. The tests in `tests/test_circuits.py` check that:

- each Pauli block matches exp(-i * phi/2 * P) computed directly with linear algebra
- the optimized circuit has the same unitary as the original, up to global phase, at several angles
- two CNOTs cancel only when nothing sits between them
- the exact energy from the matrix agrees with PySCF's full CI energy
- the circuit reaches the exact ground-state energy and never goes below it, as the variational principle requires

## Running it

```
pip install -r requirements.txt
python run_experiment.py
pytest
```

`run_experiment.py` prints the tables above and saves `results.png` and `results.csv`.

## Limitations

- Only H2 at the equilibrium bond length (0.74 Angstrom). Larger molecules like LiH need more qubits and more terms, which is the natural next step.
- The ansatz has one parameter. For H2 in a minimal basis, the double excitation alone reaches the exact ground state, which the tests confirm.
- The noise model is simple: depolarizing noise after every gate, with single-qubit gates 10 times cleaner than two-qubit gates. Real devices have other error types, and some single-qubit rotations are essentially free.
- The angle is found without noise and then used in the noisy runs. A real VQE would optimize with noise included.
- The gains are modest, about 17% fewer two-qubit gates and about 14% less energy error. Methods that group commuting Pauli terms and diagonalize them together can do better, and would be a good extension.
- The noise levels here are high enough that no version reaches chemical accuracy (0.0016 Hartree) without error mitigation.

## Background

The idea of rewriting circuits at the gate level to suit the hardware is motivated by the compilation work in [Deep Optimization of Quantum Programs](https://arxiv.org/abs/2309.05157) (Campbell et al., 2023). This project is a small, from-scratch illustration of the same general idea and does not reproduce that paper's methods or results.

## Files

| File | What it does |
|---|---|
| `h2_setup.py` | H2 Hamiltonian, exact energy |
| `circuits.py` | Circuit builder and the optimization pass |
| `run_experiment.py` | VQE angle, noise sweep, plot |
| `tests/test_circuits.py` | Correctness tests |
