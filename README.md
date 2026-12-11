# Cutting two-qubit gates in an H2 quantum circuit

This project finds the ground-state energy of the hydrogen molecule (H2) with a quantum circuit, then tries to make that circuit cheaper to run. The expensive part of a quantum circuit is the two-qubit gates, because they are the noisiest. I wrote a short pass that removes the ones that cancel out, checked that the circuit still does exactly the same thing, and then simulated noise to see how much closer the energy gets to the exact answer.

Everything is plain Python (Cirq, OpenFermion, PySCF, NumPy, scikit-learn) and runs on a laptop in a few minutes.

![Energy error under noise](results.png)

## Where this came from

I built this in December 2026, at the end of autumn quarter, after taking two graduate courses: CHEM 550 (Quantum Mechanics) and CHEM 542 (Machine Learning for Materials Science). A lot of what I wrote in Python for those classes turned out to apply directly to a quantum chemistry circuit, so I put it together here.

**From CHEM 550** (`qm_foundations.py`)
- Building operators as matrices. The spin-1/2 (Pauli) matrices I built from the alpha and beta spin vectors are exactly what the H2 Hamiltonian is written in.
- Commutators. The 8 terms in the circuit all commute with each other, which I check with the same commutator code. That is the reason my pass is allowed to reorder them.
- Expectation values. The energy is just <psi|H|psi>.
- The variational principle. When you build a Hamiltonian matrix in a bigger and bigger basis, the lowest energy only goes down toward the true answer and never below it. That is what makes "tune the circuit until the energy is lowest" a valid strategy, and the tests check that the circuit's energy never goes below the exact value.

**From CHEM 542** (`ml_error_mitigation.py`)
- Fitting a regression model with scikit-learn, splitting into train and test sets, and scoring with mean absolute error. Here I use it to try to correct the noisy energies.
- Comparing a model against a non-ML baseline instead of just reporting its score.

## The short version of the results

- The original circuit has 48 two-qubit gates. My pass gets it to 40.
- If I then hand it to Cirq's built-in optimizer for CZ gates (the two-qubit gate Infleqtion's hardware uses), it gets to 34. Cirq's optimizer on its own only gets to 46.
- With simulated noise, the energy error drops about 14% with my pass, and about 20% with my pass plus Cirq's.
- Every version is tested to make sure it is the same circuit as the original.
- These are modest gains on a tiny molecule, and the limitations section says why.

## How it works

**The molecule.** PySCF and OpenFermion turn H2 into a Hamiltonian on 4 qubits (one qubit per spin orbital). The exact answer at 0.74 Angstrom is -1.137284 Hartree. I get it by building the Hamiltonian as a matrix and taking its lowest eigenvalue, which is the same thing we did in CHEM 550, just for a molecule.

**The circuit.** VQE (variational quantum eigensolver) uses a circuit with an adjustable angle, theta. Each theta gives a different trial state, and you pick the theta with the lowest energy. For H2 one angle is enough to reach the exact answer. The circuit is made of 8 blocks, one per term. Each block uses a "ladder" of CNOT gates (6 per block), so the whole thing has 8 x 6 = 48.

**My pass.** Two steps, both in `circuits.py`:
1. Sort the 8 blocks. Since they commute, the order doesn't change the result, but sorting puts similar blocks next to each other.
2. Delete gates that undo each other, like two Hadamards in a row or the same CNOT twice, as long as nothing else touches those qubits in between.

Deleting alone removes no CNOTs, because in the original order the blocks get in each other's way. Sorting first is what lines them up. I also tried all 40,320 possible orders, and 40 is the best this method can do, so simple sorting is already as good as it gets here.

**Two extra things I tried, based on Infleqtion's papers:**
- A tree-shaped ladder. A CNOT ladder just adds up bits, and the order of adding doesn't matter. So instead of a chain (0 to 1, 1 to 2, 2 to 3), I can do 0 to 1 and 2 to 3 at the same time, then combine. Same number of gates, but the circuit is shallower (32 steps instead of 48).
- Compiling to CZ gates with Cirq's optimizer, to see what the count looks like in the hardware's own gate.

## Results

| Version | Two-qubit gates | Two-qubit depth |
|---|---|---|
| Original | 48 CNOT | 48 |
| My pass (sort + cancel) | 40 CNOT | 40 |
| Tree ladder + my pass | 40 CNOT | 32 |
| Cirq's CZ optimizer only | 46 CZ | 46 |
| My pass, then Cirq's CZ optimizer | 34 CZ | 34 |

Energy error (Hartree) with noise after every gate:

| Two-qubit error rate | Original | Cirq only | My pass | My pass + Cirq |
|---|---|---|---|---|
| 0.0005 | 0.0249 | 0.0257 | 0.0213 | 0.0199 |
| 0.0010 | 0.0492 | 0.0508 | 0.0421 | 0.0394 |
| 0.0020 | 0.0960 | 0.0990 | 0.0824 | 0.0773 |
| 0.0040 | 0.1828 | 0.1881 | 0.1584 | 0.1490 |

Cirq's optimizer on its own actually does slightly worse, because it adds single-qubit gates when it rebuilds the circuit. After my pass has cleaned things up, it helps.

**ML correction.** I trained a small regression model on noisy energies at different bond lengths and tested it on three bond lengths it never saw. Its error was 0.0008 Hartree, versus 0.0025 for zero-noise extrapolation (the usual non-ML method), and it needs one noisy run instead of five. This is a small test (55 data points, one molecule, smooth simulated noise, and the test points are inside the training range), so I wouldn't read much into it beyond "the idea works here."

## How I checked it

The point is fewer gates without changing what the circuit does, so most of the tests (`tests/`) are about that:
- the optimized circuit has the same unitary (matrix) as the original, at 15 different angles
- the gate-deleting step doesn't change random circuits either
- each block matches the matrix I calculate by hand with NumPy
- the matrix energy matches PySCF's exact answer
- the circuit reaches the exact energy and never goes below it

The tests run automatically on GitHub every time I push.

One bug I found along the way: two different angles give the same noiseless energy but behave differently with noise, and the code was picking between them based on rounding. My results changed depending on the computer. I limited the angle search so it always picks the same one, and added a test for it.

## Limitations

- Only H2, at one bond length, in a minimal basis. LiH would be the next step.
- The noise model is simple (random errors after every gate). It doesn't include idle errors, so the tree ladder's shallower depth doesn't show up in the energy.
- Cirq's optimizer is a stand-in, not Infleqtion's actual compiler (Superstaq).
- The angle is chosen without noise and then reused with noise.
- 34 gates is still far from the best hand-built circuits for this kind of term, so there's a lot of room left.
- No version reaches chemical accuracy at these noise levels.

## Next things I'd try

- LiH
- adding idle noise so circuit depth matters
- a small neural network for the error correction, from CHEM 542
- choosing the angle with noise turned on

## Running it yourself

You need Python 3.11 (newer versions can't install PySCF from a ready-made package yet). From a fresh copy:

```
git clone https://github.com/karth-vader/h2-circuit-compilation
cd h2-circuit-compilation
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Then run:

| Command | Time | What you get |
|---|---|---|
| `pytest` | ~10 s | 83 tests, all should pass |
| `python run_experiment.py` | ~1.5 min | prints the gate-count table and the noise table, and saves `results.png` (the plot at the top) and `results.csv` (the raw numbers) |
| `python ml_error_mitigation.py` | ~1 min | prints the ML correction vs zero-noise extrapolation errors |
| `python qm_foundations.py` | ~1 s | prints the commutator check and the basis-size convergence table |

The library versions are pinned in `requirements.txt`, so you should get the same numbers as this README. I checked this by cloning the repo into a clean environment and running everything from scratch.

## Papers I read

- [Superstaq: Deep Optimization of Quantum Programs](https://arxiv.org/abs/2309.05157) (Campbell et al., 2023). The main idea I took is that breaking a circuit down to the hardware's own gates shows cancellations you'd otherwise miss, and that on Infleqtion's neutral-atom machine the native two-qubit gate is CZ. That's why I count CZs.
- [Demonstration of a Logical Architecture Uniting Motion and In-Place Entanglement](https://arxiv.org/abs/2509.13247) (Rines et al., 2025). They point out that a CNOT ladder only adds up bits, so it can be rearranged. My tree ladder is a much simpler version of that idea.

This is a small project built around those ideas, not a reproduction of either paper.

## Files

| File | What it does |
|---|---|
| `h2_setup.py` | builds the H2 Hamiltonian and the exact energy |
| `circuits.py` | builds the circuit, my pass, the tree ladder, CZ compiling |
| `run_experiment.py` | finds the best angle, counts gates, runs the noise sweep, makes the plot |
| `qm_foundations.py` | spin matrices, commutators, variational convergence (CHEM 550) |
| `ml_error_mitigation.py` | the ML correction vs zero-noise extrapolation (CHEM 542) |
| `tests/` | the checks |
