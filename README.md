# Cutting two-qubit gates in an H2 quantum circuit

This project finds the ground-state energy of the hydrogen molecule (H2) with a quantum circuit, then tries to make that circuit cheaper to run. The expensive part of a quantum circuit is the two-qubit gates, because they are the noisiest. I wrote a short pass that removes the ones that cancel out, checked that the circuit still does exactly the same thing, and then simulated noise to see how much closer the energy gets to the exact answer.

Everything is plain Python (Cirq, OpenFermion, PySCF, NumPy, scikit-learn) and runs on a laptop in a few minutes.

![Energy error under noise](results.png)

## Where this came from

I built this in December 2026, at the end of autumn quarter, after taking two graduate courses: CHEM 550 (Quantum Mechanics) and CHEM 541 (Machine Learning for Materials Science). A lot of what I wrote in Python for those classes turned out to apply directly to a quantum chemistry circuit, so I put it together here.

**From CHEM 550** (`qm_foundations.py`)
- Building operators as matrices. The spin-1/2 (Pauli) matrices I built from the alpha and beta spin vectors are exactly what the H2 Hamiltonian is written in.
- Commutators. The 8 terms in the circuit all commute with each other, which I check with the same commutator code. That is the reason my pass is allowed to reorder them.
- Expectation values. The energy is just <psi|H|psi>.
- The variational principle. When you build a Hamiltonian matrix in a bigger and bigger basis, the lowest energy only goes down toward the true answer and never below it. That is what makes "tune the circuit until the energy is lowest" a valid strategy, and the tests check that the circuit's energy never goes below the exact value.

**From CHEM 541** (`ml_error_mitigation.py`)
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

### Charging for idle time, and what it did to the ranking

The table above charges for gates and nothing else. That has a hole in it: a qubit that is waiting is treated as safe, so depth is free. The tree ladder was built to cut depth (40 to 32) at the same gate count, and the gate-only model gives it no credit for that. Under gate errors alone the tree scores about 4% worse than `sort + cancel` (0.0861 against 0.0824 Hartree at p = 0.002), because errors spread through the two layouts differently. An earlier version of this README said the two were identical by construction. I had never computed it, and it was wrong.

So I rewrote the noise model to walk the circuit moment by moment instead of gate by gate, and to charge each qubit for the time it spends doing nothing. The three quantities it now takes are the ones a real machine's calibration report keeps track of: T1, T2 and readout fidelity. An idle qubit gets amplitude damping with probability 1 - exp(-t/T1) and phase damping with 1 - exp(-t/T2) in every moment it sits out, and every qubit gets a bit flip of 1 - (readout fidelity) before the energy is taken. I took that list of quantities from [Conductor Quantum's write-up of automating calibration at LBNL](https://www.conductorquantum.com/blog/conductor-automates-calibration-of), which describes the morning report their software produces: "coherence, crosstalk, readout fidelity, and gate fidelity across the QPU". The values below are plausible round numbers I picked, not theirs and not any machine's.

Energy error (Hartree) with t/T1 = t/T2 = 0.002 and readout fidelity 0.99:

| Version | 2q gates | 2q depth | Moments | Idle slots | p = 0.0005 | p = 0.0020 | p = 0.0040 |
|---|---|---|---|---|---|---|---|
| Original | 48 | 48 | 73 | 122 | 0.1670 | 0.2273 | 0.3008 |
| My pass (sort + cancel) | 40 | 40 | 65 | 130 | 0.1759 | 0.2270 | 0.2905 |
| Tree ladder + my pass | 40 | 32 | 57 | 98 | 0.1548 | 0.2099 | 0.2784 |
| Tree ladder + best order | 36 | 32 | 57 | 110 | 0.1756 | 0.2244 | 0.2853 |
| My pass, then Cirq's CZ optimizer | 34 | 34 | 69 | 148 | 0.1802 | 0.2279 | 0.2874 |

**Correction, December 2026.** This table counts every moment as equally long. Single-qubit gates are usually several times faster than two-qubit ones, and once that is allowed for, the first finding below goes away. See [Which of this survives](#which-of-this-survives).

**In this table my pass is worse than doing nothing, at low gate error.** "Idle slots" counts how many times some qubit sits out a moment. Cancelling gates took the circuit from 122 gates to 90, but only from 73 moments to 65, so the freed-up qubit time became waiting instead of disappearing: idle slots went *up*, from 122 to 130. Charging for that is enough to cancel out the benefit of removing 8 two-qubit gates. The version with the fewest two-qubit gates, my pass followed by Cirq's optimizer at 34, has the most idle slots of all at 148, and comes last at the two lower gate errors shown. Gate count and idle exposure are two different things to minimise, and this project had only ever measured the first.

**The tree ladder has the fewest idle slots**, 98, along with 40 gates and 57 moments, and in this table it beats my pass at every noise level, by 0.012 to 0.023 Hartree.

### Which of this survives

`idle_sensitivity.py` repeats the comparison over 12 combinations of idle cost (t/T from 0.0005 to 0.004) and gate error (0.0005 to 0.004), for three lengths of a moment that holds only single-qubit gates.

| Length of a single-qubit moment | Settings where my pass is worse than the original | Tree ladder is best | My pass + Cirq is best |
|---|---|---|---|
| same as a two-qubit one | 5 of 12 | 9 of 12 | 3 of 12 |
| one fifth | 0 of 12 | 7 of 12 | 5 of 12 |
| one tenth | 0 of 12 | 7 of 12 | 5 of 12 |

- **"My pass is worse than doing nothing" does not survive.** My pass has more idle slots in total (130 against 122), but fewer during the slow two-qubit moments (69 against 73), and those are the ones that cost time.
- **Which circuit is best changes with the settings.** But this table compares CNOT circuits with one CZ circuit, and leaves out the tree ladder compiled to CZ, so it cannot say which is best. The next section can.

### Every version compiled the same way

`compiled_comparison.py` puts all four versions through Cirq's CZ optimizer, moves every gate as early as it can go, and charges each qubit for all of its waiting. It then varies the three things I had picked by hand: the idle cost, the length of a single-qubit gate (a tenth or a fifth of a two-qubit one), and how noisy single-qubit gates are (0.1, 0.2, 0.3 or 1.0 of the two-qubit error).

| Version, compiled to CZ | CZ gates | Two-qubit depth | Waits during two-qubit moments | Best in |
|---|---|---|---|---|
| Original | 46 | 46 | 80 | 0 of 96 |
| My pass | 34 | 34 | 64 | 56 of 96 |
| Tree ladder + my pass | 36 | 30 | 37 | 40 of 96 |
| Tree ladder + best order | 34 | 31 | 47 | 0 of 96 |

- **With gate errors only, the 34-gate version of my pass always wins.** Once waiting is charged, a version with two more gates and about a quarter less waiting time (26% to 28%) wins whenever waiting is costly enough compared with gate errors.
- **The switch happens at every single-qubit error I tried**, but not at the same place. The 36-gate version wins 14 of 24 settings when single-qubit gates are ten times cleaner than two-qubit ones, and 4 of 24 when they are equally noisy, because it has more single-qubit gates.
- **Two circuits with 34 gates are not equal either.** Gate count alone does not settle which circuit to run.
- **It depends on T2 as well.** The table sets T2 equal to T1. In a smaller sweep of 12 settings each, with single-qubit gates a tenth as long and a tenth as noisy, the 36-gate version wins 11 at T2 = 0.5 T1, 7 at T2 = T1, 3 at T2 = 1.5 T1 and none at the limit of T2 = 2 T1, where idle qubits lose energy but have no extra dephasing.
- **"Best" means best of these four.** I did not search for the best circuit, and other term orders can beat them.
- The counts depend on which settings are in the grid, so they are not odds of anything. What they show is that both answers occur.

None of this overturns the gate-count table, which is a statement about gates and is still right. It means the energy numbers answer a narrower question than I thought they did.

To check the rewrite did not change the old behaviour, with idle and readout error switched off it has to reproduce the gate-only numbers. It does: in double precision the two models agree to 7e-16, machine epsilon. `results.csv` is unchanged for the baseline and `sort + cancel` columns and moves by at most 1.3e-6 for the two Cirq columns, which is float32 rounding in the simulator, since repacking the circuit into moments changes the order the floating-point operations happen in.

**ML correction.** I trained a small regression model on noisy energies at different bond lengths and tested it on three bond lengths it never saw. Its error was 0.0008 Hartree, versus 0.0025 for zero-noise extrapolation (the usual non-ML method), and it needs one noisy run instead of five. This is a small test (55 data points, one molecule, smooth simulated noise, and the test points are inside the training range), so I wouldn't read much into it beyond "the idea works here."

## How I checked it

The point is fewer gates without changing what the circuit does, so most of the tests (`tests/`) are about that:
- the optimized circuit has the same unitary (matrix) as the original, at 15 different angles
- the gate-deleting step doesn't change random circuits either
- each block matches the matrix I calculate by hand with NumPy
- the matrix energy matches PySCF's exact answer
- the circuit reaches the exact energy and never goes below it
- the noise model reduces to the old gate-only one when T1 and T2 are infinite and readout fidelity is 1
- an idle qubit in a superposition loses something, and an idle moment costs nothing under the gate-only model and something once idling is charged
- two circuits with the same number of two-qubit gates do not have to score the same

The tests run automatically on GitHub every time I push.

One bug I found along the way: two different angles give the same noiseless energy but behave differently with noise, and the code was picking between them based on rounding. My results changed depending on the computer. I limited the angle search so it always picks the same one, and added a test for it.

## What went wrong

Three, in the order I found them, because each one changed a number I had already written down.

**A result that depended on rounding.** Two different angles give the same noiseless energy and behave
differently under noise, and the search was picking between them on floating-point luck, so my results
changed depending on which computer ran them. That one is described above and has a test now.

**A claim I never computed.** An earlier version of this README said the tree ladder and `sort + cancel`
were identical by construction, since they have the same gate count. They are not, and I had not
checked. Under gate errors alone the tree is about 4% worse, because errors propagate differently
through the two layouts. I had reasoned it out and written it as though I had measured it.

**A noise model that made my own pass look good.** Charging only for gates means a waiting qubit is
treated as safe, so depth is free. That is the model under which cutting 8 two-qubit gates is an
unambiguous win. Once idle time is charged through T1 and T2, cancelling gates turns freed-up qubit
time into waiting instead of removing it, idle slots go up from 122 to 130, and at low gate error my
pass is worse than doing nothing. The version with the fewest two-qubit gates has the most idle
exposure of all.

Then a fourth thing, which is why `### Which of this survives` exists: that last conclusion turned out
to need one-qubit moments to take as long as two-qubit ones, which on real hardware they do not. Vary
that one assumption and the conclusion moves. Exact reproduction would never have caught it, because
the code was doing exactly what I told it to.

The thread through all four is that the project kept measuring the quantity it was built to improve.
Gate count was the thing I had a pass for, so gate count was what the noise model charged for.

## What I think comes out of this

The useful part is not the 48 to 34. It is that gate count and idle exposure are two different things
to minimise, and a compiler pass that is told to reduce one can increase the other without anything in
the output complaining. On a machine where idling is cheap relative to gates, cutting gates is right.
On one where it is not, the shallower circuit with more gates wins, and my results show both depending
on which numbers you put in. I would rather a compiler reported both than picked for me.

Where I would take it: the same measurement on a molecule big enough that the orderings are not
exhaustively searchable, which is where a real pass has to make a choice. For H2 I tried all 40,320
orderings and confirmed 40 is the best this method reaches, so there is nothing left to be clever
about here.

What this is not, and I want to be direct about it: there is no hardcore quantum chemistry on my
resume, and nothing here ran on hardware. This is a laptop density-matrix simulation of four qubits
with coherence times I picked. It is real work on a real question, and it is a small one.

## Limitations

- Only H2, at one bond length, in a minimal basis. LiH would be the next step.
- This is a density matrix simulation of 4 qubits on a laptop. I have no device access, so nothing here is a hardware result, including the run that uses T1, T2 and readout fidelity as knobs.
- The main idle table assumes every moment takes the same time, which changes one conclusion (see above). T1 and T2 are the same for every qubit here, and on a real machine they are not.
- The t/T1, t/T2 and readout fidelity values are plausible round numbers I chose, not measurements. The error curve shows how the versions compare under that model, not what any machine would give.
- Crosstalk and ZZ coupling are left out. A 4-qubit toy with no device topology has nothing honest to say about them.
- Cirq's optimizer is a stand-in, not Infleqtion's actual compiler (Superstaq).
- The angle is chosen without noise and then reused with noise.
- 34 gates is still far from the best hand-built circuits for this kind of term, so there's a lot of room left.
- No version reaches chemical accuracy at these noise levels.

## Next things I'd try

- LiH
- a different T1 and T2 for each qubit
- a small neural network for the error correction, from CHEM 541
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
| `pytest` | ~10 s | 89 tests, all should pass |
| `python run_experiment.py` | ~1.5 min | prints the gate-count table and the noise table, and saves `results.png` (the plot at the top) and `results.csv` (the raw numbers) |
| `python compiled_comparison.py` | ~1.5 min | compares all versions compiled to CZ, and saves `results_compiled.csv` and `results_compiled_t2.csv` |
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
| `idle_sensitivity.py` | checks which idle-time conclusions survive other noise settings and gate times |
| `compiled_comparison.py` | compares all versions compiled to CZ, over 96 noise settings |
| `qm_foundations.py` | spin matrices, commutators, variational convergence (CHEM 550) |
| `ml_error_mitigation.py` | the ML correction vs zero-noise extrapolation (CHEM 541) |
| `tests/` | the checks |
