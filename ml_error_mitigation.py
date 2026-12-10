"""
ml_error_mitigation.py

A small machine learning step, in the style of the CHEM 542 regression homework
(scikit-learn, polynomial features, train/test split, error metrics).

Question: can a regression model learn to undo the noise?

Data. For H2 at several bond lengths and several noise levels, simulate the
optimized circuit with depolarizing noise and record the noisy energy.
Target. The error, noisy energy minus exact (full CI) energy.
Features. Bond length, noise level, and the noisy energy.

We train on some bond lengths and test on bond lengths the model never saw,
then compare against the standard baseline, zero-noise extrapolation:
fit noisy energy versus noise level at one geometry and extrapolate to zero.

Zero-noise extrapolation needs runs at several noise levels for every new
geometry. The learned model only needs a single noisy run at a known noise
level once it is trained, which is the appeal.

Run it with:   python ml_error_mitigation.py
"""

import numpy as np
import cirq
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_absolute_error

from h2_setup import get_h2, hamiltonian_matrix
from circuits import get_excitation_terms, optimize
from run_experiment import find_best_theta, noisy_energy

BOND_LENGTHS = np.round(np.linspace(0.5, 1.5, 11), 3)
TEST_BONDS = {0.6, 0.9, 1.2}            # never seen in training
NOISE_LEVELS = np.array([0.0005, 0.001, 0.002, 0.003, 0.004])


def collect_data():
    """Rows of (bond length, p, noisy energy, exact energy)."""
    qubits = cirq.LineQubit.range(4)
    terms = get_excitation_terms()
    rows = []
    for r in BOND_LENGTHS:
        h_qubit, exact = get_h2(float(r))
        h_matrix = hamiltonian_matrix(h_qubit)
        theta, _ = find_best_theta(terms, qubits, h_matrix)
        circuit = optimize(theta, terms, qubits)
        for p in NOISE_LEVELS:
            rows.append((r, p, noisy_energy(circuit, p, qubits, h_matrix), exact))
    return np.array(rows)


def zero_noise_extrapolation(p_values, energies):
    """Fit a line, noisy energy vs p, and read off the value at p = 0."""
    slope, intercept = np.polyfit(p_values, energies, 1)
    return intercept


def main():
    data = collect_data()
    r, p, noisy, exact = data.T
    is_test = np.isin(np.round(r, 3), list(TEST_BONDS))

    features = np.column_stack([r, p, noisy])
    target = noisy - exact                      # the error we want to remove

    model = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1e-6))
    model.fit(features[~is_test], target[~is_test])
    predicted_error = model.predict(features[is_test])

    # corrected energy = noisy energy - predicted error
    ml_energy = noisy[is_test] - predicted_error
    raw_mae = mean_absolute_error(exact[is_test], noisy[is_test])
    ml_mae = mean_absolute_error(exact[is_test], ml_energy)

    # zero-noise extrapolation at each test geometry (uses all 5 noise levels)
    zne_pred, zne_true = [], []
    for bond in sorted(TEST_BONDS):
        mask = np.round(r, 3) == bond
        zne_pred.append(zero_noise_extrapolation(p[mask], noisy[mask]))
        zne_true.append(exact[mask][0])
    zne_mae = mean_absolute_error(zne_true, zne_pred)

    print(f"Trained on {np.sum(~is_test)} points, tested on {np.sum(is_test)} points "
          f"at bond lengths {sorted(TEST_BONDS)} Angstrom (never seen in training)\n")
    print("Mean absolute energy error on the test geometries (Hartree)")
    print(f"  raw noisy energy            {raw_mae:.5f}")
    print(f"  zero-noise extrapolation    {zne_mae:.5f}   (needs 5 noise levels per geometry)")
    print(f"  learned correction (ML)     {ml_mae:.5f}   (needs 1 noisy run per geometry)")
    print(f"\nChemical accuracy is 0.0016 Hartree.")


if __name__ == "__main__":
    main()
