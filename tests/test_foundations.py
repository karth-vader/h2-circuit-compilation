import numpy as np
from qm_foundations import (SX, SY, SZ, commutator, all_commute,
                            pauli_string_matrix, box_ground_energy)
from circuits import get_excitation_terms


def test_spin_commutators():
    assert np.allclose(commutator(SX, SY), 2j * SZ)
    assert np.allclose(commutator(SY, SZ), 2j * np.array([[0, 1], [1, 0]]))


def test_excitation_terms_all_commute():
    """This is why the optimization pass may reorder the 8 terms."""
    terms = get_excitation_terms()
    matrices = [pauli_string_matrix(ps) for ps, _ in terms]
    assert len(matrices) == 8
    assert all_commute(matrices)


def test_box_energy_decreases_with_basis_size():
    energies = [box_ground_energy(k) for k in (1, 2, 4, 8, 16)]
    assert all(b <= a + 1e-12 for a, b in zip(energies, energies[1:]))
