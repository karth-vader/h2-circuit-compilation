"""
h2_setup.py

Step 1 of the project: turn the H2 molecule into something a quantum
computer can work with.

We use PySCF (through OpenFermion) to get the electronic Hamiltonian,
then the Jordan-Wigner mapping to write it as a sum of Pauli strings
acting on 4 qubits (one qubit per spin orbital).
"""

import numpy as np
from openfermion import MolecularData, jordan_wigner, get_fermion_operator
from openfermion import get_sparse_operator
from openfermionpyscf import run_pyscf


def get_h2(bond_length=0.74):
    """Return the qubit Hamiltonian of H2 and the exact (FCI) energy.

    bond_length is in Angstrom. 0.74 is the equilibrium distance.
    Energies are in Hartree.
    """
    geometry = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, bond_length))]
    molecule = MolecularData(geometry, "sto-3g", multiplicity=1, charge=0)
    molecule = run_pyscf(molecule, run_scf=True, run_fci=True)

    # molecular Hamiltonian -> fermion operator -> qubit operator
    fermion_hamiltonian = get_fermion_operator(molecule.get_molecular_hamiltonian())
    qubit_hamiltonian = jordan_wigner(fermion_hamiltonian)

    return qubit_hamiltonian, molecule.fci_energy


def hamiltonian_matrix(qubit_hamiltonian, n_qubits=4):
    """The Hamiltonian as a plain 16 x 16 numpy matrix.

    With only 4 qubits this is tiny, so we can just use the matrix to
    compute energies directly.
    """
    sparse = get_sparse_operator(qubit_hamiltonian, n_qubits=n_qubits)
    return sparse.toarray()


def exact_ground_energy_two_electrons(h_matrix):
    """Lowest energy of the matrix, looking only at states with 2 electrons.

    The 4-qubit space also contains states with 0, 1, 3 or 4 electrons.
    H2 has 2 electrons, so we only keep basis states with two 1s.
    This should match the FCI energy from PySCF (we check that in the tests).
    """
    keep = []
    for state in range(16):
        number_of_ones = bin(state).count("1")
        if number_of_ones == 2:
            keep.append(state)

    small_matrix = h_matrix[np.ix_(keep, keep)]
    energies = np.linalg.eigvalsh(small_matrix)
    return energies[0]
