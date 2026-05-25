"""Tests for qsim.gates."""

import numpy as np
import pytest

from qsim.gates import H, X, Z, apply_cnot, apply_single, cnot_matrix, full_single_qubit_matrix
from qsim.statevector import StateVector


def test_h_on_zero_produces_plus():
    state = StateVector(1)
    apply_single(state, "H", 0)
    expected = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128)
    np.testing.assert_allclose(state.amplitudes, expected, atol=1e-10)


def test_x_flips_zero_to_one():
    state = StateVector(1)
    apply_single(state, "X", 0)
    np.testing.assert_allclose(state.amplitudes, [0, 1], atol=1e-10)


def test_z_applies_phase_flip_on_one():
    state = StateVector.from_array([0, 1], num_qubits=1)
    apply_single(state, "Z", 0)
    np.testing.assert_allclose(state.amplitudes, [0, -1], atol=1e-10)


def test_cnot_flips_target_when_control_is_one():
    state = StateVector.from_array([0, 0, 0, 1], num_qubits=2)
    apply_cnot(state, 0, 1)
    np.testing.assert_allclose(state.amplitudes, [0, 0, 1, 0], atol=1e-10)


def test_cnot_leaves_state_unchanged_when_control_is_zero():
    state = StateVector.from_array([0, 1, 0, 0], num_qubits=2)
    apply_cnot(state, 0, 1)
    np.testing.assert_allclose(state.amplitudes, [0, 1, 0, 0], atol=1e-10)


def test_full_single_qubit_matrix_is_unitary():
    matrix = full_single_qubit_matrix(H, target=0, num_qubits=2)
    product = matrix @ matrix.conj().T
    np.testing.assert_allclose(product, np.eye(4), atol=1e-10)


def test_cnot_matrix_is_unitary():
    matrix = cnot_matrix(0, 1, 2)
    product = matrix @ matrix.conj().T
    np.testing.assert_allclose(product, np.eye(4), atol=1e-10)


def test_unknown_gate_raises():
    state = StateVector(1)
    with pytest.raises(ValueError, match="unknown single-qubit gate"):
        apply_single(state, "Y", 0)


def test_invalid_qubit_index_raises():
    with pytest.raises(ValueError, match="out of range"):
        full_single_qubit_matrix(X, target=2, num_qubits=2)
