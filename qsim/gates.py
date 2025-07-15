"""Single- and two-qubit gate definitions and application helpers."""

from __future__ import annotations

import numpy as np

from qsim.statevector import StateVector

I = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)

SINGLE_QUBIT_GATES: dict[str, np.ndarray] = {
    "H": H,
    "X": X,
    "Z": Z,
    "h": H,
    "x": X,
    "z": Z,
}


def _validate_qubit(index: int, num_qubits: int, label: str) -> None:
    if not 0 <= index < num_qubits:
        raise ValueError(f"{label} qubit {index} out of range for {num_qubits} qubits")


def full_single_qubit_matrix(gate: np.ndarray, target: int, num_qubits: int) -> np.ndarray:
    """Build the full ``2**n`` operator for a single-qubit gate (little-endian)."""
    _validate_qubit(target, num_qubits, "target")
    ops = []
    for q in range(num_qubits):
        ops.append(gate if q == target else I)
    result = ops[0]
    for op in ops[1:]:
        result = np.kron(result, op)
    return result


def _qubit_bit(basis: int, qubit: int, num_qubits: int) -> int:
    """Return computational bit for qubit index (0 = leftmost / MSB in |q0 q1 ...>)."""
    return (basis >> (num_qubits - 1 - qubit)) & 1


def _flip_mask(qubit: int, num_qubits: int) -> int:
    return 1 << (num_qubits - 1 - qubit)


def cnot_matrix(control: int, target: int, num_qubits: int) -> np.ndarray:
    """Build a CNOT matrix with the given control and target indices."""
    _validate_qubit(control, num_qubits, "control")
    _validate_qubit(target, num_qubits, "target")
    if control == target:
        raise ValueError("control and target must differ")

    dim = 2**num_qubits
    matrix = np.eye(dim, dtype=np.complex128)
    for basis in range(dim):
        if _qubit_bit(basis, control, num_qubits) == 1:
            flipped = basis ^ _flip_mask(target, num_qubits)
            matrix[flipped, basis] = 1.0
            matrix[basis, basis] = 0.0
    return matrix


def apply_single(state: StateVector, gate_name: str, target: int) -> None:
    """Apply a named single-qubit gate to ``target``."""
    key = gate_name if gate_name in SINGLE_QUBIT_GATES else gate_name.upper()
    if key not in SINGLE_QUBIT_GATES:
        raise ValueError(f"unknown single-qubit gate: {gate_name}")
    matrix = full_single_qubit_matrix(SINGLE_QUBIT_GATES[key], target, state.num_qubits)
    state.apply_unitary(matrix)


def apply_cnot(state: StateVector, control: int, target: int) -> None:
    """Apply CNOT with ``control`` and ``target`` qubits."""
    matrix = cnot_matrix(control, target, state.num_qubits)
    state.apply_unitary(matrix)


def apply_gate(state: StateVector, gate_name: str, qubits: list[int]) -> None:
    """Dispatch a gate by name and qubit list."""
    name = gate_name.upper()
    if name == "CNOT":
        if len(qubits) != 2:
            raise ValueError("CNOT requires exactly two qubits [control, target]")
        apply_cnot(state, qubits[0], qubits[1])
        return
    if len(qubits) != 1:
        raise ValueError(f"{gate_name} requires exactly one qubit")
    apply_single(state, name, qubits[0])
