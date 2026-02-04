"""Numpy-based statevector representation for n-qubit systems."""

from __future__ import annotations

import numpy as np


class StateVector:
    """Complex statevector for ``n`` qubits in computational basis."""

    def __init__(self, num_qubits: int) -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be at least 1")
        self.num_qubits = num_qubits
        dim = 2**num_qubits
        self._state = np.zeros(dim, dtype=np.complex128)
        self._state[0] = 1.0

    @classmethod
    def from_array(cls, state: np.ndarray, num_qubits: int) -> StateVector:
        """Create a statevector from an existing amplitude array."""
        expected = 2**num_qubits
        arr = np.asarray(state, dtype=np.complex128).reshape(-1)
        if arr.shape[0] != expected:
            raise ValueError(f"expected {expected} amplitudes, got {arr.shape[0]}")
        norm = np.linalg.norm(arr)
        if norm == 0:
            raise ValueError("statevector cannot be zero")
        obj = cls.__new__(cls)
        obj.num_qubits = num_qubits
        obj._state = arr / norm
        return obj

    @property
    def amplitudes(self) -> np.ndarray:
        return self._state.copy()

    def apply_unitary(self, matrix: np.ndarray) -> None:
        """Apply a ``2**n x 2**n`` unitary in place."""
        dim = 2**self.num_qubits
        mat = np.asarray(matrix, dtype=np.complex128)
        if mat.shape != (dim, dim):
            raise ValueError(f"expected unitary shape ({dim}, {dim}), got {mat.shape}")
        self._state = mat @ self._state

    def probabilities(self) -> np.ndarray:
        """Return measurement probabilities for each computational basis state."""
        return np.abs(self._state) ** 2

    def prob_bitstring(self, bitstring: str) -> float:
        """Probability of measuring a little-endian bitstring (q0 is rightmost)."""
        if len(bitstring) != self.num_qubits:
            raise ValueError(
                f"bitstring length {len(bitstring)} != num_qubits {self.num_qubits}"
            )
        index = int(bitstring[::-1], 2)
        return float(np.abs(self._state[index]) ** 2)

    def sample(self, shots: int, rng: np.random.Generator | None = None) -> dict[str, int]:
        """Sample computational-basis outcomes."""
        if shots < 1:
            raise ValueError("shots must be at least 1")
        gen = rng if rng is not None else np.random.default_rng()
        indices = gen.choice(
            2**self.num_qubits,
            size=shots,
            p=self.probabilities(),
        )
        counts: dict[str, int] = {}
        width = self.num_qubits
        for idx in indices:
            bits = format(int(idx), f"0{width}b")[::-1]
            counts[bits] = counts.get(bits, 0) + 1
        return counts

    def fidelity(self, other: StateVector) -> float:
        """Squared overlap |<psi|phi>|^2 with another statevector."""
        if self.num_qubits != other.num_qubits:
            raise ValueError("statevectors must have the same number of qubits")
        overlap = np.vdot(other._state, self._state)
        return float(np.abs(overlap) ** 2)
