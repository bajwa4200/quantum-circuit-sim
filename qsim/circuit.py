"""Declarative quantum circuit builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qsim.gates import apply_gate
from qsim.statevector import StateVector


@dataclass(frozen=True)
class GateOp:
    name: str
    qubits: tuple[int, ...]


class Circuit:
    """Build and run a gate sequence on a statevector backend."""

    def __init__(self, num_qubits: int) -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be at least 1")
        self.num_qubits = num_qubits
        self._ops: list[GateOp] = []

    def h(self, target: int) -> Circuit:
        return self.add("H", target)

    def x(self, target: int) -> Circuit:
        return self.add("X", target)

    def z(self, target: int) -> Circuit:
        return self.add("Z", target)

    def cnot(self, control: int, target: int) -> Circuit:
        return self.add("CNOT", control, target)

    def add(self, name: str, *qubits: int) -> Circuit:
        if not qubits:
            raise ValueError("at least one qubit index is required")
        for q in qubits:
            if not 0 <= q < self.num_qubits:
                raise ValueError(f"qubit {q} out of range for {self.num_qubits} qubits")
        self._ops.append(GateOp(name=name.upper(), qubits=tuple(qubits)))
        return self

    @property
    def operations(self) -> tuple[GateOp, ...]:
        return tuple(self._ops)

    def depth(self) -> int:
        """Return the number of gate layers (sequential depth)."""
        return len(self._ops)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": self.num_qubits,
            "gates": [{"name": op.name, "qubits": list(op.qubits)} for op in self._ops],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Circuit:
        num_qubits = data.get("num_qubits")
        if num_qubits is None:
            raise ValueError("missing required field: num_qubits")
        circuit = cls(int(num_qubits))
        for entry in data.get("gates", []):
            name = entry.get("name")
            qubits = entry.get("qubits")
            if name is None or qubits is None:
                raise ValueError("each gate requires 'name' and 'qubits'")
            circuit.add(name, *[int(q) for q in qubits])
        return circuit

    def run(
        self,
        shots: int | None = None,
        rng: Any | None = None,
    ) -> dict[str, Any]:
        """Execute the circuit and return final state and optional samples."""
        state = StateVector(self.num_qubits)
        for op in self._ops:
            apply_gate(state, op.name, list(op.qubits))

        result: dict[str, Any] = {
            "num_qubits": self.num_qubits,
            "probabilities": {
                format(i, f"0{self.num_qubits}b")[::-1]: float(p)
                for i, p in enumerate(state.probabilities())
            },
            "amplitudes": state.amplitudes.tolist(),
        }
        if shots is not None:
            result["counts"] = state.sample(shots, rng=rng)
        return result
