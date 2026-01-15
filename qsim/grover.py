"""Toy two-qubit Grover search demo."""

from __future__ import annotations

import numpy as np

from qsim.circuit import Circuit
from qsim.gates import H, apply_single, cnot_matrix, full_single_qubit_matrix
from qsim.statevector import StateVector


def _marked_index(marked: str) -> int:
    if marked not in {"00", "01", "10", "11"}:
        raise ValueError("marked must be a 2-bit string")
    return int(marked[::-1], 2)


def _apply_diffusion(state: StateVector) -> None:
    """Reflect about the uniform superposition |++>."""
    dim = 2**state.num_qubits
    s = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
    psi = state.amplitudes
    state._state = 2.0 * s * np.vdot(s, psi) - psi


def run_grover_demo(marked: str = "11", iterations: int = 1) -> dict[str, float]:
    """Run Grover and return basis-state probabilities."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    state = StateVector(2)
    for q in range(2):
        apply_single(state, "H", q)

    idx = _marked_index(marked)
    for _ in range(iterations):
        state._state[idx] *= -1.0
        _apply_diffusion(state)

    n = state.num_qubits
    return {
        format(i, f"0{n}b")[::-1]: float(p)
        for i, p in enumerate(state.probabilities())
    }


def grover_2qubit(marked: str = "11", iterations: int = 1) -> Circuit:
    """
    Build an equivalent gate sequence (for visualization) matching ``run_grover_demo``.
    """
    _marked_index(marked)
    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    circuit = Circuit(2).h(0).h(1)
    for _ in range(iterations):
        oracle = _oracle_for_marked(marked)
        for op in oracle.operations:
            circuit.add(op.name, *op.qubits)
        for q in range(2):
            circuit.h(q)
        circuit.x(0).x(1).cnot(0, 1).x(0).x(1)
        circuit.h(0).h(1)
    return circuit


def oracle_mark_11() -> Circuit:
    """Phase-flip oracle marking |11>."""
    return _oracle_for_marked("11")


def diffusion_operator(num_qubits: int = 2) -> Circuit:
    """Gate-level diffusion about |+...> (2-qubit MVP)."""
    if num_qubits != 2:
        raise ValueError("MVP diffusion_operator supports 2 qubits only")
    return Circuit(2).h(0).h(1).x(0).x(1).cnot(0, 1).x(0).x(1).h(0).h(1)


def _oracle_for_marked(marked: str) -> Circuit:
    """Phase oracle: negate the amplitude of the marked basis state."""
    circuit = Circuit(2)
    for q, bit in enumerate(marked):
        if bit == "0":
            circuit.x(q)
    circuit.h(1).cnot(0, 1).h(1)
    for q, bit in enumerate(marked):
        if bit == "0":
            circuit.x(q)
    return circuit


def ideal_success_probability(marked: str = "11", iterations: int = 1) -> float:
    """Analytic success probability from the statevector engine."""
    probs = run_grover_demo(marked=marked, iterations=iterations)
    return probs[marked]
