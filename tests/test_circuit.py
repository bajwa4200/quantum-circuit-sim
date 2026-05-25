"""Tests for qsim.circuit and qsim.runner."""

import json
from pathlib import Path

import numpy as np
import pytest

from qsim.circuit import Circuit
from qsim.runner import load_circuit, run_circuit_dict, run_circuit_file


def test_empty_circuit_stays_zero_state():
    result = Circuit(2).run()
    assert result["probabilities"]["00"] == pytest.approx(1.0)


def test_bell_state_probabilities():
    circuit = Circuit(2).h(0).cnot(0, 1)
    probs = circuit.run()["probabilities"]
    assert probs["00"] == pytest.approx(0.5)
    assert probs["11"] == pytest.approx(0.5)
    assert probs["01"] == pytest.approx(0.0)
    assert probs["10"] == pytest.approx(0.0)


def test_circuit_builder_chaining():
    circuit = Circuit(1).h(0).z(0).x(0)
    assert circuit.depth() == 3
    assert len(circuit.operations) == 3


def test_circuit_roundtrip_dict():
    original = Circuit(2).h(0).cnot(0, 1)
    restored = Circuit.from_dict(original.to_dict())
    assert restored.to_dict() == original.to_dict()


def test_sampling_counts_sum_to_shots():
    result = Circuit(1).h(0).run(shots=1000, rng=np.random.default_rng(0))
    assert sum(result["counts"].values()) == 1000


def test_run_circuit_dict_from_json(tmp_path: Path):
    data = {"num_qubits": 1, "gates": [{"name": "X", "qubits": [0]}]}
    result = run_circuit_dict(data)
    assert result["probabilities"]["1"] == pytest.approx(1.0)


def test_load_circuit_from_file(tmp_path: Path):
    path = tmp_path / "flip.json"
    path.write_text(json.dumps({"num_qubits": 1, "gates": [{"name": "X", "qubits": [0]}]}))
    circuit = load_circuit(path)
    assert circuit.num_qubits == 1
    assert circuit.operations[0].name == "X"


def test_run_circuit_file_bell_example():
    root = Path(__file__).resolve().parents[1]
    result = run_circuit_file(root / "examples" / "bell.json")
    probs = result["probabilities"]
    assert probs["00"] == pytest.approx(0.5)
    assert probs["11"] == pytest.approx(0.5)


def test_invalid_qubit_raises():
    with pytest.raises(ValueError, match="out of range"):
        Circuit(1).h(1)
