"""Tests for qsim.grover."""

import pytest

from qsim.grover import (
    diffusion_operator,
    grover_2qubit,
    ideal_success_probability,
    oracle_mark_11,
    run_grover_demo,
)


def test_grover_finds_marked_11():
    probs = run_grover_demo(marked="11", iterations=1)
    assert probs["11"] == pytest.approx(1.0, abs=1e-10)


def test_grover_finds_marked_00():
    probs = run_grover_demo(marked="00", iterations=1)
    assert probs["00"] == pytest.approx(1.0, abs=1e-10)


def test_grover_finds_marked_01():
    probs = run_grover_demo(marked="01", iterations=1)
    assert probs["01"] == pytest.approx(1.0, abs=1e-10)


def test_grover_finds_marked_10():
    probs = run_grover_demo(marked="10", iterations=1)
    assert probs["10"] == pytest.approx(1.0, abs=1e-10)


def test_oracle_mark_11_is_nontrivial():
    circuit = oracle_mark_11()
    assert circuit.depth() > 0


def test_diffusion_operator_has_expected_width():
    circuit = diffusion_operator(2)
    assert circuit.num_qubits == 2
    assert circuit.depth() > 0


def test_grover_circuit_depth_grows_with_iterations():
    one = grover_2qubit(iterations=1)
    two = grover_2qubit(iterations=2)
    assert two.depth() > one.depth()


def test_ideal_success_probability_matches_run():
    marked = "11"
    analytic = ideal_success_probability(marked=marked, iterations=1)
    empirical = run_grover_demo(marked=marked, iterations=1)[marked]
    assert analytic == pytest.approx(empirical, abs=1e-10)


def test_invalid_marked_state_raises():
    with pytest.raises(ValueError, match="marked must be"):
        grover_2qubit(marked="111")
