#!/usr/bin/env python3
"""Simple performance benchmark for the statevector simulator."""

from __future__ import annotations

import argparse
import time

import numpy as np

from qsim.circuit import Circuit


def build_random_circuit(num_qubits: int, num_gates: int, seed: int) -> Circuit:
    rng = np.random.default_rng(seed)
    circuit = Circuit(num_qubits)
    single = ["H", "X", "Z"]
    for _ in range(num_gates):
        if num_qubits >= 2 and rng.random() < 0.3:
            control, target = rng.choice(num_qubits, size=2, replace=False)
            circuit.cnot(int(control), int(target))
        else:
            target = int(rng.integers(0, num_qubits))
            circuit.add(rng.choice(single), target)
    return circuit


def benchmark(num_qubits: int, num_gates: int, repeats: int, seed: int) -> None:
    circuit = build_random_circuit(num_qubits, num_gates, seed)
    start = time.perf_counter()
    for _ in range(repeats):
        circuit.run()
    elapsed = time.perf_counter() - start
    per_run_ms = (elapsed / repeats) * 1000
    print(
        f"qubits={num_qubits} gates={num_gates} repeats={repeats} "
        f"total={elapsed:.4f}s avg={per_run_ms:.3f}ms/run depth={circuit.depth()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark qsim statevector execution")
    parser.add_argument("--qubits", type=int, default=10)
    parser.add_argument("--gates", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    benchmark(args.qubits, args.gates, args.repeats, args.seed)


if __name__ == "__main__":
    main()
