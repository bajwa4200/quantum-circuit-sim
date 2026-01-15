"""Execute quantum circuits described in JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qsim.circuit import Circuit


def load_circuit(path: str | Path) -> Circuit:
    """Load a circuit definition from a JSON file."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    return Circuit.from_dict(data)


def run_circuit_dict(
    data: dict[str, Any],
    shots: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build and execute a circuit from a parsed JSON dictionary."""
    import numpy as np

    circuit = Circuit.from_dict(data)
    rng = np.random.default_rng(seed) if seed is not None else None
    return circuit.run(shots=shots, rng=rng)


def run_circuit_file(
    path: str | Path,
    shots: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Load and execute a circuit JSON file."""
    circuit = load_circuit(path)
    import numpy as np

    rng = np.random.default_rng(seed) if seed is not None else None
    return circuit.run(shots=shots, rng=rng)


def main() -> None:
    """CLI entry point: ``python -m qsim.runner circuit.json [--shots N] [--seed S]``."""
    import argparse

    parser = argparse.ArgumentParser(description="Run a quantum circuit from JSON")
    parser.add_argument("circuit", type=Path, help="path to circuit JSON file")
    parser.add_argument("--shots", type=int, default=None, help="number of measurement shots")
    parser.add_argument("--seed", type=int, default=None, help="random seed for sampling")
    args = parser.parse_args()

    result = run_circuit_file(args.circuit, shots=args.shots, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
