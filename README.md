# quantum-circuit-sim

Minimal **numpy-only** quantum circuit simulator using an exact statevector backend. No Qiskit or other quantum SDK dependencies.

## Features

- Exact simulation of small circuits via dense statevectors
- Built-in gates: **H**, **X**, **Z**, **CNOT**
- Fluent `Circuit` builder and JSON runner
- Toy **2-qubit Grover** search demo
- Pytest suite and GitHub Actions CI

## Quick start

```bash
pip install -e ".[dev]"
pytest -v
python -m qsim.runner examples/bell.json
```

Run Grover from Python:

```python
from qsim.grover import run_grover_demo

print(run_grover_demo(marked="11", iterations=1))
# {'00': 0.0, '01': 0.0, '10': 0.0, '11': 1.0}
```

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  JSON file  │────▶│ qsim.runner  │────▶│  qsim.circuit   │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                  │
                     ┌──────────────┐             │
                     │  qsim.gates  │◀────────────┘
                     └──────┬───────┘
                            │ unitary matrices
                     ┌──────▼───────┐
                     │qsim.statevector│
                     └──────────────┘
```

| Module | Role |
|--------|------|
| `qsim/statevector.py` | Holds the `2^n` complex amplitudes, applies unitaries, sampling |
| `qsim/gates.py` | Gate matrices and Kronecker-product expansion for target qubits |
| `qsim/circuit.py` | Declarative gate list, serialization, execution |
| `qsim/runner.py` | Load JSON circuits and run from CLI (`python -m qsim.runner`) |
| `qsim/grover.py` | Oracle + diffusion for a 2-qubit Grover demo |

### Qubit ordering

Qubit `0` is the **least significant** bit in the computational basis index. Bitstrings are printed with q0 on the **right** (e.g. `"11"` is q1=1, q0=1).

### JSON circuit format

```json
{
  "num_qubits": 2,
  "gates": [
    {"name": "H", "qubits": [0]},
    {"name": "CNOT", "qubits": [0, 1]}
  ]
}
```

Supported gate names: `H`, `X`, `Z`, `CNOT`. For CNOT, `qubits` is `[control, target]`.

## Project layout

```
quantum-circuit-sim/
├── qsim/                 # simulator package
├── tests/                # pytest tests (5+ per module)
├── scripts/benchmark.py  # simple timing harness
├── examples/bell.json    # Bell state example
├── pyproject.toml
├── requirements.txt
└── .github/workflows/ci.yml
```

## Benchmark

```bash
python scripts/benchmark.py --qubits 10 --gates 100 --repeats 5
```

The statevector grows as `O(2^n)`; this project targets education and small-circuit validation, not large-scale simulation.

## License

MIT — see [LICENSE](LICENSE).
