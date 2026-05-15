"""Two-qubit Grover search demo.
"""

from __future__ import annotations

import argparse
import os

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def build_grover_circuit(marked_state: str) -> QuantumCircuit:
    """Create a two-qubit Grover circuit for a marked bit string like '11'."""
    if len(marked_state) != 2 or any(bit not in "01" for bit in marked_state):
        raise ValueError("marked_state must be a two-bit string, such as '10'.")

    circuit = QuantumCircuit(2, 2)

    circuit.h([0, 1])
    circuit.barrier()

    apply_oracle(circuit, marked_state)
    circuit.barrier()

    apply_diffuser(circuit)
    circuit.barrier()

    circuit.measure([0, 1], [0, 1])
    return circuit


def apply_oracle(circuit: QuantumCircuit, marked_state: str) -> None:
    """Flip the phase of the marked answer.

    Qiskit prints measurement keys as c1c0, so the left bit refers to qubit 1
    and the right bit refers to qubit 0.
    """
    for qubit, bit in enumerate(reversed(marked_state)):
        if bit == "0":
            circuit.x(qubit)

    circuit.cz(0, 1)

    for qubit, bit in enumerate(reversed(marked_state)):
        if bit == "0":
            circuit.x(qubit)


def apply_diffuser(circuit: QuantumCircuit) -> None:
    circuit.h([0, 1])
    circuit.x([0, 1])
    circuit.cz(0, 1)
    circuit.x([0, 1])
    circuit.h([0, 1])


def run_local(circuit: QuantumCircuit, shots: int) -> dict[str, int]:
    simulator = AerSimulator()
    compiled = transpile(circuit, simulator)
    job = simulator.run(compiled, shots=shots)
    return job.result().get_counts()


def run_ibm_quantum(circuit: QuantumCircuit, shots: int) -> dict[str, int]:
    """Run the circuit on the least-busy available IBM Quantum backend.
    """

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise RuntimeError("Set IBM_QUANTUM_TOKEN before running on IBM Quantum hardware.")

    service = QiskitRuntimeService(channel="ibm_quantum", token=token)
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
    compiled = transpile(circuit, backend)

    sampler = Sampler(mode=backend)
    job = sampler.run([compiled], shots=shots)
    result = job.result()[0]
    return result.data.c.get_counts()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a two-qubit Grover search circuit.")
    parser.add_argument(
        "--marked",
        default="11",
        help="two-bit answer to search for: 00, 01, 10, or 11",
    )
    parser.add_argument("--shots", type=int, default=1024, help="number of measurements")
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="submit to IBM Quantum hardware instead of the local simulator",
    )
    args = parser.parse_args()

    circuit = build_grover_circuit(args.marked)
    print(circuit)

    if args.hardware:
        counts = run_ibm_quantum(circuit, args.shots)
    else:
        counts = run_local(circuit, args.shots)

    print(f"Searching for marked state {args.marked!r} over {args.shots} shots:")
    print(counts)


if __name__ == "__main__":
    main()
