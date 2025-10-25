import qiskit
import sys

try:
    print(qiskit.__version__)
except Exception as e:
    print(f"Error checking Qiskit version: {e}", file=sys.stderr)
    sys.exit(1)
