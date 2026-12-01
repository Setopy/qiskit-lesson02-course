# Lesson 02: all lecture code in one cell (Colab or Jupyter).
# Paste everything into ONE cell and run it.

%pip install -q qiskit sympy

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from IPython.display import display

def show(title):
    print("\n" + "=" * 60 + "\n" + title + "\n" + "=" * 60)
