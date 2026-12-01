# ============================================================
# LESSON 02, SITTING 5: unitary operations on multiple systems
# Runs after setup.py only. Helper names start with s5_.
# Ordering: |x y> = |x> ⊗ |y>, basis index 2x + y.
# In Qiskit, Y (right) = qubit 0, X (left) = qubit 1.
# ============================================================
s5_I = np.eye(2)
s5_X = np.array([[0, 1], [1, 0]])
s5_Z = np.array([[1, 0], [0, -1]])
s5_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
s5_P0 = np.array([[1, 0], [0, 0]])               # |0><0|
s5_P1 = np.array([[0, 0], [0, 1]])               # |1><1|

def s5_ket(label):
    # |x y> as a numpy column (4 entries, index 2x + y)
    return Statevector.from_label(label).data

def s5_amps(v):
    # round amplitudes for printing (drop a zero imaginary part; +0 removes "-0")
    v = np.round(np.asarray(v, dtype=complex), 4)
    return (v.real if np.allclose(v.imag, 0) else v) + 0

show("Step 1: Unitary operations on the joint system")
s5_U = 0.5 * np.array([[1,  1,   1,   1],
                       [1,  1j, -1,  -1j],
                       [1, -1,   1,  -1],
                       [1, -1j, -1,   1j]])      # rows/cols in the order 00, 01, 10, 11
print("U†U = I ?", np.allclose(s5_U.conj().T @ s5_U, np.eye(4)))
print("Operator(U).is_unitary():", Operator(s5_U).is_unitary())
s5_out = s5_U @ s5_ket("01")                    # U|01> = column 1 of U
print("U|01> amplitudes [00, 01, 10, 11]:", s5_amps(s5_out))
print("amplitude of |10> = <10|U|01> =", s5_amps(s5_out[2]))   # -0.5
print("norm before:", 1.0, "  norm after:", round(np.linalg.norm(s5_out), 4))

show("Step 2: Independent operations: U ⊗ V")
s5_HI = Operator(s5_H).tensor(Operator(s5_I))    # H ⊗ I: H on X (left)
s5_IH = Operator(s5_I).tensor(Operator(s5_H))    # I ⊗ H: H on Y (right)
s5_qc = QuantumCircuit(2); s5_qc.h(1)            # Qiskit: X is qubit 1
print("H on qubit 1 equals H ⊗ I ?", Operator(s5_qc).equiv(s5_HI))
s5_qc = QuantumCircuit(2); s5_qc.h(0)            # Qiskit: Y is qubit 0
print("H on qubit 0 equals I ⊗ H ?", Operator(s5_qc).equiv(s5_IH))
print("(H⊗I)|00> =", s5_amps(s5_HI.data @ s5_ket("00")), " = |+>|0>")
print("(I⊗H)|00> =", s5_amps(s5_IH.data @ s5_ket("00")), " = |0>|+>")
# (U⊗V)(|φ>⊗|ψ>) = U|φ> ⊗ V|ψ>, checked on random-ish inputs
s5_phi, s5_psi = np.array([0.6, 0.8j]), np.array([1, -1]) / np.sqrt(2)
s5_lhs = np.kron(s5_H, s5_Z) @ np.kron(s5_phi, s5_psi)
s5_rhs = np.kron(s5_H @ s5_phi, s5_Z @ s5_psi)
print("(H⊗Z)(φ⊗ψ) = Hφ ⊗ Zψ ?", np.allclose(s5_lhs, s5_rhs))
print("H⊗Z unitary ?", Operator(np.kron(s5_H, s5_Z)).is_unitary())
s5_out = Statevector.from_label("01").evolve(Operator(s5_I).tensor(Operator(s5_X)))
print("(I⊗X)|01> =", s5_amps(s5_out.data), " = |00>")
display(s5_out.draw("latex"))

show("Step 3: The swap operation")
s5_qc = QuantumCircuit(2); s5_qc.swap(0, 1)
s5_SWAP = Operator(s5_qc).data
print("SWAP matrix (order 00, 01, 10, 11):")
print(np.round(s5_SWAP.real).astype(int))
s5_sum = sum(np.kron(np.outer(s5_ket(c), s5_ket(d)), np.outer(s5_ket(d), s5_ket(c)))
             for c in "01" for d in "01")       # Σ |c><d| ⊗ |d><c|
print("Σ_cd |c><d|⊗|d><c| = SWAP ?", np.allclose(s5_sum, s5_SWAP))
print("SWAP·SWAP = I ?", np.allclose(s5_SWAP @ s5_SWAP, np.eye(4)))
# operator-Schmidt rank: 1 would mean SWAP = A ⊗ B for some A, B
s5_R = s5_SWAP.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
print("operator-Schmidt rank of SWAP:", np.linalg.matrix_rank(s5_R), "(not 1, so not A⊗B)")
s5_in = Statevector([0, 0.6, 0, 0.8])          # 0.6|01> + 0.8|11> = (0.6|0>+0.8|1>)⊗|1>
s5_out = s5_in.evolve(s5_qc)
print("SWAP(0.6|01> + 0.8|11>) =", s5_amps(s5_out.data))
display(s5_out.draw("latex"))

show("Step 4: Controlled-unitary operations")
def s5_ctrl_left(U):
    # control X (left):  |0><0| ⊗ I + |1><1| ⊗ U
    return np.kron(s5_P0, np.eye(2)) + np.kron(s5_P1, U)
def s5_ctrl_right(U):
    # control Y (right): I ⊗ |0><0| + U ⊗ |1><1|
    return np.kron(np.eye(2), s5_P0) + np.kron(U, s5_P1)
for s5_name, s5_U1, s5_gate in [("X", s5_X, "cx"), ("Z", s5_Z, "cz"), ("H", s5_H, "ch")]:
    s5_a = QuantumCircuit(2); getattr(s5_a, s5_gate)(1, 0)   # control q1 = X
    s5_b = QuantumCircuit(2); getattr(s5_b, s5_gate)(0, 1)   # control q0 = Y
    print(f"C{s5_name}, control X:  {s5_gate}(1,0) matches formula ?",
          np.allclose(Operator(s5_a).data, s5_ctrl_left(s5_U1)))
    print(f"C{s5_name}, control Y:  {s5_gate}(0,1) matches formula ?",
          np.allclose(Operator(s5_b).data, s5_ctrl_right(s5_U1)))
print("CX, control X:\n", np.round(s5_ctrl_left(s5_X)).astype(int))
print("CX, control Y  (= Qiskit cx(0,1)):\n", np.round(s5_ctrl_right(s5_X)).astype(int))
print("CZ the same both ways ?", np.allclose(s5_ctrl_left(s5_Z), s5_ctrl_right(s5_Z)))
print("CH, control X:\n", np.round(s5_ctrl_left(s5_H), 4) + 0)
s5_qc = QuantumCircuit(2); s5_qc.cx(0, 1)
s5_out = Statevector.from_label("01").evolve(s5_qc)     # Y = 1 is the control
print("Qiskit cx(0,1) on |01>:", s5_amps(s5_out.data), " = |11>")

show("Step 5: Building entanglement with a unitary")
s5_qc = QuantumCircuit(2)
s5_qc.h(1)          # H on X (qubit 1): |00> -> |+>|0>
s5_qc.cx(1, 0)      # control X (qubit 1), target Y (qubit 0)
print(s5_qc.draw(output="text"))
s5_in = Statevector.from_label("+0")             # |+> ⊗ |0>
s5_bell = s5_in.evolve(Operator(s5_ctrl_left(s5_X)))
print("CX(control X)|+>|0> =", s5_amps(s5_bell.data))
display(s5_bell.draw("latex"))
print("same as the circuit from |00> ?", s5_bell.equiv(Statevector.from_label("00").evolve(s5_qc)))
s5_a = s5_bell.data
print("a00·a11 - a01·a10 =", s5_amps(s5_a[0] * s5_a[3] - s5_a[1] * s5_a[2]),
      "(nonzero, so entangled)")
s5_qc = QuantumCircuit(2); s5_qc.cx(0, 1)              # control Y instead
print("cx(0,1)|+>|0> =", s5_amps(s5_in.evolve(s5_qc).data), " (Y = 0: nothing happens)")

show("Checking your sitting 5 answers")
# (a) Qiskit: qc.h(1); qc.x(0) on |00>. Final state as [a00, a01, a10, a11].
my_5a = None
# (b) CZ applied to |+>|+>. Final state as [a00, a01, a10, a11].
my_5b = None
# (c) True or False: CX(control X) · CX(control Y) · CX(control X) = SWAP.
my_5c = None

def s5_same_up_to_phase(u, v):
    u, v = np.asarray(u, dtype=complex), np.asarray(v, dtype=complex)
    if u.shape != v.shape or np.linalg.norm(u) < 1e-9:
        return False
    return abs(abs(np.vdot(u / np.linalg.norm(u), v / np.linalg.norm(v))) - 1) < 1e-3 \
        and abs(np.linalg.norm(u) - 1) < 1e-2

def s5_report(tag, mine, ok):
    if mine is None:
        print(tag, ": not answered")
    else:
        print(tag, ":", "correct" if ok else "not yet, try again")

s5_key_a = Statevector.from_label("00").evolve(Operator(s5_H).tensor(Operator(s5_X))).data
s5_key_b = s5_ctrl_left(s5_Z) @ Statevector.from_label("++").data
s5_key_c = np.allclose(s5_ctrl_left(s5_X) @ s5_ctrl_right(s5_X) @ s5_ctrl_left(s5_X), s5_SWAP)
s5_report("(a)", my_5a, my_5a is not None and s5_same_up_to_phase(my_5a, s5_key_a))
s5_report("(b)", my_5b, my_5b is not None and s5_same_up_to_phase(my_5b, s5_key_b))
s5_report("(c)", my_5c, my_5c is not None and bool(my_5c) == bool(s5_key_c)
          and isinstance(my_5c, (bool, np.bool_)))

SHOW_ANSWERS_5 = False
if SHOW_ANSWERS_5:
    print("\n(a) h(1) acts on X, x(0) acts on Y: (H⊗X)|00> = |+>⊗|1>")
    print("    =", s5_amps(s5_key_a), " = (|01> + |11>)/√2")
    print("(b) CZ flips the sign of |11> only: (|00>+|01>+|10>-|11>)/2")
    print("    =", s5_amps(s5_key_b), "; a00·a11 - a01·a10 =",
          s5_amps(s5_key_b[0] * s5_key_b[3] - s5_key_b[1] * s5_key_b[2]), "(entangled)")
    for s5_l in ["00", "01", "10", "11"]:
        s5_v = s5_ctrl_left(s5_X) @ s5_ctrl_right(s5_X) @ s5_ctrl_left(s5_X) @ s5_ket(s5_l)
        print(f"(c) |{s5_l}> ->", "|" + format(int(np.argmax(abs(s5_v))), "02b") + ">")
    print("    so the product is SWAP:", s5_key_c)
