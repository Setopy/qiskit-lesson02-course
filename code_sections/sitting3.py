# ============================================================
# SITTING 3: quantum states of multiple systems
# (runs after setup.py; every helper here starts with s3_)
# Conventions: |a b> has X on the left, Y on the right.
# In Qiskit the RIGHT-most factor is qubit 0, so for |x y>: Y = qubit 0, X = qubit 1.
# ============================================================
show("Step 1: Joint quantum states as unit vectors indexed by Σ×Γ")

def s3_index(a, b, Sigma, Gamma):
    # position of |a b> in the joint column vector (alphabetical order, X slow, Y fast)
    return Sigma.index(a) * len(Gamma) + Gamma.index(b)

# the source's two-qubit example, entries ordered 00, 01, 10, 11
s3_v = np.array([1 / np.sqrt(2), -1 / np.sqrt(6), 1j / np.sqrt(6), 1 / np.sqrt(6)])
print("|amplitudes|² :", np.round(np.abs(s3_v)**2, 4), " sum =", round(np.sum(np.abs(s3_v)**2), 4))
print("unit vector?  ", np.isclose(np.linalg.norm(s3_v), 1))
print("position of |11> among 00,01,10,11:", s3_index("1", "1", ["0", "1"], ["0", "1"]))   # 2x + y = 3

# step 1 checkpoint (predict first): X a qutrit {0,1,2}, Y a suit {♣,♦,♥,♠}
s3_Sigma, s3_Gamma = ["0", "1", "2"], ["♣", "♦", "♥", "♠"]
print("dimension |Σ|·|Γ| =", len(s3_Sigma) * len(s3_Gamma))                      # 12
print("position of |1♥> (counting from 0) =", s3_index("1", "♥", s3_Sigma, s3_Gamma))   # 1·4 + 2 = 6

show("Step 2: Tensor products of state vectors are product states")
s3_ket0, s3_ket1 = np.array([1, 0]), np.array([0, 1])
s3_plus, s3_minus = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
print("|+> ⊗ |0>  (np.kron, X first) =", np.round(np.kron(s3_plus, s3_ket0), 4))   # [0.7071 0 0.7071 0]
# Qiskit: a.tensor(b) = a ⊗ b, and b (the right factor) becomes qubit 0
s3_pz = Statevector.from_label("+").tensor(Statevector.from_label("0"))
print("Statevector '+'.tensor('0')   =", np.round(s3_pz.data, 4))
print("same as from_label('+0') ?    ", s3_pz.equiv(Statevector.from_label("+0")))
display(s3_pz.draw("latex"))
# the source's example: |+> ⊗ |-i>   ('l' is the label for |-i>)
display(Statevector.from_label("+").tensor(Statevector.from_label("l")).draw("latex"))
# the norm is multiplicative: ||φ ⊗ ψ|| = ||φ|| ||ψ|| = 1
print("norm of |+>⊗|0> =", round(np.linalg.norm(np.kron(s3_plus, s3_ket0)), 4))

# step 2 checkpoint (predict first): (3/5|0> + 4/5|1>) ⊗ |->, amplitude of |11>
s3_phi = np.array([3 / 5, 4 / 5])
s3_prod = np.kron(s3_phi, s3_minus)
print("(3/5|0> + 4/5|1>) ⊗ |-> =", np.round(s3_prod, 4))
print("amplitude of |11> =", round(s3_prod[3], 4), "  = (4/5)(-1/√2)")

show("Step 3: Entangled states: the 2×2 amplitude test")

def s3_amp_matrix(psi):
    # M[a, b] = <ab|ψ>: row = X's symbol, column = Y's symbol
    return np.asarray(psi).reshape(2, 2)

def s3_is_product(psi, tol=1e-9):
    # two qubits: product  <=>  rank M = 1  <=>  det M = ad - bc = 0
    return abs(np.linalg.det(s3_amp_matrix(psi))) < tol

s3_src = np.array([1 / 2, 1j / 2, -1 / 2, -1j / 2])     # the source's product example
s3_phip = np.array([1, 0, 0, 1]) / np.sqrt(2)           # (|00> + |11>)/√2
for s3_name, s3_psi in [("source example", s3_src), ("(|00>+|11>)/√2", s3_phip),
                        ("3/5|00> + 4/5|11>", np.array([3 / 5, 0, 0, 4 / 5]))]:
    s3_M = s3_amp_matrix(s3_psi)
    print(f"{s3_name:18s} ad - bc = {np.real_if_close(np.round(np.linalg.det(s3_M), 4))}   rank = {np.linalg.matrix_rank(s3_M)}"
          f"   product? {s3_is_product(s3_psi)}")
# the factorisation of the source example: |-> ⊗ |+i>
s3_plus_i = np.array([1, 1j]) / np.sqrt(2)
print("equals |-> ⊗ |+i> ?", np.allclose(np.kron(s3_minus, s3_plus_i), s3_src))

# step 3 checkpoint (predict first): (|00> + |01> + |10> - |11>)/2
s3_cp3 = np.array([1, 1, 1, -1]) / 2
print("checkpoint state: ad - bc =", round(np.linalg.det(s3_amp_matrix(s3_cp3)).real, 4),
      "  product?", s3_is_product(s3_cp3))                                          # -0.5, False

show("Step 4: The four Bell states")
s3_bell = {"Φ+": np.array([1, 0, 0, 1]) / np.sqrt(2), "Φ-": np.array([1, 0, 0, -1]) / np.sqrt(2),
           "Ψ+": np.array([0, 1, 1, 0]) / np.sqrt(2), "Ψ-": np.array([0, 1, -1, 0]) / np.sqrt(2)}
s3_B = np.column_stack(list(s3_bell.values()))         # columns Φ+, Φ-, Ψ+, Ψ-
print("Gram matrix <B_j|B_k> (identity = orthonormal):\n", np.round(s3_B.conj().T @ s3_B, 4).real + 0.0)
print("all four entangled?", [not s3_is_product(v) for v in s3_bell.values()])
print("|00> in the Bell basis (coefficients <B_k|00>):", np.round(s3_B.conj().T @ np.array([1, 0, 0, 0]), 4))

# the circuit: H on qubit 0 (Y), then CX with control qubit 0 (Y), target qubit 1 (X)
for s3_lab in ["00", "01", "10", "11"]:              # label 'xy': x = qubit 1, y = qubit 0
    s3_qc = QuantumCircuit(2)
    s3_qc.h(0)
    s3_qc.cx(0, 1)
    s3_out = Statevector.from_label(s3_lab).evolve(s3_qc)
    s3_coef = s3_B.conj().T @ s3_out.data               # which Bell state, and with what factor
    s3_k = int(np.argmax(np.abs(s3_coef)))
    print(f"|{s3_lab}> -> {np.round(s3_coef[s3_k].real, 4):+} |{list(s3_bell)[s3_k]}>")
print(s3_qc.draw())
display(Statevector.from_label("00").evolve(s3_qc).draw("latex"))

# step 4 checkpoint (predict first): coefficient of |Ψ-> when |10> is written in the Bell basis
s3_c10 = s3_B.conj().T @ np.array([0, 0, 1, 0])
print("|10> = ", " + ".join(f"({np.round(c.real, 4)})|{n}>" for c, n in zip(s3_c10, s3_bell)))
print("coefficient of |Ψ-> =", round(s3_c10[3].real, 4))                           # -0.7071

show("Step 5: GHZ and W states, and more examples")
s3_ghz = np.zeros(8); s3_ghz[[0b000, 0b111]] = 1 / np.sqrt(2)
s3_w = np.zeros(8); s3_w[[0b001, 0b010, 0b100]] = 1 / np.sqrt(3)
# GHZ circuit: H on qubit 0, then CX 0->1 and CX 1->2
s3_g = QuantumCircuit(3); s3_g.h(0); s3_g.cx(0, 1); s3_g.cx(1, 2)
print("GHZ circuit gives GHZ ?", Statevector(s3_g).equiv(Statevector(s3_ghz)))
display(Statevector(s3_g).draw("latex"))
# W circuit: put 1/√3 on q0 = 1, split the rest evenly onto q1 = 1, then fill q2 = 1
s3_wc = QuantumCircuit(3)
s3_wc.ry(2 * np.arccos(np.sqrt(2 / 3)), 0)              # √(2/3)|0> + √(1/3)|1> on qubit 0
s3_wc.x(0); s3_wc.cry(np.pi / 2, 0, 1); s3_wc.x(0)       # if q0 = 0: split evenly on qubit 1
s3_wc.x([0, 1]); s3_wc.ccx(0, 1, 2); s3_wc.x([0, 1])     # if q0 = q1 = 0: set qubit 2
print("W circuit gives W ?  ", Statevector(s3_wc).equiv(Statevector(s3_w)))
display(Statevector(s3_wc).draw("latex"))
# not product states: across the cut X | (Y,Z) the 2×4 amplitude matrix has rank 2, not 1
print("rank across X|YZ: GHZ", np.linalg.matrix_rank(s3_ghz.reshape(2, 4)),
      "  W", np.linalg.matrix_rank(s3_w.reshape(2, 4)))
# a product example: the uniform superposition of two qubits is |+> ⊗ |+>
print("|+>⊗|+> =", np.round(np.kron(s3_plus, s3_plus), 4), "  rank", np.linalg.matrix_rank(np.kron(s3_plus, s3_plus).reshape(2, 2)))
# the source's qutrit example (|012> - |021> + |120> - |102> + |201> - |210>)/√6
s3_q = np.zeros(27)
for s3_t, s3_sg in [("012", 1), ("021", -1), ("120", 1), ("102", -1), ("201", 1), ("210", -1)]:
    s3_q[int(s3_t, 3)] = s3_sg / np.sqrt(6)            # base-3 index 9a + 3b + c
print("qutrit example: dimension", s3_q.size, "  norm", round(np.linalg.norm(s3_q), 4))

# step 5 checkpoint (predict first): measure all of W; probability that the LEFT qubit reads 0
s3_pw = np.abs(s3_w)**2
print("W probabilities over 000..111:", np.round(s3_pw, 4))
print("p(left qubit = 0) =", round(s3_pw[:4].sum(), 4))                             # 001, 010 -> 2/3
print("Qiskit: left qubit = qubit 2 ->", np.round(Statevector(s3_w).probabilities([2]), 4))

# ============================================================
# SITTING 3 CHECK QUESTIONS
#   (a) Qiskit: Statevector.from_label("+l")   ('l' means |-i> = (|0> - i|1>)/√2)
#       Give its 4 amplitudes [amp00, amp01, amp10, amp11]   (i = 1j, √2 = np.sqrt(2))
#   (b) |ψ> = (|00> + 2i|01> - 3|10> - 6i|11>)/√50.  Is it a product state?  True / False
#   (c) Write |+>⊗|+> in the Bell basis: give [c_Φ+, c_Φ-, c_Ψ+, c_Ψ-]
# ============================================================
my_3a = None
my_3b = None
my_3c = None

show("Checking your sitting 3 answers")
s3_ans_a = Statevector.from_label("+l").data
s3_psi_b = np.array([1, 2j, -3, -6j]) / np.sqrt(50)
s3_ans_b = s3_is_product(s3_psi_b)
s3_ans_c = s3_B.conj().T @ np.kron(s3_plus, s3_plus)

def s3_same_state(mine, ans):
    # equal up to a global phase: unit length and |<ans|mine>| = 1
    m = np.array(mine, dtype=complex)
    return m.shape == ans.shape and np.isclose(np.linalg.norm(m), 1, atol=1e-3) \
        and np.isclose(abs(np.vdot(ans, m)), 1, atol=1e-3)

if my_3a is None:
    print("(a) : not answered")
else:
    print("(a) :", "correct (a global phase is fine)" if s3_same_state(my_3a, s3_ans_a) else "not yet, try again")
print("(b) :", "not answered" if my_3b is None else ("correct" if my_3b == s3_ans_b else "not yet, try again"))
if my_3c is None:
    print("(c) : not answered")
else:
    s3_mc = np.array(my_3c, dtype=complex)
    print("(c) :", "correct" if s3_mc.shape == (4,) and np.allclose(s3_mc, s3_ans_c, atol=1e-3) else "not yet, try again")

SHOW_ANSWERS_3 = False

if SHOW_ANSWERS_3:
    show("Sitting 3 answer key")
    print("(a) '+l' = |+> ⊗ |-i>: '+' is qubit 1 (left), 'l' is qubit 0 (right)")
    print("    (1/√2)(|0> + |1>) ⊗ (1/√2)(|0> - i|1>) = (1/2)(|00> - i|01> + |10> - i|11>)")
    print("    =", np.round(s3_ans_a, 4))
    print("(b) M = [[1, 2i], [-3, -6i]]/√50,  ad - bc = (1)(-6i) - (2i)(-3) = -6i + 6i = 0  ->  product (True)")
    print("    det from numpy:", np.real_if_close(np.round(np.linalg.det(s3_amp_matrix(s3_psi_b)), 6)))
    s3_fx, s3_fy = np.array([1, -3]) / np.sqrt(10), np.array([1, 2j]) / np.sqrt(5)
    print("    factors: (|0> - 3|1>)/√10 ⊗ (|0> + 2i|1>)/√5 ; check:", np.allclose(np.kron(s3_fx, s3_fy), s3_psi_b))
    print("(c) |++> = (|00> + |01> + |10> + |11>)/2")
    print("    <Φ+|++> = (1/√2)(1/2 + 1/2) = 1/√2,  <Φ-|++> = (1/√2)(1/2 - 1/2) = 0")
    print("    <Ψ+|++> = 1/√2,  <Ψ-|++> = 0")
    print("    =", np.round(s3_ans_c, 4).real, "  so |++> = (|Φ+> + |Ψ+>)/√2")
