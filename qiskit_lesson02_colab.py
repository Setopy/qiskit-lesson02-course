# Lesson 02: all lecture code in one cell (Colab or Jupyter).
# Paste everything into ONE cell and run it.

%pip install -q qiskit sympy

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from IPython.display import display

def show(title):
    print("\n" + "=" * 60 + "\n" + title + "\n" + "=" * 60)


# ============================================================
# SITTING 1
# ============================================================
# ============================================================
# SITTING 1: classical states of multiple systems
# (runs after setup.py; uses only numpy, itertools and Statevector)
# ============================================================
show("Step 1: Classical states via the Cartesian product\n        Σ × Γ = {(a, b) : a ∈ Σ, b ∈ Γ},  |Σ × Γ| = |Σ|·|Γ|")
from itertools import product as s1_product

s1_Sigma = [0, 1]                    # X is a bit
s1_Gamma = [1, 2, 3, 4, 5, 6]        # Y is a die
s1_pairs = list(s1_product(s1_Sigma, s1_Gamma))
print("Σ × Γ =", s1_pairs)
print("|Σ × Γ| =", len(s1_pairs), "=", len(s1_Sigma), "×", len(s1_Gamma))

# ten bits X9 ... X0: 2**10 classical states, written as strings
s1_ten = ["".join(map(str, t)) for t in s1_product([0, 1], repeat=10)]
print("ten bits:", len(s1_ten), "states; first three:", s1_ten[:3], "last:", s1_ten[-1])
s1_s = "0000000110"                  # leftmost symbol belongs to X9, rightmost to X0
print("in", s1_s, "the systems in state 1 are",
      ["X%d" % (9 - pos) for pos, ch in enumerate(s1_s) if ch == "1"])
# Checkpoint: X with 3 states, Y with 4 states
print("3 states × 4 states ->", len(list(s1_product(range(3), range(4)))), "classical states")

show("Step 2: Probabilistic states and the ordering of Σ × Γ\n        alphabetical order: the left symbol is the most significant")
# itertools.product already lists pairs alphabetically (the left entry changes slowest)
print("{1,2,3} × {0,1} in order:", list(s1_product([1, 2, 3], [0, 1])))
print("{0,1} × {0,1} in order:  ", ["%d%d" % ab for ab in s1_product([0, 1], [0, 1])])

def s1_index(a, b, Sigma, Gamma):
    # position (counting from 0) of the pair (a, b) in the ordered list Σ × Γ
    return Sigma.index(a) * len(Gamma) + Gamma.index(b)

print("two bits: index of xy = 2x + y ->",
      {"%d%d" % (x, y): s1_index(x, y, [0, 1], [0, 1]) for x in (0, 1) for y in (0, 1)})
s1_p_corr = np.array([1/2, 0, 0, 1/2])  # (1/2)|00> + (1/2)|11>: entries for 00, 01, 10, 11
for k, lab in enumerate(["00", "01", "10", "11"]):
    print("  Pr(XY = %s) = %.2f" % (lab, s1_p_corr[k]))
print("sum of entries =", s1_p_corr.sum())
# Qiskit labels follow the same order: label 'xy' puts Y on qubit 0, index 2x + y
print("Statevector.from_label('10') is nonzero at index",
      int(np.argmax(np.abs(Statevector.from_label("10").data))))
# Checkpoint: Σ = {0,1,2}, Γ = {0,1,2,3}; where does the state 21 sit?
k21 = s1_index(2, 1, [0, 1, 2], [0, 1, 2, 3])
print("state 21: index", k21, "counting from 0, i.e. entry", k21 + 1, "counting from 1")

show("Step 3: Independence of two systems\n        Pr(X = a, Y = b) = Pr(X = a)·Pr(Y = b) for every a, b")

def s1_marginals(p, m, k):
    # arrange p as an m × k table M[a, b] = p_ab (row-major = alphabetical order)
    M = np.asarray(p, dtype=float).reshape(m, k)
    return M, M.sum(axis=1), M.sum(axis=0)    # table, Pr(X = a), Pr(Y = b)

def s1_independent(p, m, k):
    M, q, r = s1_marginals(p, m, k)
    return np.allclose(M, np.outer(q, r))     # every p_ab equals q_a r_b ?

s1_p_ind = np.array([1/6, 1/12, 1/2, 1/4])
M, q, r = s1_marginals(s1_p_ind, 2, 2)
print("p =", np.round(s1_p_ind, 4))
print("Pr(X=a) =", np.round(q, 4), "  Pr(Y=b) =", np.round(r, 4))
print("q_a r_b table:\n", np.round(np.outer(q, r), 4))
print("independent?", s1_independent(s1_p_ind, 2, 2))

M, q, r = s1_marginals(s1_p_corr, 2, 2)
print("\np = (1/2, 0, 0, 1/2): Pr(X=a) =", q, " Pr(Y=b) =", r)
print("q_a r_b table:\n", np.outer(q, r), "\nbut p as a table is\n", M)
print("independent?", s1_independent(s1_p_corr, 2, 2), "-> correlated")

# Checkpoint: p = (0.4, 0.1, 0.2, 0.3)
s1_p_cp = np.array([0.4, 0.1, 0.2, 0.3])
M, q, r = s1_marginals(s1_p_cp, 2, 2)
print("\ncheckpoint: Pr(X=0) =", round(q[0], 4), " Pr(Y=0) =", round(r[0], 4),
      " product =", round(q[0] * r[0], 4), " vs p_00 =", s1_p_cp[0])
print("independent?", s1_independent(s1_p_cp, 2, 2))

show("Step 4: Tensor products of vectors\n        <ab|φ⊗ψ> = <a|φ><b|ψ>;  independent  <=>  p = φ ⊗ ψ")
s1_phi = np.array([1/4, 3/4])
s1_psi = np.array([2/3, 1/3])
s1_pi = np.kron(s1_phi, s1_psi)            # np.kron stacks α_a·ψ blocks in alphabetical order
print("(1/4, 3/4) ⊗ (2/3, 1/3) =", np.round(s1_pi, 4))
print("equals the independent p of step 3?", np.allclose(s1_pi, s1_p_ind))
# Qiskit: a.tensor(b) = a ⊗ b (b becomes qubit 0). Statevector is used only as a container here.
print("Statevector(φ).tensor(Statevector(ψ)) =",
      np.round(Statevector(s1_phi).tensor(Statevector(s1_psi)).data.real, 4))

# basis vectors: |1> ⊗ |0> = |10>
s1_e = np.eye(2)
print("|1> ⊗ |0> =", np.kron(s1_e[1], s1_e[0]), " (a 1 at index 2·1 + 0 = 2)")

# order matters: ψ ⊗ φ is a different vector
print("(2/3, 1/3) ⊗ (1/4, 3/4) =", np.round(np.kron(s1_psi, s1_phi), 4))

# bilinearity: (φ1 + φ2) ⊗ ψ = φ1⊗ψ + φ2⊗ψ, and scalars float freely
s1_f1, s1_f2, s1_al = np.array([1., 2.]), np.array([3., -1.]), 2.5
print("linear in the first slot?",
      np.allclose(np.kron(s1_f1 + s1_f2, s1_psi), np.kron(s1_f1, s1_psi) + np.kron(s1_f2, s1_psi)))
print("scalars float?",
      np.allclose(np.kron(s1_al * s1_f1, s1_psi), np.kron(s1_f1, s1_al * s1_psi))
      and np.allclose(np.kron(s1_f1, s1_al * s1_psi), s1_al * np.kron(s1_f1, s1_psi)))

# Checkpoint: a 2 × 3 case
s1_cp4 = np.kron([0.2, 0.8], [0.5, 0.3, 0.2])
print("(0.2, 0.8) ⊗ (0.5, 0.3, 0.2) =", np.round(s1_cp4, 4))
print("entry 5 (counting from 1), the state (1, 1):", round(s1_cp4[4], 4))

show("Step 5: Three or more systems\n        <a2 a1 a0|u⊗v⊗w> = <a2|u><a1|v><a0|w>")
s1_u = np.array([0.3, 0.7])   # X2 (leftmost)
s1_v = np.array([0.2, 0.8])   # X1
s1_w = np.array([0.9, 0.1])   # X0 (rightmost, Qiskit qubit 0)
s1_t1 = np.kron(np.kron(s1_u, s1_v), s1_w)   # (u ⊗ v) ⊗ w
s1_t2 = np.kron(s1_u, np.kron(s1_v, s1_w))   # u ⊗ (v ⊗ w)
print("associative? (u⊗v)⊗w == u⊗(v⊗w):", np.allclose(s1_t1, s1_t2))
print("number of entries:", s1_t1.size, "= 2·2·2")
for k, bits in enumerate(s1_product([0, 1], repeat=3)):
    a2, a1, a0 = bits
    print("  %d%d%d  index %d = 4·%d + 2·%d + %d   entry %.3f = %.1f·%.1f·%.1f"
          % (a2, a1, a0, k, a2, a1, a0, s1_t1[k], s1_u[a2], s1_v[a1], s1_w[a0]))
print("sum of entries =", round(s1_t1.sum(), 10))
# Qiskit agrees: u.tensor(v).tensor(w) puts w on qubit 0
s1_sv = Statevector(s1_u).tensor(Statevector(s1_v)).tensor(Statevector(s1_w))
print("Qiskit tensor matches np.kron?", np.allclose(s1_sv.data, s1_t1))
# basis kets: |1> ⊗ |0> ⊗ |1> = |101>
print("|1>⊗|0>⊗|1> has its 1 at index",
      int(np.argmax(np.kron(np.kron(s1_e[1], s1_e[0]), s1_e[1]))), "= 4 + 0 + 1")

# ============================================================
# SITTING 1 CHECK QUESTIONS
#   (a) Three bits X2 X1 X0, ordered alphabetically. At which entry
#       of the 8-entry probability vector (counting from 1) does 110 sit?
#   (b) Two bits with p = (0.3, 0.2, 0.1, 0.4) for 00, 01, 10, 11.
#       Compute p_00 − Pr(X=0)·Pr(Y=0). (Nonzero means correlated.)
#   (c) Write (1/3, 2/3) ⊗ (1/4, 0, 3/4) as a list of 6 numbers.
# Replace each None with your answer, then run.
# ============================================================
my_1a = None        # an integer, e.g. 3
my_1b = None        # a number, e.g. 0.25
my_1c = None        # a list of 6 numbers, e.g. [0.1, 0, 0.2, 0.3, 0, 0.4]
SHOW_ANSWERS_1 = False

def s1_check(name, mine, key):
    if mine is None:
        print(name, ": not answered")
        return
    try:
        a = np.asarray(mine, dtype=float).ravel()
        b = np.asarray(key, dtype=float).ravel()
        ok = a.shape == b.shape and np.allclose(a, b, atol=5e-3)
    except (TypeError, ValueError):
        ok = False
    print(name, ":", "correct" if ok else "not yet, try again")

s1_key_a = 4 * 1 + 2 * 1 + 0 + 1    # index 4·a2 + 2·a1 + a0 = 6 (from 0), so entry 7 (from 1)
s1_Mb, s1_qb, s1_rb = s1_marginals([0.3, 0.2, 0.1, 0.4], 2, 2)
s1_key_b = s1_Mb[0, 0] - s1_qb[0] * s1_rb[0]
s1_key_c = np.kron([1/3, 2/3], [1/4, 0, 3/4])

show("Checking your sitting 1 answers")
s1_check("(a)", my_1a, s1_key_a)
s1_check("(b)", my_1b, s1_key_b)
s1_check("(c)", my_1c, s1_key_c)

if SHOW_ANSWERS_1:
    print("\nANSWER KEY")
    print("(a) 110 has index 4·1 + 2·1 + 0 = 6 counting from 0, so it is entry", s1_key_a)
    print("    order:", ["".join(map(str, t)) for t in s1_product([0, 1], repeat=3)])
    print("(b) Pr(X=0) = 0.3 + 0.2 =", round(s1_qb[0], 4), "  Pr(Y=0) = 0.3 + 0.1 =", round(s1_rb[0], 4))
    print("    p_00 − Pr(X=0)Pr(Y=0) = 0.3 −", round(s1_qb[0] * s1_rb[0], 4), "=", round(s1_key_b, 4),
          "-> nonzero, so X and Y are correlated")
    print("(c) [1/3·(1/4, 0, 3/4), 2/3·(1/4, 0, 3/4)] =", np.round(s1_key_c, 4))
    print("    = [1/12, 0, 1/4, 1/6, 0, 1/2]; entries add to", round(s1_key_c.sum(), 10))


# ============================================================
# SITTING 2
# ============================================================
# ============================================================
# SITTING 2: measuring and operating on probabilistic states
#            of two systems X (left) and Y (right)
# Ordering: the joint vector lists ab in the order 00, 01, 10, 11
#           (index 2a + b for bits).
# ============================================================
def s2_ket(label, dims=(2, 2)):
    # standard basis vector |ab> of the joint system, e.g. s2_ket("10")
    a, b = int(label[0]), int(label[1])
    v = np.zeros(dims[0] * dims[1])
    v[a * dims[1] + b] = 1
    return v

show("Step 1: Measuring all the systems")
pi1 = 0.15 * s2_ket("11") + 0.40 * s2_ket("00") + 0.25 * s2_ket("10") + 0.20 * s2_ket("01")
print("joint vector (00, 01, 10, 11):", pi1)
print("entries add to 1 ?", np.isclose(pi1.sum(), 1))
for k, lab in enumerate(["00", "01", "10", "11"]):
    print(f"Pr(X,Y = {lab}) = entry {k} = {pi1[k]:.2f}")
# a simulated measurement of both bits: pick an outcome with these probabilities
rng = np.random.default_rng(7)
counts = np.bincount(rng.choice(4, size=10000, p=pi1), minlength=4)
print("10000 simulated runs:", dict(zip(["00", "01", "10", "11"], counts.tolist())))
print("after outcome 10 the state is |10> =", s2_ket("10"))

show("Step 2: Measuring only X: marginal and conditional")
def s2_marginal_X(p, dims):
    # Pr(X = a) = sum over b of p_ab: reshape to rows a, columns b, sum each row
    return p.reshape(dims).sum(axis=1)

def s2_marginal_Y(p, dims):
    # Pr(Y = b) = sum over a of p_ab: sum each column
    return p.reshape(dims).sum(axis=0)

def s2_conditional_Y(p, dims, a):
    # Pr(Y = b | X = a) = p_ab / Pr(X = a): row a, divided by its own sum
    row = p.reshape(dims)[a]
    return row / row.sum()

# the source's example: X in {0,1}, Y in {1,2,3}; columns of the table are Y = 1, 2, 3
pi2 = np.array([1/2, 0, 1/12,      # X = 0
                1/12, 1/6, 1/6])   # X = 1
d2 = (2, 3)
print("table (rows X = 0, 1; columns Y = 1, 2, 3):\n", np.round(pi2.reshape(d2), 4))
print("Pr(X = 0), Pr(X = 1) =", np.round(s2_marginal_X(pi2, d2), 4), " (7/12, 5/12)")
print("Y given X = 0:", np.round(s2_conditional_Y(pi2, d2, 0), 4), " (6/7, 0, 1/7)")
print("Y given X = 1:", np.round(s2_conditional_Y(pi2, d2, 1), 4), " (1/5, 2/5, 2/5)")
# check: averaging the conditionals with weights Pr(X = a) gives back Y's marginal
pX = s2_marginal_X(pi2, d2)
avg = pX[0] * s2_conditional_Y(pi2, d2, 0) + pX[1] * s2_conditional_Y(pi2, d2, 1)
print("average of conditionals = marginal of Y ?", np.allclose(avg, s2_marginal_Y(pi2, d2)))
# the updated joint state after outcome X = 1 is |1> ⊗ |ψ_1>
print("joint state after X = 1:", np.round(np.kron([0, 1], s2_conditional_Y(pi2, d2, 1)), 4))
# the checkpoint distribution (two bits)
pcp = np.array([0.1, 0.3, 0.2, 0.4])
print("checkpoint: Pr(X = 1) =", round(s2_marginal_X(pcp, (2, 2))[1], 4),
      "  Pr(Y = 1 | X = 1) =", round(s2_conditional_Y(pcp, (2, 2), 1)[1], 4))

show("Step 3: Operations on the joint system")
def s2_is_stochastic(A):
    # nonnegative entries, every column adds to 1
    return bool(np.all(A >= -1e-12) and np.allclose(A.sum(axis=0), 1))

def s2_matrix_from_rule(rule):
    # column = input ab, row = output; rule(a, b) returns [(output label, probability), ...]
    A = np.zeros((4, 4))
    for a in (0, 1):
        for b in (0, 1):
            for out, p in rule(a, b):
                A[int(out, 2), 2 * a + b] += p
    return A

CNOT_XY = s2_matrix_from_rule(lambda a, b: [(f"{a}{a ^ b}", 1)])      # X control, Y target: b <- a XOR b
CNOT_YX = s2_matrix_from_rule(lambda a, b: [(f"{a ^ b}{b}", 1)])      # Y control, X target: a <- a XOR b
COPY_RAND = s2_matrix_from_rule(lambda a, b: [(f"{a}{a}", 0.5), (f"{b}{b}", 0.5)])  # Y:=X or X:=Y, 1/2 each
print("CNOT (X control):\n", CNOT_XY.astype(int))
print("CNOT (Y control):\n", CNOT_YX.astype(int))
print("random copy:\n", COPY_RAND)
print("all three stochastic ?", [s2_is_stochastic(A) for A in (CNOT_XY, CNOT_YX, COPY_RAND)])
# Qiskit agrees: X = qubit 1, Y = qubit 0, so "X controls Y" is cx(1, 0)
qc = QuantumCircuit(2)
qc.cx(1, 0)
print("Operator(cx(1, 0)) equals CNOT_XY ?", np.allclose(Operator(qc).data, CNOT_XY))
pin = np.array([0.1, 0.2, 0.3, 0.4])
print("input        :", pin)
print("CNOT_XY input:", CNOT_XY @ pin, " (entries of 10 and 11 swap)")
print("COPY_RAND in :", COPY_RAND @ pin)

show("Step 4: Tensor products of matrices")
M4 = np.array([[1, 1/2], [0, 1/2]])     # leave 0 alone; flip 1 to 0 with probability 1/2
N4 = np.array([[0, 1], [1, 0]])         # NOT
MN = np.kron(M4, N4)                    # block (a, b) is M[a, b] * N
print("M ⊗ N =\n", MN)
# entry rule: <ac| M⊗N |bd> = <a|M|b> <c|N|d>, row index 2a + c, column index 2b + d
a, c, b, d = 0, 1, 1, 0
print(f"<{a}{c}|M⊗N|{b}{d}> =", MN[2 * a + c, 2 * b + d], "  M[a,b]·N[c,d] =", M4[a, b] * N4[c, d])
u, v = np.array([0.6, 0.4]), np.array([0.3, 0.7])
print("M u =", M4 @ u, "  N v =", N4 @ v)
print("(M⊗N)(u⊗v) =", np.round(MN @ np.kron(u, v), 4))
print("(Mu)⊗(Nv)  =", np.round(np.kron(M4 @ u, N4 @ v), 4))
# Qiskit's Operator(A).tensor(B) is A ⊗ B (B acts on qubit 0 = Y)
print("Operator(M).tensor(N) equals np.kron(M, N) ?", np.allclose(Operator(M4).tensor(Operator(N4)).data, MN))
# checkpoint matrices
Mc, Nc = np.array([[0.9, 0.2], [0.1, 0.8]]), np.array([[0.7, 0.4], [0.3, 0.6]])
print("checkpoint <10|M⊗N|01> =", round(np.kron(Mc, Nc)[2, 1], 4))

show("Step 5: Independent operations are tensor products")
def s2_realign(A, dX=2, dY=2):
    # R[(a,b), (c,d)] = A[(a,c), (b,d)]: row (a,b) of R is block (a,b) of A, flattened
    return A.reshape(dX, dY, dX, dY).transpose(0, 2, 1, 3).reshape(dX * dX, dY * dY)

def s2_is_tensor(A, dX=2, dY=2):
    # A = M ⊗ N  exactly when all blocks are multiples of one matrix, i.e. rank(R) <= 1
    return np.linalg.matrix_rank(s2_realign(A, dX, dY), tol=1e-9) <= 1

def s2_split(A, dX=2, dY=2):
    # recover stochastic M, N with A = M ⊗ N (assumes s2_is_tensor(A) and A stochastic)
    R = s2_realign(A, dX, dY)
    k = np.argmax(np.abs(R).sum(axis=1))          # a nonzero block
    N = R[k].reshape(dY, dY)
    N = N / N.sum(axis=0)[0]                       # scale so N's columns add to 1
    M = np.array([[np.sum(R[i * dX + j]) / dY for j in range(dX)] for i in range(dX)])
    return M, N

RESET0 = np.array([[1, 1], [0, 0]])
I2, NOT = np.eye(2), np.array([[0, 1], [1, 0]])
print("reset X ⊗ I:\n", np.kron(RESET0, I2).astype(int))
print("tensor of stochastic is stochastic ?", s2_is_stochastic(MN), s2_is_stochastic(np.kron(RESET0, I2)))
FLIP_BOTH = 0.5 * np.eye(4) + 0.5 * np.kron(NOT, NOT)      # flip both bits together with prob 1/2
FLIP_EACH = np.kron(0.5 * I2 + 0.5 * NOT, 0.5 * I2 + 0.5 * NOT)   # flip each bit on its own coin
for name, A in [("M ⊗ NOT", MN), ("reset ⊗ I", np.kron(RESET0, I2)), ("CNOT_XY", CNOT_XY),
                ("random copy", COPY_RAND), ("flip both together", FLIP_BOTH), ("flip each alone", FLIP_EACH)]:
    print(f"{name:20s} rank of realigned matrix = {np.linalg.matrix_rank(s2_realign(A), tol=1e-9)}"
          f"   tensor product ? {s2_is_tensor(A)}")
print("blocks of CNOT_XY, flattened (rows of R):\n", s2_realign(CNOT_XY).astype(int))
# correlation test: X uniform, Y = 0 (independent input)
p_ind = np.kron([0.5, 0.5], [1, 0])
out = CNOT_XY @ p_ind
print("CNOT on", p_ind, "->", out, "  still a product ?",
      np.allclose(out, np.kron(s2_marginal_X(out, (2, 2)), s2_marginal_Y(out, (2, 2)))))

# ============================================================
# SITTING 2 CHECK QUESTIONS
#   (a) X is a bit, Y has states {0, 1, 2}. The joint probabilities, ordered
#       00, 01, 02, 10, 11, 12, are  [0.1, 0.2, 0.1, 0.3, 0.1, 0.2].
#       Measure X alone and get 1. What is the probability vector of Y now?
#       Give it as a list [Pr(Y=0|X=1), Pr(Y=1|X=1), Pr(Y=2|X=1)].
#   (b) Two bits in the state [0.1, 0.2, 0.3, 0.4] (order 00, 01, 10, 11).
#       Apply CNOT with Y as control and X as target, then measure X alone.
#       Pr(X = 1) = ?
#   (c) Is this stochastic matrix a tensor product M ⊗ N of two 2x2 matrices?
#           [[0.6, 0.3, 0.4, 0.2],
#            [0.0, 0.3, 0.0, 0.2],
#            [0.4, 0.2, 0.6, 0.3],
#            [0.0, 0.2, 0.0, 0.3]]          True / False
# ============================================================
my_2a = None
my_2b = None
my_2c = None

show("Checking your sitting 2 answers")
p_2a = np.array([0.1, 0.2, 0.1, 0.3, 0.1, 0.2])
ans_2a = s2_conditional_Y(p_2a, (2, 3), 1)
p_2b = np.array([0.1, 0.2, 0.3, 0.4])
ans_2b = s2_marginal_X(CNOT_YX @ p_2b, (2, 2))[1]
A_2c = np.array([[0.6, 0.3, 0.4, 0.2],
                 [0.0, 0.3, 0.0, 0.2],
                 [0.4, 0.2, 0.6, 0.3],
                 [0.0, 0.2, 0.0, 0.3]])
ans_2c = bool(s2_is_tensor(A_2c))
if my_2a is None:
    print("(a) : not answered")
else:
    m = np.array(my_2a, dtype=float)
    print("(a) :", "correct" if m.shape == ans_2a.shape and np.allclose(m, ans_2a, atol=1e-3) else "not yet, try again")
print("(b) :", "not answered" if my_2b is None else ("correct" if np.isclose(my_2b, ans_2b, atol=1e-3) else "not yet, try again"))
print("(c) :", "not answered" if my_2c is None else ("correct" if my_2c == ans_2c else "not yet, try again"))

SHOW_ANSWERS_2 = False

if SHOW_ANSWERS_2:
    show("Sitting 2 answer key")
    print("(a) row X = 1 of the table is [0.3, 0.1, 0.2]; Pr(X = 1) = 0.3 + 0.1 + 0.2 =", round(s2_marginal_X(p_2a, (2, 3))[1], 4))
    print("    divide the row by 0.6:", np.round(ans_2a, 4), " = [1/2, 1/6, 1/3]")
    print("(b) CNOT (Y control): 00->00, 01->11, 10->10, 11->01")
    print("    new vector =", CNOT_YX @ p_2b, " (the 0.2 of 01 moves to 11, the 0.4 of 11 moves to 01)")
    print("    Pr(X = 1) = entry 10 + entry 11 = 0.3 + 0.2 =", round(ans_2b, 4))
    print("(c) True. The blocks are 0.6·N, 0.4·N, 0.4·N, 0.6·N with N = [[1, 0.5], [0, 0.5]]")
    print("    rank of the realigned matrix =", np.linalg.matrix_rank(s2_realign(A_2c), tol=1e-9))
    M_2c, N_2c = s2_split(A_2c)
    print("    M =", M_2c.tolist(), "  N =", N_2c.tolist())
    print("    np.kron(M, N) reproduces the matrix ?", np.allclose(np.kron(M_2c, N_2c), A_2c))


# ============================================================
# SITTING 3
# ============================================================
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


# ============================================================
# SITTING 4
# ============================================================
# ============================================================
# SITTING 4: measuring quantum states of multiple systems
# (runs after setup.py; defines everything it uses, names start with s4_)
# Convention: |x y> has X on the LEFT and Y on the RIGHT, index 2x + y.
# In Qiskit the RIGHT-most factor is qubit 0, so Y = qubit 0 and X = qubit 1.
# ============================================================
from qiskit.quantum_info import random_unitary

def s4_fmt(v, nd=4):
    # print a vector of amplitudes without "+0.j" clutter
    v = np.round(np.asarray(v, dtype=complex), nd) + 0.0      # + 0.0 turns -0.0 into 0.0
    return "[" + ", ".join(f"{z.real + 0.0:+.{nd}f}" if z.imag == 0
                           else f"{z.real + 0.0:+.{nd}f}{z.imag + 0.0:+.{nd}f}j" for z in v) + "]"

def s4_grid(psi, dX=2, dY=2):
    # reshape the amplitudes into a table: row a = value of X, column b = value of Y
    # (works because the index of |a b> is dY*a + b)
    return np.asarray(psi, dtype=complex).reshape(dX, dY)

show("Step 1: Measuring every system in the standard basis\n        Pr(ab) = |<ab|ψ>|²")
# the 'suits' example: (3/5)|0>|♡> − (4i/5)|1>|♠>  ->  probabilities 9/25 and 16/25
print("suits example:", round(abs(3/5)**2, 4), round(abs(-4j/5)**2, 4), " (= 9/25, 16/25)")

# running example: |ψ> = (1/√2)|00> − (1/√6)|01> + (i/√6)|10> + (1/√6)|11>
s4_psi = np.array([1/np.sqrt(2), -1/np.sqrt(6), 1j/np.sqrt(6), 1/np.sqrt(6)])
print("|ψ> amplitudes [00, 01, 10, 11] =", s4_fmt(s4_psi))
print("Pr(ab) = |α_ab|²                  =", np.round(np.abs(s4_psi)**2, 4), " sum =", round(np.sum(np.abs(s4_psi)**2), 4))

# step 1 checkpoint (predict first): |χ> = (1/3)|00> + (2/3)|01> − (2i/3)|11>,  Pr(11) = ?
s4_chi = np.array([1/3, 2/3, 0, -2j/3])
print("|χ> norm² =", round(np.sum(np.abs(s4_chi)**2), 4), "   Pr(11) = |−2i/3|² =", round(abs(s4_chi[3])**2, 4), " (= 4/9)")

# Qiskit agrees; the dictionary keys are written 'xy' (X left, Y right)
s4_sv = Statevector(s4_chi)
print("Qiskit probabilities_dict():", {str(k): round(float(v), 4) for k, v in s4_sv.probabilities_dict().items()})

show("Step 2: Measuring only X (the left system)\n        Pr(X=a) = || |φ_a> ||²,  then Y is in |φ_a>/|| |φ_a> ||")
G = s4_grid(s4_psi)            # row 0 = |φ_0>,  row 1 = |φ_1>
for a in (0, 1):
    phi = G[a]                 # |φ_a> = Σ_b α_ab |b>
    p = np.linalg.norm(phi)**2
    print(f"|φ_{a}> = {s4_fmt(phi)}   Pr(X={a}) = {p:.4f}   Y afterwards = {s4_fmt(phi / np.sqrt(p))}")
# step 2 checkpoint: Pr(X=0) = 2/3 and Y afterwards = (√3/2)|0> − (1/2)|1>

# Qiskit: X is qubit 1, so the partial distribution of X is probabilities([1])
s4_sv = Statevector(s4_psi)
print("Qiskit probabilities([1]) (X)  =", np.round(s4_sv.probabilities([1]), 4))
s4_sv.seed(7)                  # fix the random outcome so this output is reproducible
s4_out, s4_after = s4_sv.measure([1])
print("Qiskit measure([1]) -> outcome", s4_out, "  state after:", s4_fmt(s4_after.data))
display(s4_after.draw("latex"))

show("Step 3: Measuring only Y (the right system)\n        group by the right symbol: |ψ> = Σ_b |ψ_b> ⊗ |b>")
for b in (0, 1):
    col = G[:, b]              # column b of the table = the X-part that goes with Y = b
    p = np.linalg.norm(col)**2
    print(f"Y={b}: X-part {s4_fmt(col)}   Pr(Y={b}) = {p:.4f}   X afterwards = {s4_fmt(col / np.sqrt(p))}")
print("Qiskit probabilities([0]) (Y)  =", np.round(s4_sv.probabilities([0]), 4))

# consistency: measure X, then Y, gives the same joint numbers as measuring both at once
for a in (0, 1):
    pX = np.linalg.norm(G[a])**2
    yafter = G[a] / np.sqrt(pX)
    print(f"Pr(X={a}) × Pr(Y=b | X={a}) =", np.round(pX * np.abs(yafter)**2, 4), "  vs |α_ab|² =", np.round(np.abs(G[a])**2, 4))

# step 3 checkpoint (predict first): |χ> from step 1, Pr(Y=1) = ?
Gc = s4_grid(s4_chi)
print("|χ>: Pr(Y=1) =", round(np.linalg.norm(Gc[:, 1])**2, 4), " X afterwards =", s4_fmt(Gc[:, 1] / np.linalg.norm(Gc[:, 1])), " = |−i> (up to rounding)")

show("Step 4: Y on its own has no state vector\n        e.g. Y of Φ+ is a 50/50 mixture")
# the tempting 'marginal' vector Σ_ab α_ab |b> is not a unit vector in general
s4_naive = G.sum(axis=0)       # add the rows: Σ_a α_ab for each b
print("Σ_a α_ab |b> for |ψ> =", s4_fmt(s4_naive), "  norm² =", round(np.linalg.norm(s4_naive)**2, 4), " (not 1)")

# Φ+ = (|00> + |11>)/√2: measure only Y (qubit 0) many times
s4_phi = Statevector([1, 0, 0, 1] / np.sqrt(2))
print("Φ+: Pr(Y=0), Pr(Y=1) =", np.round(s4_phi.probabilities([0]), 4))
s4_phi.seed(2026)              # fixed seed: same counts every run
print("1000 shots, Y only:", {str(k): int(v) for k, v in s4_phi.sample_counts(1000, qargs=[0]).items()})

# the tempting vector for Φ+ is Σ_a α_ab|b> = (|0> + |1>)/√2 = |+>, and H|+> = |0>.
# step 4 checkpoint (predict first): apply H to Y only, then measure Y 1000 times. How many 0s?
s4_H = Operator(np.array([[1, 1], [1, -1]]) / np.sqrt(2))
s4_phiH = s4_phi.evolve(s4_H, qargs=[0])  # H on qubit 0 = Y
print("(I ⊗ H)Φ+ =", s4_fmt(s4_phiH.data), "  Pr(Y=0) =", round(s4_phiH.probabilities([0])[0], 4))
s4_phiH.seed(5)
print("1000 shots after H, Y only:", {str(k): int(v) for k, v in s4_phiH.sample_counts(1000, qargs=[0]).items()},
      "  (|+> would give all 1000 zeros)")

# if Y had its own state |v>, some unitary U would send |v> to |0> and give Pr(0) = 1.
# For Φ+, every U on Y gives Pr(Y=0) = 1/2:
for seed in (1, 2, 3):
    U = random_unitary(2, seed=seed)
    out = s4_phi.evolve(U, qargs=[0])       # apply U to qubit 0 = Y only
    print(f"random U #{seed}: Pr(Y=0) after U =", round(out.probabilities([0])[0], 4))

show("Step 5: Three or more systems\n        split into 'measured' and 'not measured', then as before")
# GHZ = (|000> + |111>)/√2;  W = (|001> + |010> + |100>)/√3.  Labels are 'x2 x1 x0'; qubit 0 = x0 (right)
s4_ghz = Statevector.from_label("000") / np.sqrt(2) + Statevector.from_label("111") / np.sqrt(2)
s4_w = Statevector(np.array([0, 1, 1, 0, 1, 0, 0, 0]) / np.sqrt(3))
print("GHZ: Pr(leftmost X2 = 0, 1) =", np.round(s4_ghz.probabilities([2]), 4))
print("W  : Pr(leftmost X2 = 0, 1) =", np.round(s4_w.probabilities([2]), 4))

# numpy: rows = value of X2 (leftmost), columns = the 4 amplitudes of (X1 X0)
Wg = s4_grid(s4_w.data, 2, 4)
for a in (0, 1):
    p = np.linalg.norm(Wg[a])**2
    print(f"W, X2={a}: Pr = {p:.4f}   (X1 X0) afterwards [00,01,10,11] = {s4_fmt(Wg[a] / np.sqrt(p))}")
# step 5 checkpoint: X2 = 0 leaves (X1 X0) in (|01> + |10>)/√2 = |Ψ+>, amplitude of |01> = 0.7071

# the Qiskit lesson's example: measure qubit 0 of W, then qubits 0 and 1
s4_w.seed(11)
r, st = s4_w.measure([0])
print("W.measure([0])    -> outcome", r)
display(st.draw("latex"))
s4_w.seed(11)
r, st = s4_w.measure([0, 1])
print("W.measure([0, 1]) -> outcome", r, " (written 'x1 x0')")
display(st.draw("latex"))

# ============================================================
# SITTING 4 CHECK QUESTIONS
#   (a) |ψ> = (1/2)|00> + (i/2)|01> + (1/√2)|11>.  Measure only Y (the right system).
#       Pr(Y=1) = ?   and the state of (X, Y) afterwards as 4 amplitudes
#       [amp00, amp01, amp10, amp11]   (write i as 1j, √3 as np.sqrt(3))
#   (b) |γ> = (1/2)|000> + (1/√2)|011> + (1/(2√2))|101> − (1/(2√2))|110>  (labels x2 x1 x0).
#       Measure only the middle system X1 and get 1. What state are (X2, X0) left in?
#       Give 4 amplitudes [amp00, amp01, amp10, amp11] in the order x2 x0.
#   (c) For the same |γ>, Qiskit's  gamma.probabilities_dict([0, 2])  has a key '10'.
#       What probability goes with '10'?
# ============================================================
my_4a_p = None
my_4a_state = None
my_4b = None
my_4c = None

show("Checking your sitting 4 answers")
def s4_same_state(mine, ans):
    # True if mine is a unit vector equal to ans up to a global phase
    m = np.array(mine, dtype=complex).ravel()
    return m.shape == ans.shape and np.isclose(np.linalg.norm(m), 1, atol=1e-3) and np.isclose(abs(np.vdot(ans, m)), 1, atol=1e-3)

s4_a = Statevector([1/2, 1j/2, 0, 1/np.sqrt(2)])
ans_4a_p = s4_a.probabilities([0])[1]                       # Y = qubit 0
ans_4a_state = s4_a.data * np.array([0, 1, 0, 1]) / np.sqrt(ans_4a_p)
s4_g = Statevector(np.array([1/2, 0, 0, 1/np.sqrt(2), 0, 1/(2*np.sqrt(2)), -1/(2*np.sqrt(2)), 0]))
Gg = s4_g.data.reshape(2, 2, 2)                              # indices [x2, x1, x0]
ans_4b = Gg[:, 1, :].ravel() / np.linalg.norm(Gg[:, 1, :])   # keep x1 = 1, order x2 x0
ans_4c = s4_g.probabilities_dict([0, 2])["10"]
print("(a) p     :", "not answered" if my_4a_p is None else ("correct" if np.isclose(my_4a_p, ans_4a_p, atol=1e-3) else "not yet, try again"))
print("(a) state :", "not answered" if my_4a_state is None else ("correct (a global phase is fine)" if s4_same_state(my_4a_state, ans_4a_state) else "not yet, try again"))
print("(b)       :", "not answered" if my_4b is None else ("correct (a global phase is fine)" if s4_same_state(my_4b, ans_4b) else "not yet, try again"))
print("(c)       :", "not answered" if my_4c is None else ("correct" if np.isclose(my_4c, ans_4c, atol=1e-3) else "not yet, try again"))

SHOW_ANSWERS_4 = False

if SHOW_ANSWERS_4:
    show("Sitting 4 answer key")
    print("(a) group by Y: |ψ> = ((1/2)|0>)|0> + ((i/2)|0> + (1/√2)|1>)|1>")
    print("    Pr(Y=1) = |i/2|² + |1/√2|² = 1/4 + 1/2 =", round(ans_4a_p, 4), " = 3/4")
    print("    state = ((i/2)|01> + (1/√2)|11>) / √(3/4) = (i/√3)|01> + √(2/3)|11>")
    print("          =", s4_fmt(ans_4a_state))
    print("(b) terms with x1 = 1: (1/√2)|011> and −(1/(2√2))|110>;  Pr(X1=1) = 1/2 + 1/8 =",
          round(s4_g.probabilities([1])[1], 4), " = 5/8")
    print("    (X2, X0) afterwards = ((1/√2)|01> − (1/(2√2))|10>)/√(5/8) = (2/√5)|01> − (1/√5)|10>")
    print("          =", s4_fmt(ans_4b))
    print("(c) qargs [0, 2]: the key is written 'q2 q0' (the LAST qarg is the LEFT character),")
    print("    so '10' means X2 = 1, X0 = 0: only |110> contributes, |−1/(2√2)|² = 1/8 =", round(ans_4c, 4))
    print("    (reading '10' as X0 = 1, X2 = 0 would pick |011> and give 1/2: the ordering trap)")
    print("    full dictionary:", {str(k): round(float(v), 4) for k, v in s4_g.probabilities_dict([0, 2]).items()})


# ============================================================
# SITTING 5
# ============================================================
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
