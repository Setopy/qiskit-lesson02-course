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
