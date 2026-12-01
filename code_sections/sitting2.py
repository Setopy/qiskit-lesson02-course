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
