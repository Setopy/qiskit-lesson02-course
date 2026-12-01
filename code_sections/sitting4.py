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
