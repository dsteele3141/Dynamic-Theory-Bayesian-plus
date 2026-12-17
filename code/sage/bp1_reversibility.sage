#!/usr/bin/env sage
# bp1_reversibility - DT-Bayesian-plus stage S1: why reversible route-3 motion (gamma = 0) is quantum,
#   not classical
#
# Source (primary): the routes chart (route 3, P = 0 with P the pressure in P dV: mechanics and EM,
#   reversible when not coupled to a thermal medium, gamma = 0); gateway 5 quantum condition (gateway_london_quantisation.sage [C1]: discrete
#   levels, forward holonomy); the finalised theory's identification (iii), the imaginary Weyl
#   gauge coupling phi_i = i alpha_i; interpretations register Interps 2, 4, 24, 26;
#   bp3_belavkin_kalman [K4] (Hamiltonian predict step has tr A = 0).
# Context (standard): generalised probability theories (convex state spaces, pure = extreme
#   states); Hardy 2001 (axiom 5, continuity of reversible transformations between pure states, is
#   the axiom that separates quantum from classical); Dakic & Brukner 2009/11 and Masanes & Muller
#   2011 (local tomography fixes the Bloch-ball dimension at 3); Wootters 1990 / Araki 1980 (real
#   and quaternionic QM fail local tomography); Shannon and von Neumann entropy.
#
# Inputs:
#   context        - the above; finite-dimensional state spaces.
#   identification - (iii) imaginary gauge coupling (complex phase); route 3 (routes chart);
#                    discrete outcomes from the quantum condition.
#   ansatz         - none.
#   assumption     - uncoupled route-3 motion (gamma = 0) is reversible and has nontrivial continuous
#                    dynamics (pure states move); the finite readout probabilities form the complete
#                    classical state; independent phases per outcome (SM Table S2).
#
# Results:
#   [R1] Classical reversibility = permutation: a stochastic map with a stochastic inverse permutes
#        the vertices (n = 2 exhaustively on a grid; general n in Lean BP1 monomial_col /
#        unit_col); a mixing map has a non-stochastic inverse.
#   [R2] A finite group admits no nontrivial one-parameter group: g^|G| = 1 for every g in S2, S3,
#        S4, and phi(t) = phi(t/|G|)^|G| = 1 (general in Lean). So reversible classical dynamics
#        on a finite simplex is frozen.
#   [R3] Classical motion costs entropy: any continuous path from one vertex to another passes
#        the uniform mixture (entropy ln 2) (IVT; Lean classical_path_mixes). The escape is
#        infinite capacity: Hamiltonian flow on a continuous phase space is reversible (tr A = 0),
#        so finiteness (the quantum condition) is what makes the argument bite.
#   [R4] The qubit moves: exp(-i sigma_x t/2) carries |0> to |1> continuously, stays pure
#        (Tr rho^2 = 1, entropy 0) and preserves every state's spectrum (reversible).
#   [R5] gamma > 0 (dephasing) turns the same motion classical: dephasing the rotating state gives entropy
#        h(cos^2(t/2)) > 0, peaking at ln 2 at t = pi/2 -- the record that motion writes.
#   [R6] Field: comparing parameter counts of the real, complex and quaternionic matrix families,
#        local tomography K(NM) = K(N) K(M) holds for complex Hermitian state spaces and fails for
#        real (too few global parameters) and quaternionic (too many); Bloch balls of dimension
#        2, 3, 5.
#   [R7] DT's identification (iii) supplies the complex phase: the imaginary Weyl connection
#        i alpha gives the factor exp(i oint alpha), of modulus 1 for every real loop integral
#        (compact U(1), norm-preserving, reversible) and closing at integer winding; a real
#        coupling rescales the norm by exp(oint alpha) (non-compact, probability not conserved).

from sage.all import *
import itertools


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e).simplify_full()
    if bool(e == 0):
        return True
    return bool(e.canonicalize_radical().simplify_full() == 0)


print("=" * 70)
print("bp1_reversibility.sage  (DT-Bayesian-plus, stage S1)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[R1] Classical reversible maps are permutations")


def stochastic(Mx):
    return all(e >= 0 for e in Mx.list()) and all(sum(Mx.column(j)) == 1 for j in range(Mx.ncols()))


grid = [QQ(i) / 20 for i in range(21)]
rev2 = []
for a in grid:
    for b in grid:
        M2 = matrix(QQ, [[1 - a, b], [a, 1 - b]])
        if M2.det() != 0 and stochastic(M2.inverse()):
            rev2.append((a, b))
ok("n = 2 (441 grid maps): the only stochastic maps with stochastic inverses are identity and swap",
   sorted(rev2) == [(0, 0), (1, 1)])
perms3 = [matrix(QQ, 3, 3, lambda i, j: 1 if s[j] == i else 0) for s in itertools.permutations(range(3))]
ok("n = 3: all 6 permutation matrices are reversible (inverse stochastic)",
   all(stochastic(Pm.inverse()) for Pm in perms3))
Mmix = matrix(QQ, [[QQ(2) / 3, QQ(1) / 6, QQ(1) / 6], [QQ(1) / 6, QQ(2) / 3, QQ(1) / 6], [QQ(1) / 6, QQ(1) / 6, QQ(2) / 3]])
ok("n = 3: a mixing (doubly stochastic, non-permutation) map has an inverse with negative entries",
   stochastic(Mmix) and not stochastic(Mmix.inverse()) and min(Mmix.inverse().list()) < 0)

# ---------------------------------------------------------------------------
print("\n[R2] No continuous one-parameter group in a finite group")
for n in (2, 3, 4):
    G = SymmetricGroup(n)
    ok("S%d: g^|G| = e for all %d elements, so phi(t) = phi(t/|G|)^|G| = e for every t" % (n, G.order()),
       all((g ** G.order()).is_one() for g in G))
print("  => reversible (entropy-free) dynamics on a finite classical state space is frozen.")

# ---------------------------------------------------------------------------
print("\n[R3] Classical motion costs entropy; the infinite-capacity escape")
t = var("t")
assume(t > 0)


def H2(p0):
    return -(p0 * log(p0) + (1 - p0) * log(1 - p0))


path = (1 + cos(pi * t)) / 2                       # a continuous path e1 -> e2 on t in [0, 1]
ok("example path passes p = 1/2 at t = 1/2 (IVT, general in Lean classical_path_mixes)",
   zero(path.subs({t: QQ(1) / 2}) - QQ(1) / 2))
ok("entropy there is ln 2 (the uniform mixture): pure -> maximally mixed on the way",
   zero(H2(QQ(1) / 2) - log(2)))
xq, pq, h1, h2, h3 = var("xq pq h1 h2 h3")
Hq = h1 * xq ** 2 + h2 * pq ** 2 + h3 * xq * pq
vel = vector(SR, [diff(Hq, pq), -diff(Hq, xq)])                  # Hamilton's equations
Aq = matrix(SR, [[diff(v, xq), diff(v, pq)] for v in vel])
ok("escape: Hamilton's equations for any quadratic H give tr A = 0 (Liouville: reversible, yet points move)",
   zero(Aq.trace()) and not Aq.is_zero())
print("  => the argument needs FINITE capacity. In DT that is the quantum condition (gateway 5).")

# ---------------------------------------------------------------------------
print("\n[R4] The qubit moves continuously, reversibly, with zero entropy")
sx = matrix(SR, [[0, 1], [1, 0]])
U = matrix(SR, [[cos(t / 2), -I * sin(t / 2)], [-I * sin(t / 2), cos(t / 2)]])   # exp(-i sx t/2)
ok("U(t) = exp(-i sigma_x t/2) is unitary for all t", all(zero(e) for e in (U.conjugate_transpose() * U - 1).list()))
ok("U(t) solves dU/dt = -(i/2) sigma_x U (continuous one-parameter group)",
   all(zero(e) for e in (diff(U, t) + I / 2 * sx * U).list()))
psi0 = vector(SR, [1, 0])
psit = U * psi0
rho = psit.column() * psit.conjugate().row()
ok("|0> -> |1> at t = pi (up to phase): pure states are connected", zero(abs(psit.subs({t: pi})[1]) - 1))
ok("purity Tr rho(t)^2 = 1 for all t: entropy 0 throughout the motion",
   zero((rho * rho).trace() - 1))
lam = var("lam")
rho_mix = matrix(SR, [[QQ(3) / 4, 0], [0, QQ(1) / 4]])
rho_mix_t = U * rho_mix * U.conjugate_transpose()
ok("a mixed state's spectrum (hence von Neumann entropy) is invariant: reversible",
   zero(rho_mix_t.charpoly(lam) - rho_mix.charpoly(lam)))

# ---------------------------------------------------------------------------
print("\n[R5] gamma > 0: dephasing turns the same motion into an entropy-producing classical one")
deph = matrix(SR, [[rho[0, 0], 0], [0, rho[1, 1]]])
p0t = deph[0, 0].simplify_full()
ok("dephased state = diag(cos^2(t/2), sin^2(t/2))", zero(p0t - cos(t / 2) ** 2))
ok("its entropy at t = pi/2 is ln 2 (maximum): the classical shadow passes the uniform mixture",
   zero(H2(p0t.subs({t: pi / 2})) - log(2)))
ok("entropy > 0 strictly inside (0, pi) (sampled t = pi/6, pi/3, 2pi/3, 5pi/6)",
   all(H2(p0t.subs({t: s})).n() > 0.1 for s in (pi / 6, pi / 3, 2 * pi / 3, 5 * pi / 6)))
print("  => the same continuous motion is entropy-free at gamma = 0 and writes entropy at gamma > 0.")

# ---------------------------------------------------------------------------
print("\n[R6] Local tomography selects the complex numbers")
Nn, Mn = var("Nn Mn")


def K(N, f):                                     # real parameters of an N x N Hermitian matrix over a field of dimension f
    return N + N * (N - 1) / 2 * f


ok("complex (f = 2): K(N) = N^2 and K(N M) = K(N) K(M) identically", zero(K(Nn, 2) - Nn ** 2) and zero(K(Nn * Mn, 2) - K(Nn, 2) * K(Mn, 2)))
ok("real (f = 1): K(NM) - K(N)K(M) = NM(N-1)(M-1)/4 > 0 (composites have global parameters)",
   zero(K(Nn * Mn, 1) - K(Nn, 1) * K(Mn, 1) - Nn * Mn * (Nn - 1) * (Mn - 1) / 4))
ok("quaternionic (f = 4): K(N)K(M) - K(NM) = 2NM(N-1)(M-1) > 0 (local parameters exceed the composite)",
   zero(K(Nn, 4) * K(Mn, 4) - K(Nn * Mn, 4) - 2 * Nn * Mn * (Nn - 1) * (Mn - 1)))
ok("numerically for N, M = 2..6: equality only for f = 2",
   all((K(a, f) * K(b, f) == K(a * b, f)) == (f == 2) for a in range(2, 7) for b in range(2, 7) for f in (1, 2, 4)))
ok("bit state spaces are balls of dimension K(2) - 1 = 2 (real), 3 (complex), 5 (quaternionic)",
   [K(2, f) - 1 for f in (1, 2, 4)] == [2, 3, 5])

# ---------------------------------------------------------------------------
print("\n[R7] DT identification (iii): the imaginary gauge coupling gives a compact phase")
al = var("al", domain="real")
ok("connection i alpha: |exp(i oint alpha)| = 1 for every real loop integral (U(1), norm-preserving)",
   zero(abs(exp(I * al)) - 1))
ok("real connection alpha: |exp(oint alpha)| = exp(oint alpha) != 1 for oint alpha != 0 (R+, norm not conserved)",
   zero(abs(exp(al)) - exp(al)) and bool(exp(QQ(1)).n() != 1))
ok("closure at integer winding (oint = 2 pi N) holds only for the compact phase",
   zero(exp(2 * pi * I * 3) - 1) and bool(exp(2 * pi * 3).n() != 1))
print("  => (iii) makes the reversible gauge group U(1): with complex amplitudes, [R6] then makes")
print("     composites locally tomographic automatically, instead of adopting local tomography.")

print("\nAll checks passed.")
