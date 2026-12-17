#!/usr/bin/env sage
# bp6_covariance_homogeneity - DT-Bayesian-plus stage S7a: reducing covariance and homogeneity to
#   DT premises
#
# Source (primary): route 3 (P = 0, P the pressure; mechanics: kinetic energy + applied potentials, the first-law
#   work term; SR-EM N1 Newtonian limit); gateway 5 (Schrodinger QM, finite levels from the quantum
#   condition); identification (iii) (the potential's phase exp(-i V t) is the per-outcome Weyl
#   phase); Paper A row 3 (kT KL = excess free energy; second law); bp5 [F6] (reversible maps are
#   isometries of a monotone metric); bp5b [N4] (U(N)-invariant metric is unique = Fubini-Study).
# Context (standard): quantum controllability (Lie-algebra rank condition; Ramakrishna et al. 1995,
#   Schirmer et al. 2001); data-processing inequality; Wootters 1981 / Braunstein-Caves 1994
#   (Fubini-Study distance = maximal statistical distance over measurements).
#
# Inputs:
#   context        - the above.
#   identification - (iii); uncoupled route-3 motion (gamma = 0) is reversible; Paper A's kT KL =
#                    excess free energy (derived there, imported here).
#   identification - (P1a) route-3 mechanics has kinetic energy and an applied potential;
#                    (P3) the state metric is the maximal statistical (Bhattacharyya, quarter-
#                    Fisher) distance over measurements (the operational reading of DT's stability
#                    metric for states).
#   assumption     - (P1b) the control representation: independently available diagonal phase
#                    generators and connected linear hopping on complex amplitudes, used as
#                    SEPARATE linear generators (H1 does not evolve under one fixed sum);
#                    the second law read as contraction of distinguishability under admissible
#                    maps (C1 tests classical stochastic maps; the phase-sensitive case is assumed);
#                    (P2) every measurement is a readout after a reversible evolution: an
#                    operational premise, illustrated in bp15-bp16 for potential and dipole
#                    couplings (up to multipole corrections).
#   (Classes as in SM Table S2, revised 2026-12-17 after Codex review v3; comments only.)
#
# Results:
#   [H1] HOMOGENEITY from mechanics: potentials (diagonal phases = (iii)) + kinetic hopping
#        generate u(N) (Lie dimension N^2) on chains and rings, N = 3..6. Potentials alone: dim N
#        (abelian; probabilities frozen, the classical case of bp1); kinetic alone: dim 1; ONE
#        generic fixed potential + kinetic already gives N^2; V = 0 does not.
#   [H2] So the reversible group contains U(N): transitive on pure states, and every sub-bit's
#        SU(2) acts with the other outcomes untouched -- bp5b's subspace homogeneity.
#   [C1] Second law = monotonicity: random stochastic maps never increase KL or the
#        Bhattacharyya (Fisher) distance; equilibrium-preserving maps lower the free energy
#        kT KL(p||pi); permutations preserve both.
#   [C2] Operational state metric: max over measurements of the Bhattacharyya angle = arccos
#        |<psi|chi>| = Fubini-Study distance (random bases never exceed; the basis through psi
#        attains it).
#   [C3] Vertex lemma: for any metric (1/4) Fisher + G with G >= 0 (FS or bp5b's rival), the
#        distance from outcome e_i to psi is arccos sqrt(p_i): the real-slice path attains it,
#        perturbed paths are longer.
#   [C4] COVARIANCE derived: measuring basis b_i = W^dag e_i means evolving by W (from the
#        mechanics) then reading position; then p(b_i|psi) = cos^2 d(b_i, psi), and
#        p(U chi|U psi) = p(chi|psi) for U from the dynamics (numerical geodesics).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


print("=" * 70)
print("bp6_covariance_homogeneity.sage  (DT-Bayesian-plus: deriving the two assumptions)")
print("=" * 70)


def lie_dim(gens, n):
    def realvec(M):
        return vector(QQ, [QQ(z.real()) for z in M.list()] + [QQ(z.imag()) for z in M.list()])
    V = VectorSpace(QQ, 2 * n * n)
    span = V.subspace([])
    basis = []
    frontier = list(gens)
    while frontier:
        new = []
        for M in frontier:
            v = realvec(M)
            if v not in span:
                span = V.subspace(list(span.basis()) + [v])
                basis.append(M)
                new.append(M)
        frontier = [A * B - B * A for A in new for B in basis]
        frontier = [M for M in frontier if not M.is_zero()]
    return span.dimension()


def hopping(n, ring):
    L = matrix(QQbar, n, n)
    for k in range(n - 1):
        L[k, k + 1] = 1; L[k + 1, k] = 1
    if ring and n > 2:
        L[0, n - 1] = 1; L[n - 1, 0] = 1
    return QQbar(I) * L


def potentials(n):
    out = []
    for k in range(n):
        D = matrix(QQbar, n, n); D[k, k] = QQbar(I)
        out.append(D)
    return out


# ---------------------------------------------------------------------------
print("\n[H1] Homogeneity from DT mechanics (kinetic + potential energy)")
for n in (3, 4, 5, 6):
    for ring in (False, True):
        dn = lie_dim(potentials(n) + [hopping(n, ring)], n)
        ok("N = %d %s: potentials + kinetic hopping generate dim %d = N^2 (all of u(N))"
           % (n, "ring " if ring else "chain", dn), dn == n * n)
n = 4
ok("N = 4: potentials alone give dim %d = N (abelian phases: outcome probabilities frozen, bp1's classical case)"
   % lie_dim(potentials(n), n), lie_dim(potentials(n), n) == n)
ok("N = 4: kinetic alone gives dim 1 (no control without an applied field)",
   lie_dim([hopping(n, False)], n) == 1)
Vg = QQbar(I) * diagonal_matrix(QQbar, [0, 1, 3, 7])               # one generic fixed potential
ok("N = 4: ONE generic fixed potential + kinetic already gives N^2 = 16",
   lie_dim([Vg, hopping(n, False)], n) == 16)
V0 = matrix(QQbar, n, n)
ok("N = 4: zero (or symmetric) potential + kinetic does not (dim < 16)",
   lie_dim([hopping(n, False)] + ([V0] if not V0.is_zero() else []), n) < 16
   and lie_dim([QQbar(I) * diagonal_matrix(QQbar, [1, 0, 0, 1]), hopping(n, False)], n) < 16)

# ---------------------------------------------------------------------------
print("\n[H2] Subspace homogeneity follows")
print("  U(N) contains every sub-bit SU(2) (acting on outcomes i, j, others untouched) and acts")
print("  transitively on pure states: bp5b's assumption (c) and bp5's homogeneity are consequences")
print("  of [H1]. The potential's phase exp(-i V t) is identification (iii)'s per-outcome phase.")

# ---------------------------------------------------------------------------
print("\n[C1] Second law = monotonicity of distinguishability")
rng = np.random.default_rng(int(6))


def rdist(k):
    x = rng.random(k) + 1e-3
    return x / x.sum()


def rstoch(k):
    M = rng.random((k, k)) + 1e-3
    return M / M.sum(axis=0)


def KL(p, q):
    return float(np.sum(p * np.log(p / q)))


def bhat(p, q):
    return float(np.arccos(min(1.0, np.sum(np.sqrt(p * q)))))


viol = 0
for _ in range(int(300)):
    k = int(rng.integers(2, 6))
    p, q, M = rdist(k), rdist(k), rstoch(k)
    if KL(M @ p, M @ q) > KL(p, q) + 1e-12 or bhat(M @ p, M @ q) > bhat(p, q) + 1e-12:
        viol += 1
ok("300 random stochastic maps: KL and the Bhattacharyya (Fisher) distance never increase", viol == 0)
k = 4
pi_eq = rdist(k)
Mb = np.zeros((k, k))
for i in range(k):
    for j in range(k):
        Mb[i, j] = pi_eq[i]                                  # relaxation to pi
Mb = 0.6 * np.eye(k) + 0.4 * Mb
p = rdist(k)
ok("equilibrium-preserving relaxation lowers the free energy kT KL(p||pi) (H-theorem; Paper A row 3)",
   np.allclose(Mb @ pi_eq, pi_eq) and KL(Mb @ p, pi_eq) < KL(p, pi_eq))
perm = np.eye(k)[[2, 0, 3, 1]]
q = rdist(k)
ok("a permutation (reversible) preserves KL and the Fisher distance exactly",
   abs(KL(perm @ p, perm @ q) - KL(p, q)) < 1e-12 and abs(bhat(perm @ p, perm @ q) - bhat(p, q)) < 1e-12)
print("  => reversible maps (inverse also physical) are isometries (bp5 [F6], Lean reversible_isometry).")

# ---------------------------------------------------------------------------
print("\n[C2] Operational state metric = Fubini-Study")
print("  (a measurement in basis B is, by (P2), position after the reversible W = B^dag, reachable by [H1];")
print("   its statistics |(W psi)_i|^2 are position probabilities p_i = a_i^2 of the evolved amplitudes,")
print("   so no Born rule for general bases is assumed here)")


def rstate(n):
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    return v / np.linalg.norm(v)


def rbasis(n):
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return Q


exceed, attain = 0, 0.0
for _ in range(int(20)):
    psi, chi = rstate(3), rstate(3)
    fs = float(np.arccos(min(1.0, abs(np.vdot(psi, chi)))))
    for _b in range(int(200)):
        B = rbasis(3)
        pp = np.abs(B.conj().T @ psi) ** 2
        qq = np.abs(B.conj().T @ chi) ** 2
        if bhat(pp, qq) > fs + 1e-9:
            exceed += 1
    v2 = chi - np.vdot(psi, chi) * psi
    v2 = v2 / np.linalg.norm(v2)
    v3 = np.cross(psi.conj(), v2.conj())
    B = np.column_stack([psi, v2, v3 / np.linalg.norm(v3)])
    pp = np.abs(B.conj().T @ psi) ** 2
    qq = np.abs(B.conj().T @ chi) ** 2
    attain = max(attain, abs(bhat(pp, qq) - fs))
ok("4000 random measurements (N = 3): Bhattacharyya angle never exceeds arccos|<psi|chi>|", exceed == 0)
ok("the basis through psi attains it (max deviation %.1e): max statistical distance = FS" % attain, attain < 1e-9)

# ---------------------------------------------------------------------------
print("\n[C3] Vertex lemma: d(e_i, psi) = arccos sqrt(p_i) for any (1/4) Fisher + G, G >= 0")


def length(path, metric):
    L = 0.0
    for kk in range(len(path) - 1):
        a_ = path[kk] / np.linalg.norm(path[kk])
        b_ = path[kk + 1] / np.linalg.norm(path[kk + 1])
        mid = (a_ + b_); mid = mid / np.linalg.norm(mid)
        dv = b_ - a_
        dv = dv - np.vdot(mid, dv) * mid
        L += np.sqrt(max(metric(mid, dv), 0.0))
    return L


def g_fs(psi, v):
    return float((np.vdot(v, v) - abs(np.vdot(psi, v)) ** 2).real)


def g_alt(psi, v, cc=3.0):
    p = np.maximum(np.abs(psi) ** 2, 1e-15)
    dphi = np.imag(np.conj(psi) * v) / p
    return g_fs(psi, v) + cc * p[0] * p[1] * p[2] * (dphi[0] - dphi[1]) ** 2


worst, shorter = 0.0, False
ts = np.linspace(0, 1, 3001)
for _ in range(int(6)):
    psi = rstate(3)
    psi = psi * np.exp(-1j * np.angle(psi[0]))
    e0 = np.array([1, 0, 0], dtype=complex)
    a = np.abs(psi)                                       # real slice end point, same probabilities
    target = float(np.arccos(a[0]))
    for metric in (g_fs, g_alt):
        straight = [(1 - t) * e0 + t * a for t in ts]
        Lr = length(straight, metric)
        worst = max(worst, abs(Lr - target))
        w = rstate(3)
        bent = [(1 - t) * e0 + t * a + 0.25 * np.sin(np.pi * t) * w for t in ts]
        shorter = shorter or (length(bent, metric) < Lr - 1e-9)
print("  6 states x 2 metrics: max |L(real slice) - arccos sqrt p_0| = %.1e" % worst)
ok("the real-slice path from e_0 has length arccos sqrt(p_0) for FS and for the rival", worst < 1e-6)
ok("perturbed paths (with phase excursions) are never shorter, for either metric", not shorter)
print("  => p_i = cos^2 d(e_i, psi) for the position (pointer) basis, whatever G >= 0 is.")

# ---------------------------------------------------------------------------
print("\n[C4] Covariance derived")
Lh = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex)


def evolve(Vd, t):
    Hm = Lh + np.diag(Vd)
    w_, U_ = np.linalg.eigh(Hm)
    return U_ @ np.diag(np.exp(-1j * w_ * t)) @ U_.conj().T


worst_b, worst_c = 0.0, 0.0
for _ in range(int(6)):
    W = evolve(rng.normal(size=3), rng.uniform(0.5, 3.0)) @ evolve(rng.normal(size=3), rng.uniform(0.5, 3.0))
    psi = rstate(3)
    # measuring b_i = W^dag e_i := evolve by W, read position
    probs = np.abs(W @ psi) ** 2
    for i in range(3):
        bi = W.conj().T[:, i]
        chi_al = bi * np.exp(-1j * np.angle(np.vdot(psi, bi)))
        geo = [(1 - t) * psi + t * chi_al for t in ts]
        d = length(geo, g_fs)
        worst_b = max(worst_b, abs(np.cos(d) ** 2 - probs[i]))
    chi = rstate(3)
    U = evolve(rng.normal(size=3), rng.uniform(0.5, 3.0))

    def pgeo(x, y):
        y_al = y * np.exp(-1j * np.angle(np.vdot(x, y)))
        return np.cos(length([(1 - t) * x + t * y_al for t in ts], g_fs)) ** 2
    worst_c = max(worst_c, abs(pgeo(U @ chi, U @ psi) - pgeo(chi, psi)))
print("  max |cos^2 d(b_i, psi) - p(b_i|psi)| = %.1e;  max |p(U chi|U psi) - p(chi|psi)| = %.1e" % (worst_b, worst_c))
ok("measuring any dynamically reachable basis obeys p(b_i|psi) = cos^2 d(b_i, psi)", worst_b < 1e-6)
ok("covariance p(U chi|U psi) = p(chi|psi) for U generated by kinetic + potential energy", worst_c < 1e-6)

print("\nAll checks passed.")
