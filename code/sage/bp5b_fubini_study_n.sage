#!/usr/bin/env sage
# bp5b_fubini_study_n - DT-Bayesian-plus stage S5b: N outcomes (N > 2)
#
# Source (primary): bp5_fisher_fubini_study (stability metric / k = Fisher; the bit is the Bloch
#   sphere and obeys the Born rule); bp1_reversibility (complex amplitudes); identification (iii)
#   (one compact U(1) phase per outcome).
# Context (standard): Fubini-Study metric on CP^(N-1); Givens rotations generate U(N); invariant
#   symmetric forms of an irreducible isotropy representation (Schur); Hardy 2001 (subspace axiom).
#
# Inputs:
#   context        - the above.
#   identification - (iii): a U(1) phase per outcome, outcome probabilities unchanged.
#   assumption     - the phases are independent per outcome (SM Table S2).
#   assumption     - (a) covariance (as bp5); (b) complex conjugation of the phases is an isometry
#                    (the real slice is a mirror); (c) SUBSPACE HOMOGENEITY: the reversible maps of
#                    any two-outcome sub-bit (bp5: the Bloch-sphere isometries, SU(2) on its two
#                    amplitudes) act on the N-outcome system leaving the other outcomes untouched.
#
# Results:
#   [N1] The real slice (phases fixed) is the quarter-Fisher sphere orthant (N = 4); phase translations and
#        conjugation leave the form g = (1/4) Fisher + G(p)(dphi, dphi), no dp dphi terms.
#   [N2] Faces: on every two-outcome face G = p_i p_j (dphi_i - dphi_j)^2 (bp5). Identity:
#        Var_p(dphi) = sum_{i<j} p_i p_j (dphi_i - dphi_j)^2 (N = 3, 4). But faces do NOT fix G:
#        G_alt = Var + c p1 p2 p3 (dphi1 - dphi2)^2 agrees on every face and on the real slice.
#   [N3] Subspace homogeneity supplies U(N): sub-bit SU(2)s (Givens) + phases generate a Lie algebra
#        of dimension N^2 = dim u(N) (N = 3, 4, 5).
#   [N4] The U(N)-invariant metric is unique up to scale: invariant symmetric forms of the isotropy
#        representation on T = C^(N-1) = R^(2N-2) form a 1-dimensional space (N = 2..5); the scale
#        is fixed by any sub-bit (bp5). So the metric is Fubini-Study.
#   [N5] Check: FS is invariant under a Givens rotation at generic states; G_alt is not.
#   [N6] Born rule for every N: the FS length of the geodesic between chi and psi is d with
#        cos^2 d = |<chi|psi>|^2 (N = 3, 4, numerical path integrals); a perturbed path is longer.

from sage.all import *
import numpy as np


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
print("bp5b_fubini_study_n.sage  (DT-Bayesian-plus, stage S5b, N > 2)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[N1] Real slice and phase symmetries")
a = list(var("a1 a2 a3 a4", domain="positive"))
da = list(var("da1 da2 da3 da4", domain="real"))
fisher4 = sum((2 * a[i] * da[i]) ** 2 / a[i] ** 2 for i in range(4)) / 4
ok("N = 4: (1/4) sum dp^2/p = sum da^2 (a = sqrt p): the real slice is the unit-sphere orthant",
   zero(fisher4 - sum(d_ ** 2 for d_ in da)))
dp, dph, gx = var("dp dph gx")
cross = gx * dp * dph
ok("conjugation phi -> -phi flips any dp dphi term (gx dp dphi -> -gx dp dphi): an isometry forces gx = 0",
   zero(cross.subs({dph: -dph}) + cross))
print("  => g = (1/4) Fisher (real slice) + G(p)(dphi, dphi); G does not depend on the phases")
print("     (phase translations are isometries, identification (iii)).")

# ---------------------------------------------------------------------------
print("\n[N2] Faces fix G on the boundary only")


def var_vs_pairs(n):
    p = list(var(" ".join("q%d" % i for i in range(n))))
    f = list(var(" ".join("g%d" % i for i in range(n))))
    sub = {p[n - 1]: 1 - sum(p[:n - 1])}
    var_ = sum(p[i] * f[i] ** 2 for i in range(n)) - sum(p[i] * f[i] for i in range(n)) ** 2
    pairs = sum(p[i] * p[j] * (f[i] - f[j]) ** 2 for i in range(n) for j in range(i + 1, n))
    return zero((var_ - pairs).subs(sub))


ok("N = 3: Var_p(dphi) = sum_{i<j} p_i p_j (dphi_i - dphi_j)^2 (given sum p = 1)", var_vs_pairs(3))
ok("N = 4: same identity", var_vs_pairs(4))
q1, q2, q3, g1, g2, g3, c = var("q1 q2 q3 g1 g2 g3 c")
Gfs = q1 * q2 * (g1 - g2) ** 2 + q1 * q3 * (g1 - g3) ** 2 + q2 * q3 * (g2 - g3) ** 2
Galt = Gfs + c * q1 * q2 * q3 * (g1 - g2) ** 2
ok("on each face (q1 = 0, q2 = 0 or q3 = 0) G_alt = G_FS: every sub-bit is still the Bloch sphere",
   all(zero((Galt - Gfs).subs({qq: 0})) for qq in (q1, q2, q3)))
ok("and on the real slice (dphi = 0) both vanish: Fisher, phases, conjugation and faces do NOT fix G",
   zero(Galt.subs({g1: 0, g2: 0, g3: 0})) and not zero(Galt - Gfs))

# ---------------------------------------------------------------------------
print("\n[N3] Subspace homogeneity supplies U(N)")


def lie_dim(n):
    gens = []
    for i in range(n):
        for j in range(i + 1, n):
            X = matrix(QQbar, n, n); X[i, j] = 1; X[j, i] = -1
            Y = matrix(QQbar, n, n); Y[i, j] = QQbar(I); Y[j, i] = QQbar(I)
            gens += [X, Y]                              # sub-bit SU(2) generators (Givens)
    for i in range(n):
        D = matrix(QQbar, n, n); D[i, i] = QQbar(I)
        gens.append(D)                                  # phase per outcome (identification iii)

    def realvec(M):
        return vector(QQ, [QQ(z.real()) for z in M.list()] + [QQ(z.imag()) for z in M.list()])

    basis = []
    V = VectorSpace(QQ, 2 * n * n)
    span = V.subspace([])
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


for n in (3, 4, 5):
    dn = lie_dim(n)
    ok("N = %d: sub-bit SU(2)s + phases close on a Lie algebra of dimension %d = N^2 = dim u(N)" % (n, dn),
       dn == n * n)

# ---------------------------------------------------------------------------
print("\n[N4] The invariant metric is unique up to scale")


def invariant_forms_dim(n):                    # isotropy U(n) on C^n = R^(2n), n = N - 1
    gens = []
    for i in range(n):
        for j in range(n):
            H = matrix(QQbar, n, n)
            if i == j:
                H[i, i] = 1
            elif i < j:
                H[i, j] = 1; H[j, i] = 1
            else:
                H[j, i] = QQbar(I); H[i, j] = -QQbar(I)
            X = QQbar(I) * H                    # anti-Hermitian generator
            R = matrix(QQ, 2 * n, 2 * n)
            for r in range(n):
                for s in range(n):
                    re, im = QQ(X[r, s].real()), QQ(X[r, s].imag())
                    R[r, s] = re; R[r, s + n] = -im; R[r + n, s] = im; R[r + n, s + n] = re
            gens.append(R)
    m = 2 * n
    syms = []
    for i in range(m):
        for j in range(i, m):
            E = matrix(QQ, m, m); E[i, j] = 1; E[j, i] = 1
            syms.append(E)
    rows = []
    for R in gens:
        cols = [(S * R + R.transpose() * S).list() for S in syms]
        rows += [list(r) for r in zip(*cols)]
    A_ = matrix(QQ, rows)
    return len(syms) - A_.rank()


for N in (2, 3, 4, 5):
    k_ = invariant_forms_dim(N - 1)
    ok("N = %d: U(%d)-invariant symmetric forms on the tangent space R^%d: dimension %d (unique metric up to scale)"
       % (N, N - 1, 2 * (N - 1), k_), k_ == 1)
print("  => with subspace homogeneity the metric must be U(N)-invariant, hence Fubini-Study;")
print("     its scale is set by any sub-bit (bp5: K = 4, Fisher normalisation).")

# ---------------------------------------------------------------------------
print("\n[N5] Check: Fubini-Study is Givens-invariant, the rival is not")
rng = np.random.default_rng(int(7))


def rstate(n):
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    return v / np.linalg.norm(v)


def g_fs(psi, v):
    return float((np.vdot(v, v) - abs(np.vdot(psi, v)) ** 2).real)


def g_alt(psi, v, cc=1.0):
    p = np.abs(psi) ** 2
    dphi = np.imag(np.conj(psi) * v) / p
    return g_fs(psi, v) + cc * p[0] * p[1] * p[2] * (dphi[0] - dphi[1]) ** 2


worst_fs, min_alt = 0.0, 1e9
for _ in range(int(10)):
    psi = rstate(3)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v - np.vdot(psi, v) * psi                 # horizontal tangent vector
    th_, ph_ = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
    U = np.eye(3, dtype=complex)
    U[0, 0], U[0, 1] = np.cos(th_), -np.exp(-1j * ph_) * np.sin(th_)
    U[1, 0], U[1, 1] = np.exp(1j * ph_) * np.sin(th_), np.cos(th_)
    worst_fs = max(worst_fs, abs(g_fs(U @ psi, U @ v) - g_fs(psi, v)))
    min_alt = min(min_alt, abs(g_alt(U @ psi, U @ v) - g_alt(psi, v)))
print("  10 random (state, tangent, Givens): max FS change %.1e; min rival change %.2e" % (worst_fs, min_alt))
ok("Fubini-Study is invariant under sub-bit rotations (to 1e-12)", worst_fs < 1e-12)
ok("the face-compatible rival G_alt changes under every sampled sub-bit rotation (> 1e-6)", min_alt > 1e-6)

# ---------------------------------------------------------------------------
print("\n[N6] Born rule for every N from geodesic length")


def fs_length(path):
    L = 0.0
    for k in range(len(path) - 1):
        a_, b_ = path[k], path[k + 1]
        a_ = a_ / np.linalg.norm(a_); b_ = b_ / np.linalg.norm(b_)
        mid = (a_ + b_); mid = mid / np.linalg.norm(mid)
        dv = b_ - a_
        L += np.sqrt(max(g_fs(mid, dv - np.vdot(mid, dv) * mid), 0.0))
    return L


worst, longer = 0.0, True
for N in (3, 4):
    for _ in range(int(6)):
        psi, chi = rstate(N), rstate(N)
        ov = np.vdot(psi, chi)
        chi_al = chi * np.exp(-1j * np.angle(ov))        # align phase (same ray)
        ts = np.linspace(0, 1, 4001)
        geo = [(1 - t) * psi + t * chi_al for t in ts]
        Lg = fs_length(geo)
        worst = max(worst, abs(np.cos(Lg) ** 2 - abs(ov) ** 2))
        w = rstate(N)
        bent = [(1 - t) * psi + t * chi_al + 0.3 * np.sin(np.pi * t) * w for t in ts]
        longer = longer and (fs_length(bent) > Lg - 1e-9)
print("  12 random pairs (N = 3, 4): max |cos^2(L_geodesic) - |<chi|psi>|^2| = %.1e" % worst)
ok("cos^2 of the Fubini-Study geodesic length = |<chi|psi>|^2 for N = 3, 4 (Born rule, < 1e-6)", worst < 1e-6)
ok("perturbed paths are never shorter (the straight path is the geodesic)", longer)

print("\nAll checks passed.")
