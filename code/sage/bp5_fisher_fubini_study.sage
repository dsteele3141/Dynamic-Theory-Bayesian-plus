#!/usr/bin/env sage
# bp5_fisher_fubini_study - DT-Bayesian-plus stage S5: from DT's stability metric to the Bloch
#   sphere and the Born rule
#
# Source (primary): LA-8370-MS Eqs 14-19 (the stability form as the metric; T1_5, T1_6);
#   stability_fluctuations.sage [A] (the stability form is the entropy Hessian; Einstein
#   covariance k H^-1); Paper A row 3 (F - F_eq = kT KL); bp1_reversibility (continuous reversible
#   motion of pure states; local tomography <=> complex); identification (iii) (compact U(1) phase).
# Context (standard): exponential families and Legendre duality; Fisher information metric and
#   Chentsov's theorem (the unique metric monotone under Markov maps, up to scale); Ruppeiner 1995;
#   Crooks 2007 (thermodynamic length); Wootters 1981 (statistical distance, sqrt p map);
#   Fubini-Study metric and its Fisher + phase-variance split (Facchi et al. 2010); Gaussian
#   curvature of a surface of revolution.
#
# Inputs:
#   context        - the above.
#   identification - (iii) imaginary gauge coupling: a compact U(1) phase per outcome that leaves
#                    the outcome probabilities unchanged (the independence of the phases per
#                    outcome is an assumption, SM Table S2).
#   assumption     - (a) reversible maps preserve outcome probabilities under relabelling
#                    (p(Uchi|Upsi) = p(chi|psi)); (b) the pure states of a bit form a smooth
#                    surface on which the reversible group acts transitively by isometries
#                    (homogeneity; S1 gives continuity, Hardy's axiom gives transitivity).
#
# Results:
#   [F1] DT's stability metric is the Fisher metric: for a Gibbs family, Fisher = Cov(T) =
#        Hess log Z, the entropy Hessian in the extensive coordinates is its inverse (Legendre),
#        so (stability form)/k = Fisher in extensive coordinates and Einstein's covariance
#        k H^-1 = Cov(T); KL = (1/2) Fisher to second order, so kT KL (Paper A) makes the stability
#        metric the curvature of the excess free energy.
#   [F2] sqrt p map: (1/4) sum dp^2/p = sum da^2 with a = sqrt p, sum a^2 = 1 (a sphere octant);
#        Fisher distance between the two outcomes of a bit = pi/2; arc length from outcome 0 is
#        s = arccos sqrt(p0), i.e. p0 = cos^2 s.
#   [F3] Fubini-Study = (1/4) Fisher + phase variance (n = 2 and 3, from complex amplitudes);
#        for a bit, FS = (1/4)(dtheta^2 + sin^2 theta dphi^2): the round sphere of radius 1/2.
#   [F4] Why a ball: a smooth homogeneous surface of revolution whose meridian is the Fisher
#        meridian (length pi/2) and whose rotation is the U(1) phase has K = 4: f'' + K f = 0,
#        f(0) = 0, f'(0) = 1, first zero at pi/2 => K = 4, f = sin(2s)/2 = the Bloch sphere.
#        K <= 0 never closes; f'(0) != 1 is a cone (not smooth).
#   [F5] Born rule for a bit: p(0|psi) = cos^2 d(psi, 0) from [F2]; by homogeneity
#        p(chi|psi) = cos^2 d(chi, psi); checked equal to |<chi|psi>|^2 for random state pairs via
#        the Bloch-vector angle. Gleason does not apply in dimension 2; this route does.
#   [F6] Counting: (N-1) Fisher + (N-1) phase directions = 2(N-1) = dim CP^(N-1); convex hull
#        dimension N^2 - 1 = K(N) - 1 (bp1 [R6]); reversible maps preserve a Chentsov-monotone
#        metric (isometries).

from sage.all import *
import random as pyrandom


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e).simplify_full()
    if bool(e == 0):
        return True
    e2 = e.canonicalize_radical().simplify_full()
    if bool(e2 == 0):
        return True
    for g in (lambda x: x.simplify_trig(), lambda x: x.expand_trig(), lambda x: x.trig_reduce()):
        if bool(g(e).simplify_full() == 0):
            return True
    return False


print("=" * 70)
print("bp5_fisher_fubini_study.sage  (DT-Bayesian-plus, stage S5)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[F1] DT's stability metric is the Fisher metric")
th1, th2 = var("th1 th2", domain="real")
th = [th1, th2]
Z = 1 + exp(th1) + exp(th2)                       # three states, statistics T1 = e_1, T2 = e_2
p = [1 / Z, exp(th1) / Z, exp(th2) / Z]
T = [[0, 1, 0], [0, 0, 1]]
psi = log(Z)
eta = [sum(p[i] * T[a][i] for i in range(3)) for a in range(2)]
HessPsi = matrix(SR, 2, 2, lambda a, b: diff(psi, th[a], th[b]))
Cov = matrix(SR, 2, 2, lambda a, b: sum(p[i] * T[a][i] * T[b][i] for i in range(3)) - eta[a] * eta[b])
Fish = matrix(SR, 2, 2, lambda a, b: sum(p[i] * diff(log(p[i]), th[a]) * diff(log(p[i]), th[b]) for i in range(3)))
ok("Fisher metric sum p d_a log p d_b log p = Cov(T) = Hess log Z (natural coordinates)",
   all(zero(e) for e in (Fish - Cov).list()) and all(zero(e) for e in (HessPsi - Cov).list()))
S = -sum(pi_ * log(pi_) for pi_ in p)
J = matrix(SR, 2, 2, lambda a, b: diff(eta[a], th[b]))          # d eta / d theta = Fisher
gradS = vector(SR, [diff(S, t_) for t_ in th])
ok("Legendre: grad_theta S = -J^T theta, i.e. dS/d eta = -theta (entropy's dual coordinate)",
   all(zero(e) for e in (gradS + J.transpose() * vector(SR, th)).list()))
print("  => Hess_eta(-S) = d theta/d eta = J^-1 = Fisher^-1 in natural coordinates")
print("     = Fisher metric in the extensive (eta) coordinates: J^-T Fisher J^-1 = Fisher^-1.")
ok("Fisher pulled back to eta: J^-T F J^-1 = F^-1 (so the entropy Hessian IS Fisher in eta)",
   all(zero(e) for e in (J.inverse().transpose() * Fish * J.inverse() - Fish.inverse()).list()))
print("  => with H = -Hess_eta S = Fisher^-1, Einstein's covariance k H^-1 (stability_fluctuations [A])")
print("     is k Fisher = k Cov(T): DT's stability metric / k IS the Fisher metric.")
d1, d2, eps = var("d1 d2 eps")
pq = [pi_.subs({th1: th1 + eps * d1, th2: th2 + eps * d2}) for pi_ in p]
KL = sum(p[i] * (log(p[i]) - log(pq[i])) for i in range(3))
KL2 = KL.series(eps, 3).truncate().coefficient(eps, 2)
quad = (vector(SR, [d1, d2]) * Fish * vector(SR, [d1, d2])) / 2
ok("KL(p_theta || p_theta+eps d) = (eps^2/2) d.F.d + O(eps^3): kT KL (Paper A) has curvature kT F",
   zero(KL2 - quad) and zero(KL.series(eps, 3).truncate().coefficient(eps, 1)))

# ---------------------------------------------------------------------------
print("\n[F2] The sqrt p map: Fisher geometry is a sphere octant")
a0, a1, a2, da0, da1, da2 = var("a0 a1 a2 da0 da1 da2", domain="real")
for s_ in (a0, a1, a2):
    assume(s_ > 0)
A = [a0, a1, a2]
dA = [da0, da1, da2]
fisher_p = sum((2 * A[i] * dA[i]) ** 2 / A[i] ** 2 for i in range(3)) / 4   # (1/4) sum dp^2/p, p = a^2
ok("(1/4) sum dp^2/p = sum da^2 with a = sqrt p (n = 3): the flat ambient metric, inducing the round metric on sum a^2 = 1",
   zero(fisher_p - sum(d_ ** 2 for d_ in dA)))
pp = var("pp")
assume(pp > 0); assume(pp < 1)
L = integrate(1 / (2 * sqrt(pp * (1 - pp))), pp, 0, 1)
ok("bit: quarter-Fisher distance between the two outcomes = int_0^1 dp/(2 sqrt(p(1-p))) = pi/2",
   zero(L - pi / 2))
s_of_p = arccos(sqrt(pp))
ok("arc length from outcome 0: s = arccos sqrt(p0) has |ds/dp| = 1/(2 sqrt(p(1-p))), so p0 = cos^2 s",
   zero(diff(s_of_p, pp) ** 2 - 1 / (4 * pp * (1 - pp))) and zero(cos(s_of_p) ** 2 - pp))

# ---------------------------------------------------------------------------
print("\n[F3] Fubini-Study = (1/4) Fisher + phase variance")


def fs_split(n):
    a = list(var(" ".join("b%d" % i for i in range(n)), domain="real"))
    da = list(var(" ".join("db%d" % i for i in range(n)), domain="real"))
    ph = list(var(" ".join("f%d" % i for i in range(n)), domain="real"))
    dph = list(var(" ".join("df%d" % i for i in range(n)), domain="real"))
    psi_ = [a[i] * exp(I * ph[i]) for i in range(n)]
    dpsi = [da[i] * exp(I * ph[i]) + I * a[i] * dph[i] * exp(I * ph[i]) for i in range(n)]
    norm2 = sum((d_ * d_.conjugate()) for d_ in dpsi)
    ov = sum(psi_[i].conjugate() * dpsi[i] for i in range(n))
    FS = (norm2 - ov * ov.conjugate()).expand()
    # constraints: sum a^2 = 1, sum a da = 0 (eliminate the last a and da)
    sub = {da[n - 1]: -sum(a[i] * da[i] for i in range(n - 1)) / a[n - 1]}
    target = sum(d_ ** 2 for d_ in da) + sum(a[i] ** 2 * dph[i] ** 2 for i in range(n)) \
        - sum(a[i] ** 2 * dph[i] for i in range(n)) ** 2
    nrm = {a[n - 1] ** 2: 1 - sum(a[i] ** 2 for i in range(n - 1))}
    diffe = (FS - target).subs(sub)
    diffe = diffe.simplify_full()
    diffe = diffe.subs({a[n - 1]: sqrt(1 - sum(a[i] ** 2 for i in range(n - 1)))})
    return zero(diffe)


ok("n = 2: <dpsi|dpsi> - |<psi|dpsi>|^2 = sum da^2 + Var_p(dphi), from complex amplitudes", fs_split(2))
ok("n = 3: same split (FS = (1/4) Fisher + phase variance)", fs_split(3))
tq, fq, dtq, dfq = var("tq fq dtq dfq", domain="real")
b0, b1 = cos(tq / 2), sin(tq / 2)
fisher_bit = (diff(b0, tq) * dtq) ** 2 + (diff(b1, tq) * dtq) ** 2
phase_var = b1 ** 2 * dfq ** 2 - (b1 ** 2 * dfq) ** 2
ok("bit: FS = (1/4)(dtheta^2 + sin^2 theta dphi^2): the round sphere of radius 1/2 (Bloch sphere)",
   zero(fisher_bit + phase_var - (dtq ** 2 + sin(tq) ** 2 * dfq ** 2) / 4))

# ---------------------------------------------------------------------------
print("\n[F4] Why a ball: homogeneity + Fisher meridian + U(1) phase force K = 4")
s, K = var("s K")
f = function("f")(s)
ok("Gaussian curvature of ds^2 + f(s)^2 dphi^2 with f = sin(2s)/2 is K = -f''/f = 4",
   zero(-diff(sin(2 * s) / 2, s, 2) / (sin(2 * s) / 2) - 4))
assume(K > 0)
sol = desolve(diff(f, s, 2) + K * f == 0, f, ics=[0, 0, 1], ivar=s)
ok("homogeneous (K const > 0), smooth pole (f(0) = 0, f'(0) = 1): f = sin(sqrt(K) s)/sqrt(K)",
   zero(sol - sin(sqrt(K) * s) / sqrt(K)))
ok("closing at the other outcome, first zero at the quarter-Fisher length pi/2: sqrt(K) pi/2 = pi => K = 4",
   solve(sqrt(K) * pi / 2 == pi, K) == [K == 4])
ok("with K = 4 the surface is f = sin(2s)/2 = (1/2) sin theta (s = theta/2): exactly [F3]'s Bloch sphere",
   zero(sol.subs({K: 4}) - sin(2 * s) / 2))
f0 = desolve(diff(f, s, 2) == 0, f, ics=[0, 0, 1], ivar=s)
ok("K = 0: f = s, f(pi/2) = pi/2 != 0: the surface never closes at the second outcome",
   zero(f0 - s) and bool(f0.subs({s: pi / 2}).n() > 1))
kneg = []
for kk in (QQ(1) / 4, 1, 4, 9):
    fk = desolve(diff(f, s, 2) - kk * f == 0, f, ics=[0, 0, 1], ivar=s)
    kneg.append(fk.subs({s: pi / 2}).n())
ok("K < 0 (K = -1/4, -1, -4, -9): f = sinh(sqrt(-K) s)/sqrt(-K) > 0 at pi/2: never closes",
   all(v > 0 for v in kneg))
cc, ep = var("cc ep"); assume(cc > 0); assume(ep > 0)
fc = cc * sin(2 * s) / 2                         # f'(0) = cc instead of 1
ratio = limit(2 * pi * fc.subs({s: ep}) / (2 * pi * ep), ep=0)
ok("f'(0) = c: small circles have circumference/(2 pi radius) -> c, a cone with deficit 2 pi (1 - c); "
   "smooth only for c = 1, the compact 2 pi phase period of identification (iii)",
   zero(ratio - cc))

# ---------------------------------------------------------------------------
print("\n[F5] The Born rule for a bit")
psi_m = vector(SR, [cos(tq / 2), exp(I * fq) * sin(tq / 2)])
ov0 = (vector(SR, [1, 0]) * psi_m)
ok("meridian state (cos(theta/2), e^(i phi) sin(theta/2)): |<0|psi>|^2 = cos^2(theta/2) = cos^2 s, s = theta/2 "
   "the FS distance from |0> ([F3]); so [F2]'s p0 = cos^2 s IS |<0|psi>|^2, for every phase phi",
   zero((ov0 * ov0.conjugate()) - cos(tq / 2) ** 2))
pyrandom.seed(int(5))


def rand_state():
    v = vector(CDF, [complex(pyrandom.gauss(0, 1), pyrandom.gauss(0, 1)) for _ in range(2)])
    return v / v.norm()


def bloch(v):
    a, b = v[0], v[1]
    return vector(RDF, [2 * (a.conjugate() * b).real(), 2 * (a.conjugate() * b).imag(), abs(a) ** 2 - abs(b) ** 2])


worst = 0.0
for _ in range(int(20)):
    u, v = rand_state(), rand_state()
    nu, nv = bloch(u), bloch(v)
    ang = float(arccos(max(-1.0, min(1.0, nu.dot_product(nv)))))
    d = ang / 2                                   # geodesic distance on the sphere of radius 1/2
    born_geom = float(cos(d) ** 2)
    born_ip = float(abs(u.conjugate().dot_product(v)) ** 2)
    worst = max(worst, abs(born_geom - born_ip))
print("  20 random pairs: max |cos^2 d_geodesic - |<chi|psi>|^2| = %.1e" % worst)
ok("homogeneity transports [F2]: p(chi|psi) = cos^2 d(chi, psi) = |<chi|psi>|^2 for every pair", worst < 1e-12)
al = var("al")
ok("identity behind it: cos^2(alpha/2) = (1 + cos alpha)/2 = (1 + n_chi . n_psi)/2", zero(cos(al / 2) ** 2 - (1 + cos(al)) / 2))

# ---------------------------------------------------------------------------
print("\n[F6] Counting and isometries")
print("  counting (statement): N outcomes give (N-1) Fisher + (N-1) phase directions = 2(N-1) =")
print("  real dim CP^(N-1); the convex hull has dim N^2 - 1 = K(N) - 1 (bp1 [R6]).")
x_, y_ = var("x_ y_")
pa = vector(SR, [QQ(1) / 3, QQ(2) / 3])
qa = vector(SR, [QQ(3) / 4, QQ(1) / 4])
mix = matrix(QQ, [[QQ(3) / 4, QQ(1) / 4], [QQ(1) / 4, QQ(3) / 4]])
swap = matrix(QQ, [[0, 1], [1, 0]])


def bhat(u, v):
    return arccos(sum(sqrt(u[i] * v[i]) for i in range(2)))


ok("Chentsov monotonicity: a mixing map shrinks the Fisher (Bhattacharyya) distance, a permutation keeps it "
   "(reversible maps = isometries)",
   bool(bhat(mix * pa, mix * qa).n() < bhat(pa, qa).n()) and zero(bhat(swap * pa, swap * qa) - bhat(pa, qa)))

print("\nAll checks passed.")
