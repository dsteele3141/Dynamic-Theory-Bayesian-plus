#!/usr/bin/env sage
# bp3_belavkin_kalman - DT-Bayesian-plus stage S3: the knower as a quantum filter
#
# Source (primary): gateway 5 of the routes chart (Schrodinger QM on route 3, P = 0;
#   gateway_london_quantisation.sage [C1]); interpretations register Interps 26 and 28
#   (01_Three_Layers_and_Routes/05_interpretations); Paper A row 3 (F - F_eq = kT KL);
#   cp6_landauer_demon (Landauer, Sagawa-Ueda); Paper B (Kalman homeostat, k2 = sqrt(q_d/r)).
# Context (standard): Belavkin's quantum filter for continuous position measurement in the
#   Jacobs-Steck form, d rho = -(i/hbar)[H,rho] dt - kap [x,[x,rho]] dt
#   + sqrt(2 kap eta) (x rho + rho x - 2<x> rho) dW, record dy = <x> dt + dW / sqrt(8 kap eta)
#   (Belavkin 1980, 1992; Jacobs & Steck 2006; Doherty & Jacobs 1999); the Weyl-Wigner-Moyal
#   correspondence; the Kushner-Stratonovich equation and the Kalman-Bucy filter (1961);
#   Duncan's theorem (1970) for the information rate of a filter.
#
# Inputs:
#   context        - the above.
#   identification - none new. The reading "Hamiltonian evolution = reversible (gamma = 0) predict
#                    step, measurement = record formed by a coupling" is Interp 26's, comments only.
#                    D = D_ba + q: back-action 2 kap hbar^2 plus an added momentum variance rate q.
#   ansatz         - Gaussian initial state (the Kalman-Bucy setting); no other.
#
# Results:
#   [K1] Under the Wigner map the quantum filter for any quadratic H IS a classical
#        Kushner-Stratonovich (Bayes) filter on the Wigner function: Hamiltonian part ->
#        Liouville flow, -kap[x,[x,.]] -> momentum diffusion D_ba = 2 kap hbar^2 (back-action),
#        measurement term -> the Bayesian innovation term with noise r = 1/(8 kap eta).
#        "Bayesian-plus": the same update rule, applied to a quasi-probability.
#   [K2] For Gaussian states the moment equations close and equal the Kalman-Bucy filter
#        exactly: Riccati P' = A P + P A^T + Q - P H^T H P / r, Q = diag(0, 2 kap hbar^2 + q),
#        gain P H^T / r; the covariances are deterministic (no dW term). The conditional MEAN is
#        not: it carries innovation noise. For a free mass at the steady covariance (eta = 1,
#        q = 0), C = hbar/2 and the centre's innovations add position variance at rate hbar/m,
#        independent of kap, and momentum variance at 2 kap hbar^2, growing with kap (Codex v4):
#        the centre is a Kalman-Bucy estimate (Hamiltonian drift plus innovations). With one
#        innovation W driving both components (a = sqrt(hbar/m), b = hbar sqrt(2 kap)), the
#        centre's deviation from its free path after a time tau has variance
#        a^2 tau + a b tau^2/m + b^2 tau^3/(3 m^2) (Ito isometry; checked symbolically and by
#        Monte Carlo; Codex v5). At fixed kap, tau and tolerances it, the velocity deviation and
#        the packet width all vanish as m grows; if kap grows like m^2 the centre does not settle.
#        Classical trajectories need a large mass at fixed monitoring strength.
#   [K3] Independent numerical check: the density-matrix SME (Fock basis) and the Kalman filter,
#        driven by the same noise, agree on means and covariances; a mixed initial belief
#        purifies.
#   [K4] The knowledge floor: d(det P)/dt = Vx (D - det P / r) for ANY quadratic H (the
#        Hamiltonian predict step is area-preserving, tr A = 0). Exact solution
#        det P - r D = (det P(0) - r D) exp(-Int Vx dt / r): det P keeps the sign of
#        det P(0) - r D, and when Int Vx dt = oo (oscillator, free particle) det P -> r D =
#        hbar^2/(4 eta) + q r >= hbar^2/4 (equality for eta = 1, q = 0). Under squeezing the
#        integral is finite and det P settles on either side of r D: from above (2.25 -> 0.536
#        > 1/4) and, for a pure start with eta = 1/2, from below (1/4 -> 3/8 < r D = 1/2;
#        Codex v4). Classical Bayes (hbar = 0, q = 0) allows det P -> 0; the quantum filter is
#        bounded below by hbar^2/4, as every physical state is, and r D is the target it reaches
#        when Int Vx dt diverges.
#   [K5] Classical limit: the random-walk Riccati P' = q - P^2/r has the unique positive,
#        stable fixed point P = sqrt(q r), gain sqrt(q/r) = Paper B's k2. Standard quantum
#        limit: imprecision x back-action = hbar^2/(4 eta) >= hbar^2/4, and the free-mass
#        added noise is minimised at hbar/(m Omega^2 sqrt(eta)).
#   [K6] Information books balance: at the fixed point Duncan's information rate Vx/(2r)
#        equals the entropy the noise injects into the belief, Vx D/(2 det P); if each nat is
#        recorded and erased, the minimum power is kT x rate (Landauer, CP6).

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
    # radicals of positive symbols (hbar, m, kappa, eta > 0 assumed)
    return bool(e.canonicalize_radical().simplify_full() == 0)


print("=" * 70)
print("bp3_belavkin_kalman.sage  (DT-Bayesian-plus, stage S3)")
print("=" * 70)

x, p, hb, m, w, kap, eta, q = var("x p hbar m omega kappa eta q")
for s in (hb, m, w, kap, eta):
    assume(s > 0)
assume(q >= 0)
I_ = SR(I)


# ---------------------------------------------------------------------------
# Moyal star product on polynomial symbols (exact: the series terminates)
def dxp(f, a, b):
    g = f
    if a:
        g = diff(g, x, a)
    if b:
        g = diff(g, p, b)
    return g


def star(f, g, nmax=8):
    tot = 0
    for n in range(nmax + 1):
        s = 0
        for j in range(n + 1):
            s += (-1) ** j * binomial(n, j) * dxp(f, n - j, j) * dxp(g, j, n - j)
        tot += (I_ * hb / 2) ** n / factorial(n) * s
    return tot.expand()


def comm(f, g):
    return (star(f, g) - star(g, f)).expand()


def acomm(f, g):
    return (star(f, g) + star(g, f)).expand()


def pb(f, g):
    return diff(f, x) * diff(g, p) - diff(f, p) * diff(g, x)


# generic quartic symbol for the state
cs = {}
wgen = 0
for a in range(5):
    for b in range(5 - a):
        cs[(a, b)] = var("c_%d_%d" % (a, b))
        wgen += cs[(a, b)] * x ** a * p ** b
h1, h2, h3 = var("h1 h2 h3")
Hq = h1 * x ** 2 + h2 * p ** 2 + h3 * x * p          # general quadratic Weyl symbol

print("\n[K1] The quantum filter is a Bayes filter on the Wigner function")
ok("Moyal sanity: x * p - p * x = i hbar", zero(comm(x, p) - I_ * hb))
ok("Moyal sanity: associativity on a test triple", zero(star(star(x ** 2, p), x * p ** 2) - star(x ** 2, star(p, x * p ** 2))))
ok("-(i/hbar)[H, rho]  ->  Poisson bracket {H, W} exactly, for ANY quadratic H (Liouville flow)",
   zero(-I_ / hb * comm(Hq, wgen) - pb(Hq, wgen)))
ok("-kap [x,[x,rho]]  ->  kap hbar^2 d^2W/dp^2: momentum diffusion D_ba/2 with D_ba = 2 kap hbar^2",
   zero(-kap * comm(x, comm(x, wgen)) - kap * hb ** 2 * diff(wgen, p, 2)))
ok("x rho + rho x  ->  2 x W exactly (the measurement acts on W by multiplication, like a likelihood)",
   zero(acomm(x, wgen) - 2 * x * wgen))
r = 1 / (8 * kap * eta)
ok("sqrt(2 kap eta)(x rho + rho x - 2<x> rho) dW = (x - <x>) W r^-1 (dy - <x> dt): the Bayesian "
   "innovation term with measurement noise r = 1/(8 kap eta)",
   zero(sqrt(2 * kap * eta) * 2 - (1 / r) * sqrt(r)))
print("  => the Belavkin SME, in Wigner form, is the Kushner-Stratonovich equation of the classical")
print("     system dx = (dH/dp) dt, dp = -(dH/dx) dt + sqrt(D) dB, observed as dy = x dt + sqrt(r) dV,")
print("     with D = 2 kap hbar^2 (+ any classical force noise q). The rule is Bayes; the object")
print("     updated is a quasi-probability (Wigner W may be negative): 'Bayesian-plus'.")

# ---------------------------------------------------------------------------
print("\n[K2] Gaussian closure: the moment equations ARE the Kalman-Bucy filter")
mx, mp, Vx, Vp, C = var("mx mp Vx Vp C")
s1, s2 = var("s1 s2")
MGF = exp(s1 * mx + s2 * mp + (Vx * s1 ** 2 + 2 * C * s1 * s2 + Vp * s2 ** 2) / 2)
def E(f):
    """Gaussian expectation of a polynomial f(x, p) (Isserlis via the MGF)."""
    f = SR(f).expand()
    tot = 0
    for a in range(7):
        fa = f.coefficient(x, a)
        for b in range(7):
            c = fa.coefficient(p, b)
            if bool(c == 0):
                continue
            d = MGF
            if a:
                d = diff(d, s1, a)
            if b:
                d = diff(d, s2, b)
            tot += c * d.subs({s1: 0, s2: 0})
    return SR(tot).expand()


H = p ** 2 / (2 * m) + m * w ** 2 * x ** 2 / 2
D = 2 * kap * hb ** 2 + q


def L(f):                     # backward generator of the Wigner/KS equation
    return (diff(H, p) * diff(f, x) - diff(H, x) * diff(f, p) + D / 2 * diff(f, p, 2)).expand()


def dmom(f):                  # (drift, dW-coefficient) of <f>
    return E(L(f)), (E(x * f) - E(x) * E(f)) / sqrt(r)


z = [x, p]
mu = [mx, mp]
drift_mu, diff_mu = zip(*[dmom(zi) for zi in z])
Sig = [[Vx, C], [C, Vp]]
cov_drift, cov_diff = {}, {}
for i in range(2):
    for j in range(i, 2):
        d2, s2c = dmom(z[i] * z[j])
        cov_drift[(i, j)] = (d2 - mu[i] * drift_mu[j] - mu[j] * drift_mu[i]
                             - diff_mu[i] * diff_mu[j]).simplify_full()
        cov_diff[(i, j)] = (s2c - mu[i] * diff_mu[j] - mu[j] * diff_mu[i]).simplify_full()
A = matrix(SR, [[0, 1 / m], [-m * w ** 2, 0]])
Pm = matrix(SR, Sig)
Hm = matrix(SR, [[1, 0]])
Qm = matrix(SR, [[0, 0], [0, D]])
Ric = A * Pm + Pm * A.transpose() + Qm - Pm * Hm.transpose() * Hm * Pm / r
ok("covariances are deterministic (dW coefficient of Vx, C, Vp vanishes)",
   all(zero(v) for v in cov_diff.values()))
ok("covariance drift = Riccati A P + P A^T + Q - P H^T H P / r, Q = diag(0, 2 kap hbar^2 + q)",
   all(zero(cov_drift[(i, j)] - Ric[i, j]) for (i, j) in cov_drift))
Amu = A * vector(SR, mu)
gain = Pm * Hm.transpose() / sqrt(r)
ok("mean: d mu = A mu dt + (P H^T / r)(dy - <x> dt), i.e. Kalman gain K = P H^T / r",
   all(zero(drift_mu[i] - Amu[i]) and zero(diff_mu[i] - gain[i, 0]) for i in range(2)))
# 2026-12-17 (Codex v4 #3): the conditional centre carries innovation noise
print("  free mass, eta = 1, q = 0: the conditional centre is driven by innovations")
r1, D1 = 1 / (8 * kap), 2 * kap * hb ** 2
Cs = hb / 2
Vxs = sqrt(hb * r1 / m)
Vps = m * Vxs * Cs / r1
Af = matrix(SR, [[0, 1 / m], [0, 0]])
Pf = matrix(SR, [[Vxs, Cs], [Cs, Vps]])
Ricf = Af * Pf + Pf * Af.transpose() + matrix(SR, [[0, 0], [0, D1]]) - Pf * Hm.transpose() * Hm * Pf / r1
ok("free mass (eta = 1, q = 0): steady covariance C = hbar/2, Vx = sqrt(hbar/(8 kap m)); the centre's "
   "innovations add position variance at rate hbar/m (independent of kap) and momentum variance at "
   "2 kap hbar^2 (growing with kap): strong monitoring localises the packet but drives its centre",
   all(zero(Ricf[i, j]) for i in range(2) for j in range(2))
   and zero(Vxs ** 2 / r1 - hb / m) and zero(Cs ** 2 / r1 - 2 * kap * hb ** 2))
# 2026-12-17 (Codex v5 #1): the integrated deviation, not only the local rates
tau, s_ = var("tau s_")
assume(tau > 0)
a_i, b_i = sqrt(hb / m), hb * sqrt(2 * kap)
VarX = integrate((a_i + (b_i / m) * (tau - s_)) ** 2, s_, 0, tau)   # dX = P/m dt + a dW, dP = b dW: Ito isometry
VarV = integrate((b_i / m) ** 2, s_, 0, tau)
VarX_formula = a_i ** 2 * tau + a_i * b_i * tau ** 2 / m + b_i ** 2 * tau ** 3 / (3 * m ** 2)
exec(r'''
def centre_mc(a, b, m, tau, n=200000, steps=400, seed=11):
    rng_ = np.random.default_rng(seed)
    dt_ = tau / steps
    X = np.zeros(n); P = np.zeros(n)
    for _ in range(steps):
        dW = rng_.normal(size=n) * np.sqrt(dt_)
        X += P / m * dt_ + a * dW
        P += b * dW
    return X.var(), X.var() / np.sqrt(n / 2.0)
''', globals())
am, bm, mm, tm = 0.7, 1.3, 2.0, 1.5
v_mc, v_se = centre_mc(am, bm, mm, tm)
v_th = am ** 2 * tm + am * bm * tm ** 2 / mm + bm ** 2 * tm ** 3 / (3 * mm ** 2)
print("  centre's deviation from its free path after tau: Var = a^2 tau + a b tau^2/m + b^2 tau^3/(3 m^2)")
print("  Monte Carlo (a = 0.7, b = 1.3, m = 2, tau = 1.5): %.5f +- %.5f, formula %.5f" % (v_mc, v_se, v_th))
ok("the centre's position deviation after tau has variance a^2 tau + a b tau^2/m + b^2 tau^3/(3 m^2), "
   "a = sqrt(hbar/m), b = hbar sqrt(2 kap) (Ito isometry, symbolic; Monte Carlo within 3 SE)",
   zero(VarX - VarX_formula) and abs(v_mc - v_th) < 3 * v_se)
lim_fixed = [limit(e, m=oo) for e in (VarX, VarV)]
VarX_k = VarX.subs({kap: m ** 2 / 2}).subs({hb: 1, tau: 1})
VarV_k = VarV.subs({kap: m ** 2 / 2}).subs({hb: 1, tau: 1})
lim_k = [limit(VarX_k, m=oo), limit(VarV_k, m=oo)]
print("  m -> oo at fixed kap: Var X -> %s, Var V -> %s;  with kap = m^2/2 (hbar = tau = 1): Var X -> %s, Var V -> %s"
      % (lim_fixed[0], lim_fixed[1], lim_k[0], lim_k[1]))
ok("at fixed kap and tau the centre's position and velocity deviations vanish as m -> oo (with the packet "
   "width sqrt(Vx)); if kap grows like m^2 they tend to 1/3 and 1: classical trajectories need large m at "
   "fixed monitoring strength",
   all(zero(l) for l in lim_fixed) and zero(lim_k[0] - SR(1) / 3) and zero(lim_k[1] - 1)
   and zero(limit(Vxs, m=oo)))
print("  => the centre is a Kalman-Bucy estimate: Hamiltonian drift plus innovations, whose momentum kicks")
print("     accumulate in position (tau^2 and tau^3 terms); at fixed monitoring strength, time and tolerance")
print("     the centre follows the classical path as m grows.")

# ---------------------------------------------------------------------------
print("\n[K3] Independent check: density-matrix SME (Fock basis) vs the Kalman filter")
N, hbn, mn, wn, kn, en = 60, 1.0, 1.0, 1.0, 0.5, 1.0
a_op = np.diag(np.sqrt(np.arange(1, N)), 1).astype(complex)
ad = a_op.conj().T
X = np.sqrt(hbn / (2 * mn * wn)) * (a_op + ad)
Pop = 1j * np.sqrt(hbn * mn * wn / 2) * (ad - a_op)
Hn = hbn * wn * (ad @ a_op + 0.5 * np.eye(N))
nbar, alpha = 0.5, 1.0
pth = (nbar / (1 + nbar)) ** np.arange(N)
rho = np.diag(pth / pth.sum()).astype(complex)
G = alpha * ad - alpha * a_op                         # anti-Hermitian
lam, V = np.linalg.eigh(1j * G)
Dop = V @ np.diag(np.exp(-1j * lam)) @ V.conj().T
rho = Dop @ rho @ Dop.conj().T


def mom(rh):
    ex = np.trace(X @ rh).real
    ep = np.trace(Pop @ rh).real
    vx = np.trace(X @ X @ rh).real - ex ** 2
    vp = np.trace(Pop @ Pop @ rh).real - ep ** 2
    cc = 0.5 * np.trace((X @ Pop + Pop @ X) @ rh).real - ex * ep
    return np.array([ex, ep]), np.array([[vx, cc], [cc, vp]])


m0, P0 = mom(rho)
det0 = np.linalg.det(P0)
pur0 = np.trace(rho @ rho).real
An = np.array([[0, 1 / mn], [-mn * wn ** 2, 0]])
Qn = np.array([[0, 0], [0, 2 * kn * hbn ** 2]])
rn = 1 / (8 * kn * en)
dt, T = 5e-5, 3.0
rng = np.random.default_rng(int(3))
mk, Pk = m0.copy(), P0.copy()
for _ in range(int(round(T / dt))):
    dW = rng.normal() * np.sqrt(dt)
    ex = np.trace(X @ rho).real
    Xc = X @ rho + rho @ X - 2 * ex * rho
    drho = (-1j / hbn * (Hn @ rho - rho @ Hn)
            - kn * (X @ (X @ rho - rho @ X) - (X @ rho - rho @ X) @ X)) * dt \
        + np.sqrt(2 * kn * en) * Xc * dW
    rho = rho + drho
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / np.trace(rho).real
    mk = mk + An @ mk * dt + (Pk[:, 0] / np.sqrt(rn)) * dW
    Pk = Pk + (An @ Pk + Pk @ An.T + Qn - np.outer(Pk[:, 0], Pk[:, 0]) / rn) * dt
mq, Pq = mom(rho)
err_m = np.max(np.abs(mq - mk))
err_P = np.max(np.abs(Pq - Pk))
print("  initial: displaced thermal state, nbar = %.1f, det P = %.4f, purity = %.4f" % (nbar, det0, pur0))
print("  t = %.1f: SME means %s, Kalman means %s" % (T, np.round(mq, 4), np.round(mk, 4)))
print("            max |mean diff| = %.2e, max |cov diff| = %.2e" % (err_m, err_P))
ok("SME and Kalman means agree along the same noise path (< 2e-2)", err_m < 2e-2)
ok("SME and Kalman covariances agree (< 2e-2)", err_P < 2e-2)
detT = np.linalg.det(Pq)
purT = np.trace(rho @ rho).real
print("  t = %.1f: det P = %.4f (hbar^2/4 = 0.25), purity = %.4f" % (T, detT, purT))
ok("the mixed belief purifies: det P -> hbar^2/4 and purity -> 1 (eta = 1)",
   abs(detT - 0.25) < 5e-3 and purT > 0.98 and pur0 < 0.6)

# ---------------------------------------------------------------------------
print("\n[K4] The knowledge floor: det P >= hbar^2/4; det P -> r D when Int Vx dt diverges")
a11, a12, a21 = var("a11 a12 a21")
Ag = matrix(SR, [[a11, a12], [a21, -a11]])          # any quadratic H: tr A = 0
Ricg = Ag * Pm + Pm * Ag.transpose() + Qm - Pm * Hm.transpose() * Hm * Pm / r
ddet = (Ricg[0, 0] * Vp + Vx * Ricg[1, 1] - 2 * C * Ricg[0, 1])
ok("d(det P)/dt = Vx (D - det P / r) for ANY quadratic H (Hamiltonian flow has tr A = 0)",
   zero(ddet - Vx * (D - (Vx * Vp - C ** 2) / r)))
floor = (r * D).expand()
ok("fixed point det P = r D = hbar^2/(4 eta) + q r", zero(floor - (hb ** 2 / (4 * eta) + q / (8 * kap * eta))))
ok("so det P* >= hbar^2/4 (eta <= 1, q >= 0): equality iff eta = 1 and q = 0 (a pure state)",
   zero(floor.subs({eta: 1, q: 0}) - hb ** 2 / 4))
ok("classical Bayes (hbar = 0, q = 0): d(det P)/dt = -det P Vx / r -> 0, perfect knowledge allowed",
   zero(ddet.subs({hb: 0, q: 0}) + (Vx * Vp - C ** 2) * Vx / r))
# 2026-12-17 (Codex v1 #11): the identity is exact, but convergence to r D needs Int Vx dt = oo.
# Exact solution: det P(t) - r D = (det P(0) - r D) exp(-Int_0^t Vx/r ds).
tt, J = var("tt J")
Delta_sol = r * D + (Vx * Vp - C ** 2 - r * D) * exp(-J / r)      # J = Int_0^t Vx ds
ok("exact solution: det P - r D = (det P(0) - r D) exp(-Int_0^t Vx ds / r) (d/dt of it = Vx (D - det P / r))",
   zero(diff(Delta_sol, J) * Vx - Vx * (D - Delta_sol / r)))
exec(r'''
from scipy.integrate import solve_ivp
def squeeze_det(a, r, D, V0, T):
    # quadratic squeezing H = -a (xp + px)/2: A = diag(-a, a); position monitored, momentum diffusion D
    # state z = (Vx, C, Vp)
    f = lambda t, z: [-2*a*z[0] - z[0]**2/r, -z[0]*z[1]/r, 2*a*z[2] + D - z[1]**2/r]
    s = solve_ivp(f, (0, T), [V0, 0.0, V0], method="DOP853", rtol=1e-13, atol=1e-18)
    Vx_, C_, Vp_ = s.y[:, -1]
    return Vx_*Vp_ - C_**2
''', globals())
a_s, r_s, D_s, V0_s, T_s = 1.0, 1.0 / 8, 2.0, 1.5, 2.0          # hbar = kappa = eta = 1, q = 0: r D = 1/4
det_num = squeeze_det(a_s, r_s, D_s, V0_s, T_s)
den = 2 * a_s * r_s + V0_s * (1 - np.exp(-2 * a_s * T_s))
det_pred = r_s * D_s + (V0_s ** 2 - r_s * D_s) * 2 * a_s * r_s / den
det_inf = r_s * D_s + (V0_s ** 2 - r_s * D_s) * 2 * a_s * r_s / (2 * a_s * r_s + V0_s)
print("  squeezing H = -a(xp+px)/2, a = 1, initial det P = 2.25: Int Vx dt is finite, det P(2) = %.4f,"
      " limit %.4f, not r D = 0.25" % (det_num, det_inf))
ok("counterexample: under squeezing Int Vx dt < oo and det P stays above r D (%.4f -> %.4f > 0.25): "
   "convergence needs Int Vx dt = oo (true for the oscillator and free particle)" % (det_num, det_inf),
   abs(det_num - det_pred) < 1e-6 and det_inf > 0.5)
# 2026-12-17 (Codex v4 #1): r D is a target, not a bound: approach from below
exec(r'''
def squeeze_det_path(a, r, D, V0, T, n=400):
    f = lambda t, z: [-2*a*z[0] - z[0]**2/r, -z[0]*z[1]/r, 2*a*z[2] + D - z[1]**2/r]
    ts = np.linspace(0, T, n)
    s = solve_ivp(f, (0, T), [V0, 0.0, V0], method="DOP853", rtol=1e-13, atol=1e-18, t_eval=ts)
    return s.y[0]*s.y[2] - s.y[1]**2
''', globals())
a_b, r_b, D_b, V0_b, T_b = 1.0, 0.25, 2.0, 0.5, 12.0     # hbar = kappa = a = 1, eta = 1/2, q = 0: r D = 1/2
path_b = squeeze_det_path(a_b, r_b, D_b, V0_b, T_b)        # pure start P(0) = I/2, det P(0) = 1/4
den_b = 2 * a_b * r_b + V0_b * (1 - np.exp(-2 * a_b * T_b))
pred_b = r_b * D_b + (V0_b ** 2 - r_b * D_b) * 2 * a_b * r_b / den_b
inf_b = r_b * D_b + (V0_b ** 2 - r_b * D_b) * 2 * a_b * r_b / (2 * a_b * r_b + V0_b)
print("  from below: pure start det P = 0.25, eta = 1/2 (r D = 0.5), squeezing: det P(12) = %.6f, limit %.6f,"
      " min along the path %.6f" % (path_b[-1], inf_b, path_b.min()))
ok("from below: det P keeps the sign of det P(0) - r D and tends to %.4f = 3/8 < r D = 1/2, staying >= hbar^2/4 "
   "(min %.4f): r D is the target when Int Vx dt diverges, hbar^2/4 the bound" % (path_b[-1], path_b.min()),
   abs(path_b[-1] - pred_b) < 1e-6 and abs(inf_b - 0.375) < 1e-12 and path_b.max() < 0.5
   and path_b.min() >= 0.25 - 1e-12)
print("  => the Hamiltonian (reversible, gamma = 0) predict step never changes the belief's phase-space")
print("     area; only noise and data do. Data shrink it; back-action refills it; every physical belief")
print("     keeps det P >= hbar^2/4, and when Int Vx dt diverges det P settles at r D, reached dynamically.")

# ---------------------------------------------------------------------------
print("\n[K5] Classical limit (Paper B) and the standard quantum limit")
Pc, qd, rr = var("Pc qd rr")
assume(qd > 0); assume(rr > 0)
sols = [s.rhs() for s in solve(qd - Pc ** 2 / rr == 0, Pc)]
pos = [s for s in sols if bool(s.subs({qd: 2, rr: 3}) > 0)]
ok("random walk: P' = q - P^2/r has exactly one positive fixed point, P* = sqrt(q r)",
   len(pos) == 1 and zero(pos[0] - sqrt(qd * rr)))
ok("it is stable: d(P')/dP = -2 P*/r < 0", bool((diff(qd - Pc ** 2 / rr, Pc).subs(Pc=sqrt(qd * rr))) < 0))
ok("steady gain K = P*/r = sqrt(q/r) = Paper B's k2 = sqrt(q_d/r)", zero(sqrt(qd * rr) / rr - sqrt(qd / rr)))
ok("imprecision x back-action: r x D_ba = hbar^2/(4 eta) >= hbar^2/4",
   zero(r * 2 * kap * hb ** 2 - hb ** 2 / (4 * eta)))
Om = var("Om"); assume(Om > 0)
Stot = r + 2 * kap * hb ** 2 / (m ** 2 * Om ** 4)     # free-mass added noise, position units
kopt = m * Om ** 2 / (4 * hb * sqrt(eta))
ok("free-mass added noise: dS/dkap = 0 at kap* = m Omega^2 / (4 hbar sqrt(eta)); d2S/dkap2 = 1/(4 kap^3 eta) > 0",
   zero(diff(Stot, kap).subs({kap: kopt})) and zero(diff(Stot, kap, 2) - 1 / (4 * kap ** 3 * eta)))
ok("minimum S = hbar/(m Omega^2 sqrt(eta)) (the SQL at eta = 1); AM-GM: S >= 2 sqrt(r D_ba)/(m Omega^2)",
   zero(Stot.subs({kap: kopt}) - hb / (m * Om ** 2 * sqrt(eta)))
   and zero(2 * sqrt(r * 2 * kap * hb ** 2) / (m * Om ** 2) - hb / (m * Om ** 2 * sqrt(eta))))

# ---------------------------------------------------------------------------
print("\n[K6] Information books balance; the price of the update")
detP = Vx * Vp - C ** 2
duncan = Vx / (2 * r)                                   # nats per unit time (Duncan 1970)
inject = Vx * D / (2 * detP)                            # entropy rate the noise adds to the belief
ok("belief entropy rate dS_b/dt = (1/2) d ln det P / dt = inject - duncan (noise in, data out)",
   zero(ddet / (2 * detP) - (inject - duncan)))
ok("at the floor det P = r D the two balance exactly: Duncan's information rate = noise entropy rate",
   zero((inject - duncan).subs(C=sqrt(Vx * Vp - r * D))))
kB, Tn = 1.380649e-23, 300.0
print("  Landauer price of erasing the record: >= kT x (information rate in nats) = %.2e W per nat/s at 300 K"
      % (kB * Tn))
print("  (context, not a check: kT ln 2 per bit = kT per nat; Paper A row 3 F - F_eq = kT KL; CP6)")
kB_, T_, Iout = var("kB_ T_ Iout")
ok("Landauer power for erasing the record at Duncan's rate: kT Vx/(2r) = 4 kap eta kT Vx (grows with "
   "measurement strength: sharper knowledge costs proportionally more free energy)",
   zero(kB_ * T_ * duncan - 4 * kap * eta * kB_ * T_ * Vx))

print("\nAll checks passed.")
