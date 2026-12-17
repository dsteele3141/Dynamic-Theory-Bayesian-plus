#!/usr/bin/env sage
# bp18_homeostat_worked - DT-Bayesian-plus: worked example linking bp3 to Paper B's homeostat
#
# Source (primary): bp3_belavkin_kalman (K5: random-walk Riccati P = sqrt(q r), gain sqrt(q/r);
#   K6: Duncan rate, Landauer price); cp28_laplace_demon (D3: P x rate = q/2); Paper B
#   (30_DT-FEP/12_paper B, manuscript App. A: Eqs. Agen, Aric, Agains, Aki, Akappa; SM S2.1,
#   S4.5 and the integral-gain map V1-V5).
# Context (standard): Kalman-Bucy filter (1961); Duncan's theorem (1970); the internal model
#   principle (Francis & Wonham 1976); Topp et al. (2000) beta-cell model, Table 1 parameters;
#   Landauer (1961) via CP6; Paper A row 3 (free-energy content kT KL).
# Inputs:
#   context        - the above.
#   identification - the load's volatility q_d is ontic physiological noise (FDT noise of bp8 at
#                    the bottom); the estimator (x_hat, d_hat) and its covariance P are epistemic;
#                    if each nat the estimator takes in is recorded and erased, the reset costs at
#                    least kT per nat (CP6); an information rate is not by itself a stored entropy
#                    rate.
#   ansatz         - Paper B's linear loop: dx = (-a x + u + d) dt + dw_x, latent load d a random
#                    walk of volatility q_d; only x is observed, dy = x dt + sqrt(r) dV; action
#                    u = -l x_hat - d_hat (adopted in Paper B, not derived). Topp's model for the
#                    glucose case; the believed volatility may differ from the true one (H4).
# Results:
#   [H1] Paper B's Riccati equation for z = (x, d) is solved exactly: P12 = sqrt(q_d r),
#        k2 = sqrt(q_d/r), k1 = -a + sqrt(a^2 + q_x/r + 2 k2), P22 = P12 (a + k1). The (2,2) entry
#        is dP22/dt = q_d - P12^2/r, whose steady state is bp3's random-walk equation for the
#        cross-covariance, P12^2 = q_d r. Paper B's numbers k1 = 2.148,
#        k2 = 2.236 are reproduced.
#   [H2] Filtered PI form: integral gain k_i = k2 (a+l)/(a+l+k1) from the controller transfer
#        function (0.80 for Paper B's loop, against k2 = 2.236); k_i -> k2 for a fast plant.
#   [H3] Determinism as a limit that fails: with q_d > 0 a step load is rejected exactly as
#        t -> oo (more slowly as q_d falls); a body that believes its load cannot change (q_d = 0,
#        the deterministic belief, load estimate frozen) has k2 = 0 and keeps the offset
#        d (a+l+k1)/(a(a+l+k1) + l k1). The limits q_d -> 0 and t -> oo do not commute.
#   [H4] Calibration: kappa = Var(d - d_hat)/P22, a ratio of load-error VARIANCES, = 6.80, 1.00,
#        0.34 for believed/true volatility ratios 0.1, 1, 10 (Paper B's values); in rms the
#        factors are 2.61 and 1.71; a closed-loop Monte Carlo gives kappa ~ 1 at the true volatility.
#   [H5] Price: Duncan's information rate is k1/2 nats per unit time, and
#        P22 x rate = q_d + P12 q_x/(2r) - a k1 P12/2, exactly q_d for a = q_x = 0 (cp28's
#        P x rate = q/2 for a load seen through an integrator). When a = q_x = 0, halving the load
#        error doubles the bits, and as r -> 0 the minimum Landauer power kT q_d/P22 (if each nat
#        is erased) diverges. In general P22^2 = q_d (a^2 r + q_x + 2 sqrt(q_d r)): with q_x > 0
#        the load error keeps a floor (0.0224 here) while the minimum power kT k1/2 can diverge.
#   [H6] Worked case, glucose: Topp's beta-cell mass is an integral controller with set point
#        G* = 100 mg/dl independent of insulin sensitivity; with the mass held fixed, halving
#        S_I gives G = 132.9. Its integral gain lambda_B = 0.0142/day reads, conjecturally (through
#        the fast-plant limit; it needs a dimensional map from estimator to physiology, and Topp's
#        feedback law is not shown to compute a posterior), as a believed drift time
#        sqrt(r/q_d) = 70 days and an information rate lambda_B/2 ~ 0.01 bit/day (print).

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
print("bp18_homeostat_worked.sage  (DT-Bayesian-plus: bp3 <-> Paper B homeostat)")
print("=" * 70)

a, l, r, qx, qd, s = var('a l r q_x q_d s')
for v_ in (a, l, r, qx, qd):
    assume(v_ > 0)

# ---------------------------------------------------------------- [H1]
print("\n[H1] Paper B's Riccati equation, solved exactly")
A = matrix(SR, [[-a, 1], [0, 0]])
C = matrix(SR, [[1, 0]])
Q = diagonal_matrix(SR, [qx, qd])
k2 = sqrt(qd / r)
k1 = -a + sqrt(a ** 2 + qx / r + 2 * k2)
P12 = sqrt(qd * r)
P11 = r * k1
P22 = P12 * (a + k1)
P = matrix(SR, [[P11, P12], [P12, P22]])
Ric = A * P + P * A.transpose() - P * C.transpose() * C * P / r + Q
ok("A P + P A^T - P C^T C P / r + diag(q_x, q_d) = 0 for the closed form (all entries)",
   all(zero(Ric[i, j]) for i in range(2) for j in range(2)))
ok("(2,2) entry is bp3 K5's random-walk Riccati q - P^2/r = 0 with P12 in place of P",
   zero(Ric[1, 1] - (qd - P12 ** 2 / r)))
K = P * C.transpose() / r
ok("gains K = P C^T / r = (k1, k2) with k2 = sqrt(q_d/r) whatever a and q_x",
   zero(K[0, 0] - k1) and zero(K[1, 0] - sqrt(qd / r)))
pB = {a: 0.2, l: 1, qx: 0.01, r: 0.01, qd: 0.05}
k1n, k2n = float(k1.subs(pB)), float(k2.subs(pB))
print("  Paper B loop (a = 0.2, l = 1, q_x = r = 0.01, q_d = 0.05): k1 = %.3f, k2 = %.3f" % (k1n, k2n))
ok("reproduces Paper B's k1 = 2.148, k2 = 2.236", abs(k1n - 2.148) < 5e-4 and abs(k2n - 2.236) < 5e-4)
eigP = [float(e) for e in P.subs(pB).change_ring(RDF).eigenvalues()]
ok("the solution is the stabilising one: P positive definite and A - K C Hurwitz",
   min(eigP) > 0 and max(float(real_part(e)) for e in
                         (A - K * C).subs(pB).change_ring(CDF).eigenvalues()) < 0)

# ---------------------------------------------------------------- [H2]
print("\n[H2] The Kalman controller is PI")
kk1, kk2 = var('kk1 kk2')
# estimator with u = -l xh - dh substituted:  xh' = -(a+l+k1) xh + k1 y ;  dh' = k2 (y - xh)
Xh = kk1 / (s + a + l + kk1)                       # Xh(s)/Y(s)
Dh = kk2 * (1 - Xh) / s                             # Dh(s)/Y(s)
U = -l * Xh - Dh
paperB_tf = -l * kk1 / (s + a + l + kk1) - kk2 * (s + a + l) / (s * (s + a + l + kk1))
ok("U(s)/Y(s) equals Paper B Eq. (Atf)", zero(U - paperB_tf))
ki = limit(s * (-U), s=0)
ok("integral gain k_i = lim s(-U/Y) = k2 (a+l)/(a+l+k1) (Paper B Eq. Aki)",
   zero(ki - kk2 * (a + l) / (a + l + kk1)))
ki_full = (k2 * (a + l) / (a + l + k1))
ok("fast plant: k_i / k2 -> 1 as a -> oo (Paper B V1, integral gain = believed volatility)",
   bool(limit(ki_full / k2, a=oo) == 1))
# 2026-12-17 (Codex v1 #12): for the Paper B loop the effective integral gain is k_i, not k2
kin = float(ki_full.subs(pB))
print("  Paper B loop: k_i = k2 (a+l)/(a+l+k1) = %.3f, against k2 = %.3f: a FILTERED PI controller"
      % (kin, k2n))
ok("Paper B loop: effective integral gain k_i = 0.80 (k2 = 2.236 only in the fast-plant limit)",
   abs(kin - 0.80) < 0.005)

# ---------------------------------------------------------------- [H3]
print("\n[H3] A deterministic belief about the load leaves an offset")
x_, xh_, dh_, d0 = var('x_ xh_ dh_ d0')
ss = lambda K2: [-a * x_ - l * xh_ - dh_ + d0 == 0,
                 -a * xh_ - l * xh_ - dh_ + dh_ + kk1 * (x_ - xh_) == 0,
                 K2 * (x_ - xh_) == 0]
sol = solve(ss(kk2), [x_, xh_, dh_], solution_dict=True)
ok("q_d > 0 (k2 != 0): the steady state is x = 0 and d_hat = d (exact rejection)",
   len(sol) == 1 and zero(sol[0][x_]) and zero(sol[0][dh_] - d0))
sol0 = solve([-a * x_ - l * xh_ + d0 == 0, -(a + l) * xh_ + kk1 * (x_ - xh_) == 0], [x_, xh_],
             solution_dict=True)
offset = d0 * (a + l + kk1) / (a * (a + l + kk1) + l * kk1)
ok("q_d = 0, estimate frozen (k2 = 0, d_hat stuck at 0): offset x = d (a+l+k1)/(a(a+l+k1) + l k1) != 0",
   zero(sol0[0][x_] - offset))
exec(r'''
def run_step(k1v, k2v, a=0.2, l=1.0, d=1.0, T=60.0, dt=1e-3):
    x = xh = dh = 0.0
    for _ in range(int(T / dt)):
        u = -l * xh - dh
        e = x - xh
        x, xh, dh = (x + dt * (-a * x + u + d),
                     xh + dt * (-a * xh + u + dh + k1v * e),
                     dh + dt * k2v * e)
    return x
''', globals())
k1_det = float((-a + sqrt(a ** 2 + qx / r)).subs(pB))          # k1 at q_d = 0
x_pi = run_step(k1n, k2n)
x_det = run_step(k1_det, 0.0)
off_n = float(offset.subs(pB).subs({kk1: k1_det, d0: 1}))
print("  step load d = 1, t = 60: x = %.2e with q_d = 0.05; x = %.4f with q_d = 0 (predicted %.4f)"
      % (x_pi, x_det, off_n))
ok("simulation: offset -> 0 with the volatile belief, -> the predicted value with the deterministic one",
   abs(x_pi) < 1e-6 and abs(x_det - off_n) < 1e-4)
# 2026-12-17 (Codex v1 #12): the limits q_d -> 0 and t -> oo do not commute. For every q_d > 0 the
# step is rejected asymptotically, only more slowly; the offset belongs to q_d = 0 exactly (a
# steady-gain design whose load estimate is frozen at zero).
pB_small = dict(pB); pB_small[qd] = 1e-6
x_small = [run_step(float(k1.subs(pB_small)), float(k2.subs(pB_small)), T=T_) for T_ in (60.0, 3000.0)]
print("  q_d = 1e-6: x(60) = %.3f, x(3000) = %.2e: rejection is slower but still exact as t -> oo"
      % tuple(x_small))
ok("small q_d > 0 still rejects the step as t -> oo (the q_d -> 0 and t -> oo limits do not commute)",
   abs(x_small[1]) < 1e-3 and abs(x_small[1]) < abs(x_small[0]))

# ---------------------------------------------------------------- [H4]
print("\n[H4] Calibration kappa = Var(d - d_hat) / P22 (Paper B Eq. Akappa)")
exec(r'''
import scipy.linalg as sla
def gains(a, qx, qd, r):
    k2 = (qd / r) ** 0.5
    k1 = -a + (a * a + qx / r + 2 * k2) ** 0.5
    P12 = (qd * r) ** 0.5
    return k1, k2, P12 * (a + k1)
def kappa(a, qx, qd_true, qd_bel, r):
    k1, k2, P22b = gains(a, qx, qd_bel, r)
    Am = np.array([[-a, 1.0], [0.0, 0.0]])
    Km = np.array([[k1], [k2]])
    F = Am - Km @ np.array([[1.0, 0.0]])
    Qe = np.diag([qx, qd_true]) + r * (Km @ Km.T)
    S = sla.solve_continuous_lyapunov(F, -Qe)
    return S[1, 1] / P22b
kap = [kappa(0.2, 0.01, 0.05, f * 0.05, 0.01) for f in (0.1, 1.0, 10.0)]
''', globals())
print("  kappa = %.2f (q_d/10), %.2f (q_d), %.2f (10 q_d)" % tuple(kap))
ok("reproduces Paper B: kappa = 6.80, 1.00, 0.34",
   abs(kap[0] - 6.80) < 0.005 and abs(kap[1] - 1) < 1e-9 and abs(kap[2] - 0.34) < 0.005)
exec(r'''
def mc_kappa(nrep=64, T=300.0, dt=2e-3, seed=18, a=0.2, l=1.0, qx=0.01, qd=0.05, r=0.01):
    rng = np.random.default_rng(seed)
    k1, k2, P22 = gains(a, qx, qd, r)
    x = np.zeros(nrep); d = np.zeros(nrep); xh = np.zeros(nrep); dh = np.zeros(nrep)
    errs = []
    n = int(T / dt); burn = int(20.0 / dt)
    sx, sd, sv = (qx * dt) ** 0.5, (qd * dt) ** 0.5, (r / dt) ** 0.5
    for i in range(n):
        y = x + sv * rng.standard_normal(nrep)
        u = -l * xh - dh
        e = y - xh
        x = x + dt * (-a * x + u + d) + sx * rng.standard_normal(nrep)
        d = d + sd * rng.standard_normal(nrep)
        xh, dh = xh + dt * (-a * xh + u + dh + k1 * e), dh + dt * k2 * e
        if i > burn and i % 50 == 0:
            errs.append(d - dh)
    E = np.array(errs)
    return E.var() / P22, np.abs(x).mean()
kmc, xbar = mc_kappa()
''', globals())
print("  closed-loop Monte Carlo (64 loops, t = 300, true load a random walk): kappa = %.3f" % kmc)
ok("calibrated loop: Monte Carlo kappa within 5% of 1", abs(kmc - 1) < 0.05)

# ---------------------------------------------------------------- [H5]
print("\n[H5] The price of regulation: Duncan rate and Landauer")
rate = P11 / (2 * r)                                   # nats per unit time (Duncan 1970)
ok("Duncan's information rate P11/(2r) = k1/2", zero(rate - k1 / 2))
ok("P22 x rate = q_d + P12 q_x/(2r) - a k1 P12/2 (exact)",
   zero(P22 * rate - (qd + P12 * qx / (2 * r) - a * k1 * P12 / 2)))
ok("a = q_x = 0: P22 x rate = q_d exactly (cp28's P x rate = q/2, for a load behind an integrator)",
   zero((P22 * rate).subs({a: 0, qx: 0}) - qd))
prod_n = float((P22 * rate).subs(pB))
print("  Paper B loop: P22 = %.4f, rate = %.3f nats per unit time, product %.4f vs q_d = 0.05"
      % (float(P22.subs(pB)), float(rate.subs(pB)), prod_n))
print("  (print) with q_x = 0.01 > 0 the load error keeps a floor as r -> 0: P22 -> sqrt(q_d q_x) = %.5f"
      % float(sqrt(0.05 * 0.01)))
rr = var('rr')
P22r = (P22).subs({a: 0, qx: 0, qd: 1, r: rr})
rate_r = (rate).subs({a: 0, qx: 0, qd: 1, r: rr})
ok("a = q_x = 0, finer senses (r -> 0): load error P22 -> 0 while the rate -> oo, so the minimum "
   "Landauer power kT q_d / P22 (if each nat is erased) diverges",
   bool(limit(P22r, rr=0, dir='+') == 0) and bool(limit(rate_r, rr=0, dir='+') == oo))
print("  ontic: the load volatility q_d (noise in the body and its world); epistemic: the estimate")
print("  and its error P22; information arrives at rate k1/2, and if each nat is erased the reset")
print("  costs >= kT per nat (CP6).")

# ---------------------------------------------------------------- [H6]
print("\n[H6] Worked case: glucose and the beta-cell mass (Topp et al. 2000, Table 1)")
G, b, SI = var('G b SI')
R0, EG0, sig, alp, kI, dd0, r1, r2 = (864, QQ(144) / 100, QQ(432) / 10, 20000, 432,
                                       QQ(6) / 100, QQ(84) / 100000, QQ(24) / 10 ** 7)
SI0 = QQ(72) / 100
phi = -dd0 + r1 * G - r2 * G ** 2
roots_ = sorted([s_.rhs() for s_ in solve(phi == 0, G)])
ok("beta-cell growth rate phi(G) = -d0 + r1 G - r2 G^2 vanishes at G* = 100 and 250, "
   "independent of S_I (the integrator's set point)",
   roots_ == [100, 250] and not phi.has(SI))
Iq = b * sig * G ** 2 / (alp + G ** 2) / kI         # quasi-static insulin
Geq = R0 - (EG0 + SI * Iq) * G                      # quasi-static glucose balance
b0 = solve(Geq.subs({G: 100, SI: SI0}) == 0, b)[0].rhs()
G_fixed = find_root(Geq.subs({b: b0, SI: SI0 / 2}), 100, 300)
b_half = solve(Geq.subs({G: 100, SI: SI0 / 2}) == 0, b)[0].rhs()
print("  baseline beta = %.1f mg; S_I halved: with mass fixed G = %.1f mg/dl; with the integrator "
      "beta -> %.1f mg and G -> 100" % (float(b0), G_fixed, float(b_half)))
ok("S_I halved: fixed mass gives G = 132.9 (Paper B M5); the integrator doubles beta and returns G to 100",
   abs(G_fixed - 132.9) < 0.05 and zero(b_half - 2 * b0))
dGdlnb = -b * diff(Geq, b) / diff(Geq, G)
lamB = float((diff(phi, G) * abs(dGdlnb)).subs({G: 100, SI: SI0, b: b0}))
print("  linearised: d ln beta/dt = phi'(100) (G - 100), phi'(100) = %.1e; lambda_B = %.4f /day"
      % (float(diff(phi, G).subs({G: 100})), lamB))
ok("integral gain lambda_B = phi'(100)|dG/d ln beta| = 0.0142 /day (Paper B V3)",
   abs(lamB - 0.0142) < 5e-5)
exec(r'''
from scipy.integrate import solve_ivp
def topp(t, z, SI):
    G, I, b = z
    return [864 - (1.44 + SI * I) * G, b * 43.2 * G * G / (20000 + G * G) - 432 * I,
            (-0.06 + 0.84e-3 * G - 0.24e-5 * G * G) * b]
''', globals())
I0 = float(Iq.subs({G: 100, b: b0}))
solT = solve_ivp(lambda t, z: topp(t, z, 0.36), (0, 2000), [100.0, I0, float(b0)], method='LSODA',
                 rtol=1e-9, atol=1e-9, dense_output=True)
Gpk = max(solT.sol(t)[0] for t in np.linspace(0, 200, 2001))
G_end = solT.y[0, -1]
print("  full Topp model, S_I halved at t = 0: peak G = %.1f, G(2000 d) = %.3f mg/dl" % (Gpk, G_end))
ok("full model: glucose rises towards the fixed-mass value, then the mass integrates it back to 100",
   Gpk > 120 and abs(G_end - 100) < 0.05)
print("  Bayesian-plus reading (V3, print, conjectural: needs a dimensional map from estimator to")
print("  physiology): k_i = k2 = sqrt(q_d/r) for this fast plant, so the believed")
print("  drift time of insulin resistance is sqrt(r/q_d) = 1/lambda_B = %.0f days; the loop takes in about"
      % (1 / lamB))
print("  lambda_B/2 = %.4f nats/day = %.4f bit/day about its load (Duncan, scalar random walk), whose"
      % (lamB / 2, lamB / 2 / log(2.0)))
print("  minimum Landauer cost kT ln 2 per erased bit is negligible beside the metabolic cost of the cells: the")
print("  information bound is a floor, not the budget.")

print("\nOntic vs epistemic: the load and its volatility, the noise in the senses and the glucose")
print("  dynamics are ontic; the estimate, its covariance, kappa and the believed drift time are")
print("  epistemic. A body that took its world to be deterministic (q_d = 0) would carry no integral")
print("  action and keep every sustained load as an offset: determinism is the failing limit.")

print("\nAll checks passed.")
