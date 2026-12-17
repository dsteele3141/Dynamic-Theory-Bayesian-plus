#!/usr/bin/env sage
# bp14_least_action_kalman - DT-Bayesian-plus: classical Bayesian-plus. The prior mode over paths
#   follows the damped equation (least action at weak friction); conditioning on data gives the
#   MAP path = Kalman smoother mean, in the particle and gravity sectors, with Feynman's path
#   integral as the quantum counterpart
#
# Source (primary): bp9 (damped path most probable, least action its weak-friction limit;
#   Onsager-Machlup cost; e^{-A/kT} iff FDT);
#   bp8 (FDT noise, EnKF); bp10 (Kepler as gravity's integrable corner); bp3 (Belavkin = Kalman);
#   bp12 (zero-point floor hbar w/2); Interps 25, 26, 28; Paper B (FEP-Kalman homeostat).
# Context (standard): Rauch-Tung-Striebel smoother (1965); Mortensen 1968 (maximum-likelihood
#   path = Onsager-Machlup minimiser); weak-/strong-constraint 4D-Var; Gauss 1809 (Theoria
#   motus: least squares, Ceres 1801); Schmidt-Kalman (Apollo navigation); Feynman 1948 (path
#   integral, e^{iS/hbar}); Kac 1949 (Feynman-Kac); Nelson 1966 (stochastic mechanics, D =
#   hbar/2m); Mehler kernel.
#
# Inputs:
#   context        - the above.
#   identification - process noise = DT's FDT noise at gamma > 0 (Q proportional to 2 gamma kT dt,
#                    bp8/bp9; here gamma is a momentum damping rate); the path cost of the
#                    dynamics = the Onsager-Machlup action (bp9).
#   ansatz         - Gaussian likelihood with an FDT path prior and an initial-state prior (m0 = 0,
#                    P0 = I; the simulated start is (1, 0)); known measurement model (H, R; angle
#                    readings) (SM Table S2).
#
# Results:
#   [K1] Particle (damped oscillator, FDT noise): the negative log posterior over paths is the
#        discrete OM action plus the initial-state penalty plus the data misfit; its minimiser
#        (MAP path) = the RTS (Kalman)
#        smoother mean, and its inverse Hessian = the smoother covariance; the filter's last
#        estimate = the smoother's last (forward pass).
#   [K2] Zero assumed noise: for one data set made at kT = 0.02 (gamma = 0.2), as the assumed
#        kT -> 0 the MAP path converges to the path obeying the damped equation exactly that best
#        fits the data (strong-constraint fit), linearly in kT.
#   [K3] One step: Gaussian prior x Gaussian likelihood = completing the square; MAP = posterior
#        mean = m + K (y - m), K = P/(P + R), 1/P' = 1/P + 1/R (the Kalman update is Bayes); the
#        prior mode moves by K (y - m), which vanishes only for zero innovation.
#   [K4] Gravity (Gauss and Ceres): orbit determination from noisy heliocentric angles. The
#        least-squares Kepler orbit (a local MAP with a flat prior over the elements; Kepler
#        dynamics constrains the family without choosing a prior orbit) recovers the elements;
#        its Laplace marginal standard deviations sigma^2 (J^T J)^-1 match the scatter of 300
#        fits at a fixed true orbit; sd(n) ~ 1/sqrt(N) in the number of readings; a sequential
#        EKF, run a second time, comes within 0.126 posterior sd of the batch estimate. A short arc (Ceres-like)
#        leaves the period broad (print).
#   [K5] Feynman: free and harmonic propagators are prefactor x exp(i S_cl / hbar) with S_cl
#        the action of the classical path, and solve Schrodinger's equation (stationary phase is
#        exact for quadratic actions, as MAP = mean is for Gaussian posteriors); Wick rotation
#        t = -i tau turns the free kernel into the heat kernel, D = hbar/2m (Nelson); the
#        imaginary-time path integral (transfer matrix) gives E0 = hbar w/2 (bp12's floor).
#   Unity (print): stationary action marks the dominant path of a path weight in three settings
#        -- exp(-A_OM/kT) at weak friction (classical noise, Laplace), exp(iS/hbar) (quantum,
#        stationary phase), and the observer's prior when it is the world's path measure.
#        Conditioning on data changes the objective: the posterior mode is the smoother mean.
#   Ontic vs epistemic (print): the noise, path measure and orbit are the world's (ontic); the
#        filter, smoother and element posterior are the knower's (epistemic). For fixed initial
#        data the world's most probable path and the knower's prior mode follow the damped
#        equation when the prior is the ontic path measure (K1 uses the same Q); the posterior
#        mode then moves with the data (K3).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e)
    for f in (lambda u: u.simplify_full(), lambda u: u.canonicalize_radical(),
              lambda u: u.simplify_full().canonicalize_radical(),
              lambda u: u.simplify_trig().simplify_full(),
              lambda u: u.trig_reduce().simplify_full(),
              lambda u: u.expand_trig().simplify_full()):
        try:
            if bool(f(e) == 0):
                return True
        except Exception:
            pass
    return False


print("=" * 70)
print("bp14_least_action_kalman.sage  (DT-Bayesian-plus: classical Bayesian-plus)")
print("=" * 70)

exec(r'''
import numpy as np
from scipy.linalg import expm
rng = np.random.default_rng(14)

def discretise(w0, gam, kT, dt, m=1.0):
    """exact discretisation of dx = p/m dt, dp = (-m w0^2 x - gam p) dt + sqrt(2 gam m kT) dW
    (FDT noise) by Van Loan's method."""
    F = np.array([[0.0, 1.0 / m], [-m * w0 ** 2, -gam]])
    G = np.array([[0.0, 0.0], [0.0, 2 * gam * m * kT]])
    M = np.zeros((4, 4))
    M[:2, :2] = -F
    M[:2, 2:] = G
    M[2:, 2:] = F.T
    E = expm(M * dt)
    A = E[2:, 2:].T
    Q = A @ E[:2, 2:]
    return A, (Q + Q.T) / 2

def simulate(A, Q, H, R, x0, n):
    xs, ys = [x0], []
    L = np.linalg.cholesky(Q)
    for k in range(n):
        if k > 0:
            xs.append(A @ xs[-1] + L @ rng.normal(size=2))
        ys.append(H @ xs[-1] + np.sqrt(R) * rng.normal(size=1))
    return np.array(xs), np.array(ys)

def map_path(A, Q, H, R, m0, P0, ys):
    n, d = len(ys), len(m0)
    Lam = np.zeros((n * d, n * d))
    b = np.zeros(n * d)
    Qi, P0i, Ri = np.linalg.inv(Q), np.linalg.inv(P0), 1.0 / R
    Lam[:d, :d] += P0i
    b[:d] += P0i @ m0
    for k in range(n):
        s = slice(k * d, (k + 1) * d)
        Lam[s, s] += Ri * np.outer(H, H)
        b[s] += Ri * H * ys[k, 0]
        if k < n - 1:
            t = slice((k + 1) * d, (k + 2) * d)
            Lam[s, s] += A.T @ Qi @ A
            Lam[s, t] += -A.T @ Qi
            Lam[t, s] += -Qi @ A
            Lam[t, t] += Qi
    mu = np.linalg.solve(Lam, b)
    return mu.reshape(n, d), Lam

def rts(A, Q, H, R, m0, P0, ys):
    n, d = len(ys), len(m0)
    mf, Pf, mp, Pp = [], [], [], []
    m, P = m0.copy(), P0.copy()
    for k in range(n):
        if k > 0:
            m, P = A @ m, A @ P @ A.T + Q
        mp.append(m); Pp.append(P)
        S = H @ P @ H + R
        K = P @ H / S
        m = m + K * (ys[k, 0] - H @ m)
        P = P - np.outer(K, H @ P)
        mf.append(m); Pf.append(P)
    ms, Ps = [mf[-1]], [Pf[-1]]
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ A.T @ np.linalg.inv(Pp[k + 1])
        ms.insert(0, mf[k] + C @ (ms[0] - mp[k + 1]))
        Ps.insert(0, Pf[k] + C @ (Ps[0] - Pp[k + 1]) @ C.T)
    return np.array(mf), np.array(ms), np.array(Ps)
''', globals())

# ---------------------------------------------------------------------------
print("\n[K1] Particle: MAP path = Kalman (RTS) smoother")
exec(r'''
w0, gam, dt, n1 = 1.0, 0.2, 0.05, 160
H = np.array([1.0, 0.0])
R = 0.05 ** 2
m0, P0 = np.zeros(2), np.eye(2)
A, Q = discretise(w0, gam, 0.02, dt)
xs, ys = simulate(A, Q, H, R, np.array([1.0, 0.0]), n1)
mu, Lam = map_path(A, Q, H, R, m0, P0, ys)
mf, ms, Ps = rts(A, Q, H, R, m0, P0, ys)
Cov = np.linalg.inv(Lam)
K1_mean = float(np.max(np.abs(mu - ms)))
K1_cov = max(float(np.max(np.abs(Cov[2*k:2*k+2, 2*k:2*k+2] - Ps[k]))) for k in range(n1))
K1_last = float(np.max(np.abs(mf[-1] - ms[-1])))
K1_rmse_f = float(np.sqrt(np.mean((mf[:, 0] - xs[:, 0]) ** 2)))
K1_rmse_s = float(np.sqrt(np.mean((ms[:, 0] - xs[:, 0]) ** 2)))
''', globals())
print("  damped oscillator, FDT noise kT = 0.02, %d readings, sigma = 0.05" % n1)
print("  position RMSE: filter %.4f, smoother (= MAP path) %.4f" % (K1_rmse_f, K1_rmse_s))
ok("argmin of [OM action + data misfit] = RTS smoother mean (max dev %.1e)" % K1_mean, K1_mean < 1e-9)
ok("inverse Hessian of the path cost = smoother covariance (max dev %.1e): the Laplace "
   "approximation is exact for a Gaussian path measure" % K1_cov, K1_cov < 1e-9)
ok("the forward Kalman filter's last estimate = the smoother's last (filter = forward pass)",
   K1_last < 1e-12)
ok("the smoother (whole path posterior) beats the filter on the past", K1_rmse_s < K1_rmse_f)

# ---------------------------------------------------------------------------
print("\n[K2] Zero assumed noise: the MAP path tends to the best damped-equation path for fixed data")
exec(r'''
A1, Q1 = discretise(w0, gam, 0.02, dt)
xs2, ys2 = simulate(A1, Q1, H, R, np.array([1.0, 0.0]), n1)
K2 = []
for kT in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    A, Q = discretise(w0, gam, kT, dt)
    mu, _ = map_path(A, Q, H, R, m0, P0, ys2)
    # strong constraint: x_k = A^k x0 exactly (Newtonian path), fit x0
    Phi = np.array([H @ np.linalg.matrix_power(A, k) for k in range(n1)])
    Lx = Phi.T @ Phi / R + np.linalg.inv(P0)
    x0s = np.linalg.solve(Lx, Phi.T @ ys2[:, 0] / R + np.linalg.inv(P0) @ m0)
    strong = np.array([np.linalg.matrix_power(A, k) @ x0s for k in range(n1)])
    resid = float(np.sqrt(np.mean([np.sum((mu[k + 1] - A @ mu[k]) ** 2) for k in range(n1 - 1)])))
    K2.append((kT, float(np.max(np.abs(mu - strong))), resid))
K2_slope = float(np.polyfit(np.log([r[0] for r in K2[4:]]), np.log([r[1] for r in K2[4:]]), 1)[0])
''', globals())
for (kT, d_, r_) in K2:
    print("  kT = %.0e   max |MAP - Newtonian fit| = %.3e   rms equation-of-motion residual = %.3e"
          % (kT, d_, r_))
print("  (linear once the noise accumulated over the record, ~ kT x duration, falls below the "
      "measurement noise: kT < 1e-4 here)")
ok("MAP path -> best path obeying the damped equation exactly, as the assumed kT -> 0 (distance falls monotonically, "
   "x1e-3 or more over 6 decades)",
   all(K2[i + 1][1] < K2[i][1] for i in range(len(K2) - 1)) and K2[-1][1] < 1e-3 * K2[0][1])
ok("asymptotically linear in kT (log-slope %.3f for kT <= 1e-5): the data-fitted damped path is the "
   "assumed-noise -> 0 MAP path" % K2_slope, abs(K2_slope - 1) < 0.1)

# ---------------------------------------------------------------------------
print("\n[K3] One update: Bayes = completing the square = Kalman")
x, mm, y, P, R_ = var("x mm y P R_")
assume(P > 0)
assume(R_ > 0)
J = (x - mm) ** 2 / P + (y - x) ** 2 / R_
Kg = P / (P + R_)
xs_ = mm + Kg * (y - mm)
Pp_ = P * R_ / (P + R_)
ok("(x-m)^2/P + (y-x)^2/R = (x - x*)^2/P' + (y-m)^2/(P+R): posterior Gaussian, MAP = mean = x*",
   zero(J - ((x - xs_) ** 2 / Pp_ + (y - mm) ** 2 / (P + R_))))
ok("x* = m + K (y - m) with K = P/(P+R) (Kalman gain), 1/P' = 1/P + 1/R (precisions add)",
   zero(diff(J, x).subs({x: xs_})) and zero(1 / Pp_ - (1 / P + 1 / R_)))

# ---------------------------------------------------------------------------
print("\n[K4] Gravity: orbit determination as Bayes (Gauss and Ceres; EKF)")
exec(r'''
def kepler_angle(el, t):
    n_, e_, om, M0 = el
    M = M0 + n_ * t
    E = M.copy()
    for _ in range(40):
        E = E - (E - e_ * np.sin(E) - M) / (1 - e_ * np.cos(E))
    f = 2 * np.arctan2(np.sqrt(1 + e_) * np.sin(E / 2), np.sqrt(1 - e_) * np.cos(E / 2))
    return f + om

def jac(el, t, h=1e-7):
    J = np.zeros((len(t), 4))
    for i in range(4):
        d = np.zeros(4); d[i] = h
        J[:, i] = (kepler_angle(el + d, t) - kepler_angle(el - d, t)) / (2 * h)
    return J

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def gauss_newton(t, obs, el0, iters=30):
    el = el0.copy()
    for _ in range(iters):
        r = wrap(obs - kepler_angle(el, t))
        J = jac(el, t)
        el = el + np.linalg.lstsq(J, r, rcond=None)[0]
    return el

true = np.array([1.0, 0.3, 0.7, 0.2])            # n (GM = 1, a = 1), e, omega, M0
guess = np.array([1.03, 0.22, 0.55, 0.35])
sig = 0.01
T4 = 4 * np.pi                                   # two orbits

def run(N, seed_obs):
    t = np.linspace(0, T4, N)
    obs = kepler_angle(true, t) + sig * seed_obs.normal(size=N)
    return t, obs, gauss_newton(t, obs, guess)

t200, obs200, est = run(200, rng)
J200 = jac(est, t200)
C200 = sig ** 2 * np.linalg.inv(J200.T @ J200)
mc = np.array([run(200, rng)[2] for _ in range(300)])
emp_sd = mc.std(axis=0)
Jt = jac(true, t200)
lap_sd = np.sqrt(np.diag(sig ** 2 * np.linalg.inv(Jt.T @ Jt)))
bias_z = np.abs(mc.mean(axis=0) - true) / (emp_sd / np.sqrt(300))
sdn = [np.sqrt(np.diag(sig ** 2 * np.linalg.inv(jac(true, np.linspace(0, T4, N)).T
                                                 @ jac(true, np.linspace(0, T4, N)))))[0]
       for N in (50, 200, 800, 3200)]
# sequential EKF on the (static) elements
def ekf(start):
    el = start.copy()
    Pk = np.diag([0.05, 0.15, 0.3, 0.3]) ** 2
    for tk, yk in zip(t200, obs200):
        h = kepler_angle(el, np.array([tk]))[0]
        Hk = jac(el, np.array([tk]))[0]
        S = Hk @ Pk @ Hk + sig ** 2
        Kk = Pk @ Hk / S
        el = el + Kk * wrap(yk - h)
        Pk = Pk - np.outer(Kk, Hk @ Pk)
    return el
el1 = ekf(guess)
el2 = ekf(el1)                                   # second pass, relinearised (iterated EKF)
ekf1_z = np.abs(el1 - est) / np.sqrt(np.diag(C200))
ekf_z = np.abs(el2 - est) / np.sqrt(np.diag(C200))
# Ceres-like short arc: 41 days of a 4.6-yr orbit ~ 0.024 orbit, 20 readings
ts = np.linspace(0, 0.024 * 2 * np.pi, 20)
Cs = sig ** 2 * np.linalg.pinv(jac(true, ts).T @ jac(true, ts))
''', globals())
print("  true (n, e, omega, M0) = %s;  MAP estimate (N = 200) = %s"
      % (np.round(true, 4), np.round(est, 4)))
print("  a = (GM/n^2)^(1/3) = %.5f  (true 1)" % float((1 / est[0] ** 2) ** (1 / 3)))
print("  sd: Monte Carlo %s   Laplace sigma^2 (J^T J)^-1 %s" % (np.round(emp_sd, 6), np.round(lap_sd, 6)))
ok("the MAP Kepler orbit recovers the elements within 4 Laplace sd",
   np.all(np.abs(est - true) < 4 * np.sqrt(np.diag(C200))))
ok("Laplace marginal sds match the scatter of 300 fits at a fixed true orbit within 15 percent; "
   "bias < 3 se", np.all(np.abs(emp_sd / lap_sd - 1) < 0.15) and np.all(bias_z < 3))
print("  sd(n) for N = 50, 200, 800, 3200: %s" % np.round(sdn, 7))
rat = [sdn[i] / sdn[i + 1] for i in range(3)]
ok("posterior width ~ 1/sqrt(N): the ratio of sd(n) per fourfold N converges to 2 (%s)"
   % np.round(rat, 4), rat[0] < rat[1] < rat[2] < 2 and abs(rat[2] - 2) < 0.01)
print("  sequential EKF, one pass from the guess: max %.2f posterior sd from the batch MAP "
      "(linearisation bias of the early readings)" % float(ekf1_z.max()))
ok("a sequential EKF (Kalman, one reading at a time), relinearised once about its own result, "
   "ends at the batch MAP orbit (max %.3f posterior sd)" % float(ekf_z.max()), ekf_z.max() < 0.5)
print("  Ceres-like arc (0.024 orbit, 20 heliocentric angles): sd(n)/n = %.1e vs %.1e over two "
      "orbits -- angles alone barely fix the period; Gauss closed the gap with geocentric\n"
      "  parallax geometry and Kepler's laws as the model (the epistemic prior is the dynamics)"
      % (np.sqrt(Cs[0, 0]), sdn[1]))

# ---------------------------------------------------------------------------
print("\n[K5] Feynman: propagators are exp(i S_cl / hbar); Wick rotation gives diffusion")
xx, x0, t, m, hb, w, s, tau = var("xx x0 t m hb w s tau")
for v_ in (t, m, hb, w, tau):
    assume(v_ > 0)
# free particle
qf = x0 + (xx - x0) * s / t
Sf = integrate(m / 2 * diff(qf, s) ** 2, s, 0, t)
Kf = sqrt(m / (2 * pi * I * hb * t)) * exp(I * Sf / hb)
ok("free particle: S_cl = m (x - x0)^2 / (2t) along the straight path, and "
   "K = sqrt(m/2 pi i hbar t) exp(i S_cl/hbar) solves i hbar K_t = -(hbar^2/2m) K_xx",
   zero(Sf - m * (xx - x0) ** 2 / (2 * t))
   and zero((I * hb * diff(Kf, t) + hb ** 2 / (2 * m) * diff(Kf, xx, 2)) / Kf))
# harmonic oscillator (Mehler)
qh = (x0 * sin(w * (t - s)) + xx * sin(w * s)) / sin(w * t)
Lh = m / 2 * diff(qh, s) ** 2 - m * w ** 2 / 2 * qh ** 2
Sh_int = integrate(Lh, s, 0, t)
Sh = m * w / (2 * sin(w * t)) * ((xx ** 2 + x0 ** 2) * cos(w * t) - 2 * xx * x0)
Kh = sqrt(m * w / (2 * pi * I * hb * sin(w * t))) * exp(I * Sh / hb)
schr = (I * hb * diff(Kh, t) + hb ** 2 / (2 * m) * diff(Kh, xx, 2) - m * w ** 2 * xx ** 2 / 2 * Kh) / Kh
ok("oscillator: the classical path solves q'' = -w^2 q with the end points, and its action is "
   "m w [(x^2 + x0^2) cos wt - 2 x x0] / (2 sin wt)",
   zero(diff(qh, s, 2) + w ** 2 * qh) and zero(qh.subs({s: 0}) - x0) and zero(qh.subs({s: t}) - xx)
   and zero(Sh_int - Sh))
ok("Mehler kernel sqrt(m w / 2 pi i hbar sin wt) exp(i S_cl/hbar) solves Schrodinger's equation "
   "exactly: stationary phase is exact for quadratic actions", zero(schr))
# Wick rotation
G = Kf.subs({t: -I * tau})
G_expected = sqrt(m / (2 * pi * hb * tau)) * exp(-m * (xx - x0) ** 2 / (2 * hb * tau))
ok("Wick rotation t = -i tau: free kernel -> heat kernel exp(-m (x-x0)^2 / 2 hbar tau), "
   "solving G_tau = (hbar/2m) G_xx (diffusion, D = hbar/2m: Nelson; Feynman-Kac)",
   zero((G / G_expected) ** 2 - 1) and zero(diff(G_expected, tau) - hb / (2 * m) * diff(G_expected, xx, 2)))
exec(r'''
xg = np.linspace(-7, 7, 561)
dx = xg[1] - xg[0]
K5 = []
for eps in (0.1, 0.05, 0.025):
    V = 0.5 * xg ** 2
    T = np.sqrt(1 / (2 * np.pi * eps)) * dx * np.exp(
        -((xg[:, None] - xg[None, :]) ** 2 / (2 * eps) + eps * (V[:, None] + V[None, :]) / 2))
    lam = np.sort(np.linalg.eigvalsh(T))[::-1]
    K5.append((eps, float(-np.log(lam[0]) / eps), float(-np.log(lam[1]) / eps)))
''', globals())
for (eps, e0, e1) in K5:
    print("  imaginary-time path integral, eps = %.3f: E0 = %.6f  E1 = %.6f" % (eps, e0, e1))
ok("Euclidean path integral exp(-S_E/hbar) (transfer matrix) gives E0 -> hbar w/2 and "
   "E1 -> 3 hbar w/2 (bp12's zero-point floor; error %.1e at eps = 0.025)" % abs(K5[-1][1] - 0.5),
   abs(K5[-1][1] - 0.5) < 2e-4 and abs(K5[-1][2] - 1.5) < 1e-3
   and abs(K5[-1][1] - 0.5) < abs(K5[0][1] - 0.5))

print("\nUnity: stationary action marks the dominant path of a path weight in three settings")
print("  classical noise   exp(-A_OM / kT)       Laplace, weak friction    [bp9]")
print("  inference         prior over paths      prior mode = damped path; posterior mode = smoother mean [K1-K4]")
print("  quantum           exp(i S / hbar)       stationary phase, hbar->0 [K5]")
print("  and t = -i tau maps the quantum weight onto a diffusion (Feynman-Kac, D = hbar/2m).")

print("\nOntic vs epistemic (kept apart throughout)")
print("  ONTIC (the world's chances): the FDT noise Q ~ 2 gamma kT dt and the path measure")
print("    exp(-A_OM/kT) (K1, K2); the orbit itself, a high-probability Kepler path (bp10, bp11);")
print("    the quantum weight exp(iS/hbar) (K5). The damped path is the world's most probable path,")
print("    with least action its weak-friction limit (bp9).")
print("  EPISTEMIC (the knower's beliefs): the Kalman filter, the RTS smoother, the posterior")
print("    over orbital elements (K1, K3, K4). The knower's prior mode follows the damped path;")
print("    the data move the posterior mode (K3).")
print("  World and knower agree when the knower's prior over paths IS the ontic path measure: K1")
print("    uses the same Q for world and filter, and K4's test (Laplace marginal widths = scatter")
print("    of fits at a fixed true orbit) checks that match. Reality is probabilistic; we learn")
print("    about it by Bayes.")

print("\nAll checks passed.")
