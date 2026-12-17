#!/usr/bin/env sage
# bp9_most_probable_path - DT-Bayesian-plus, classical sector (Interp 25): the damped path is the most
#   probable path; least action (stationary action) is its weak-friction limit
#
# Source (primary): Interp 25 (classical determinism as the high-probability limit); routes chart
#   (route 3, P = 0 with P the pressure); gamma = 0 conservative, gamma > 0 dissipative; Paper A
#   row 3 (F - F_eq = kT KL); bp8 [F1] (the fluctuation-dissipation theorem forces noise wherever
#   gamma > 0).
# Context (standard): Onsager & Machlup 1953 (path probabilities of fluctuations); Freidlin & Wentzell
#   1984 (large deviations of small-noise dynamics); Sanov 1957 (empirical distributions: rate = KL);
#   Kurtz 1970 and van Kampen 1961 (law of large numbers / system-size expansion); Lorenz 1963/1969
#   (finite predictability).
#
# Inputs:
#   context        - the above.
#   identification - the dissipative coupling = friction gamma (a force coefficient) with FDT noise
#                    2 gamma kT (bp8 [F1]); the "size" N of a large-deviation principle = (action
#                    scale) / (noise scale): a family whose noise amplitude scales as N^(-1/2) with an
#                    N-independent cost I, relative discretised path weights at fixed initial data.
#   ansatz         - Euler/Ito discretisation of the Langevin equation; Lorenz-63 with standard
#                    parameters (sigma 10, rho 28, beta 8/3) as the chaotic test system; an
#                    uncertain-frequency rotation as the integrable control (SM Table S2).
#
# Results:
#   [M1] Onsager-Machlup: the probability of a whole path of a Langevin particle (mass M, potential
#        V, friction gamma, FDT noise) is exp(-I), I = (1/4 gamma kT) Int (dS/dx - gamma x')^2 dt,
#        where dS/dx = -(M x'' + V'(x)) is the Euler-Lagrange expression of the classical action
#        S = Int (M x'^2/2 - V) dt. The cost of a path is the square of its failure to make S
#        stationary (with friction).
#   [M2] most probable path: the damped Newtonian path (M x'' + V' + gam x' = 0) costs I = 0
#        exactly; every perturbed path costs I > 0, quadratically in the perturbation; as kT -> 0
#        its relative probability -> 0. The conservative stationary-action path costs
#        gam Int x'^2 dt/(4 kT), linear in gam: least action is the weak-friction limit.
#   [M3] with FDT noise the stationary density is exp(-H/kT) exactly (Fokker-Planck); with any other
#        noise strength it is not: the probability landscape is the Boltzmann weight of the energy.
#   [M4] Sanov: the probability that N samples show frequency a when the law is q falls as
#        exp(-N KL(a||q)) (exact binomials, N up to 10^4), and KL = (F[a] - F_eq)/kT per copy
#        (Paper A row 3); for N copies Delta F_total = N Delta F_copy.
#   [M5] how long determinism lasts: noise eps = N^(-1/2), added at every step from a common initial
#        point and amplified exponentially at rate lambda, reaches a fixed threshold at
#        t* = ln N / (2 lambda) + const (the constant set by the threshold); Lorenz-63 ensembles give
#        slope dt*/d ln(1/eps) = 1/lambda; a harmonic oscillator (lambda = 0) control keeps a
#        spread at t = 40 linear in eps (no logarithmic horizon seen).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


print("=" * 70)
print("bp9_most_probable_path.sage  (DT-Bayesian-plus, classical sector, Interp 25)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[M1] Onsager-Machlup: path cost = (Euler-Lagrange residual of the action)^2 / (4 gamma kT)")
t = var("t", domain="real")
M, gam, kT, dt = var("M gam kT dt", domain="positive")
x = function("x")(t)
V = function("V")
L = M * diff(x, t) ** 2 / 2 - V(x)
xx, vv = var("xx vv")
Lxv = M * vv ** 2 / 2 - V(xx)
EL = (diff(Lxv, xx) - diff(diff(Lxv, vv).subs({xx: x, vv: diff(x, t)}), t)).subs({xx: x, vv: diff(x, t)})
ok("Euler-Lagrange expression of S = Int (M x'^2/2 - V) dt is -(M x'' + V'(x))",
   bool((EL + M * diff(x, t, 2) + diff(V(xx), xx).subs({xx: x})).simplify_full() == 0))
# one Euler-Maruyama step: M dv = (-V'(x) - gam v) dt + sqrt(2 gam kT dt) xi, xi ~ N(0,1)
a, Vp, v0 = var("a Vp v0", domain="real")                  # a = dv/dt along the path, Vp = V'(x_k)
xi = (M * a * dt + (Vp + gam * v0) * dt) / sqrt(2 * gam * kT * dt)
logp = -xi ** 2 / 2
ok("Gaussian step weight: log p = -(M a + V' + gam v)^2 dt / (4 gam kT)",
   bool((logp + (M * a + Vp + gam * v0) ** 2 * dt / (4 * gam * kT)).simplify_full() == 0))
print("  with a = x'', the bracket is M x'' + V' + gam x' = -(dS/dx) + gam x', so")
print("  P[path] ~ exp(-I),  I = (1/4 gam kT) Int (dS/dx - gam x')^2 dt   (Onsager-Machlup).")

# ---------------------------------------------------------------------------
print("\n[M2] Most probable path = the damped Newtonian path; stationary action at weak friction")
exec(r'''
def om_cost(xs, Mv, g, kTv, Vp, h):
    vs = np.diff(xs) / h
    acc = np.diff(vs) / h
    r = Mv * acc + Vp(xs[1:-1]) + g * vs[:-1]
    return float(np.sum(r ** 2) * h / (4 * g * kTv))

Mv, g, kTv, h, nst = 1.0, 0.1, 1.0, 1e-3, 6000
Vp = lambda q: q + 0.3 * q ** 3                     # anharmonic oscillator V = q^2/2 + 0.3 q^4/4
xs = np.zeros(nst + 2); xs[0] = 1.0; xs[1] = 1.0 + 0.5 * h
for k in range(1, nst + 1):                         # the discrete Newtonian path (noise switched off)
    vk = (xs[k] - xs[k - 1]) / h
    xs[k + 1] = xs[k] + h * vk + h * h * (-Vp(xs[k]) - g * vk) / Mv
tt = np.arange(nst + 2) * h
bump = np.sin(np.pi * tt / tt[-1]) ** 2              # fixed endpoints
I0 = om_cost(xs, Mv, g, kTv, Vp, h)
I1 = om_cost(xs + 0.01 * bump, Mv, g, kTv, Vp, h)
I2 = om_cost(xs + 0.02 * bump, Mv, g, kTv, Vp, h)
Ineg = om_cost(xs - 0.01 * bump, Mv, g, kTv, Vp, h)
print("  I(damped Newton) = %.2e;  I(+0.01 bump) = %.4e, I(-0.01) = %.4e, I(+0.02) = %.4e" % (I0, I1, Ineg, I2))
ok("the damped Newtonian path (M x'' + V' + gam x' = 0) costs nothing: I = 0 (to rounding)", I0 < 1e-15)
# 2026-12-17 (Codex v1 #7): with friction the zero-cost path is the DAMPED equation of motion, not a
# stationary path of S = Int (M x'^2/2 - V) dt. The conservative (stationary-action) path costs
# I = gam Int x'^2 dt / (4 kT) > 0, which vanishes linearly as gam -> 0 at fixed kT: least action
# is the weak-friction limit of the most probable path.
def cons_path(Mv, Vp, h, nst):
    ys = np.zeros(nst + 2); ys[0] = 1.0; ys[1] = 1.0 + 0.5 * h
    for k in range(1, nst + 1):
        ys[k + 1] = 2 * ys[k] - ys[k - 1] - h * h * Vp(ys[k]) / Mv
    return ys
ys = cons_path(Mv, Vp, h, nst)
vy = np.diff(ys) / h
Ic = [(gg, om_cost(ys, Mv, gg, kTv, Vp, h), gg * float(np.sum(vy[:-1] ** 2)) * h / (4 * kTv))
      for gg in (0.1, 0.01)]
print("  conservative path under friction gam = 0.1, 0.01: I = %.4f, %.5f (gam Int x'^2/4kT = %.4f, %.5f)"
      % (Ic[0][1], Ic[1][1], Ic[0][2], Ic[1][2]))
ok("perturbed paths cost I > 0 in both directions", I1 > 0 and Ineg > 0)
ok("cost is quadratic in the perturbation (I(2a)/I(a) = %.3f; 4 up to the anharmonic term)" % (I2 / I1),
   abs(I2 / I1 - 4) < 0.05)
rat = [np.exp(-I1 * 1.0 / s) for s in (1.0, 1e-2, 1e-4)]
print("  relative probability of the 0.01 bump at kT = 1, 1e-2, 1e-4: %.3e, %.3e, %.3e" % tuple(rat))
ok("as kT -> 0 every path off the damped Newtonian one is exponentially suppressed (determinism = kT -> 0 limit)",
   rat[0] > rat[1] > rat[2] and rat[2] < 1e-3)
''', globals())
ok("the stationary-action (conservative) path costs gam Int x'^2 dt/(4 kT) > 0 under friction, and "
   "this cost falls linearly with gam (ratio %.2f for a tenfold cut): least action = weak-friction limit"
   % (Ic[0][1] / Ic[1][1]),
   all(abs(c / p - 1) < 1e-3 for (gg, c, p) in Ic) and abs(Ic[0][1] / Ic[1][1] - 10) < 0.01)

# ---------------------------------------------------------------------------
print("\n[M3] The stationary probability landscape is exp(-H/kT) iff the noise obeys FDT")
q, p_, c = var("q p_ c", domain="real")
U = function("U")
H = p_ ** 2 / (2 * M) + U(q)
rho = exp(-H / kT)
vel = p_ / M


def fp_residual(Dp):              # dq = (p/M) dt; dp = (-U' - gam p/M) dt + sqrt(Dp) dW
    drift_p = -diff(U(q), q) - gam * vel
    return (-diff(vel * rho, q) - diff(drift_p * rho, p_) + Dp / 2 * diff(rho, p_, 2)) / rho


ok("Fokker-Planck stationary with momentum noise 2 gam kT (FDT): exp(-H/kT), any potential U",
   bool(fp_residual(2 * gam * kT).simplify_full() == 0))
res_c = fp_residual(2 * c * gam * kT).simplify_full()
ok("with noise 2 c gam kT the residual is (c - 1) x (nonzero): Boltzmann only at c = 1",
   bool((res_c / (c - 1)).simplify_full() != 0) and bool(res_c.subs({c: 1}).simplify_full() == 0))
print("  => the most-probable-path landscape is the energy, weighted by 1/kT: the dissipative coupling")
print("     (gam) and its noise (gam kT) are one thing, and they hand the classical path its probability.")

# ---------------------------------------------------------------------------
print("\n[M4] Sanov: the price of a deviation is KL, which is free energy / kT (Paper A row 3)")
qv, av = QQ(3) / 10, QQ(1) / 2
KL = RR(av * log(av / qv) + (1 - av) * log((1 - av) / (1 - qv)))
errs = []
for N in (100, 1000, 10000):
    k = Integer(av * N)
    logP = RR(log(binomial(N, k))) + k * RR(log(qv)) + (N - k) * RR(log(1 - qv))
    errs.append(abs(-logP / N - KL))
    print("  N = %5d: -(1/N) log P(frequency %s) = %.6f;  KL(a||q) = %.6f" % (N, av, -logP / N, KL))
ok("-(1/N) log P -> KL(a||q) (errors %.1e, %.1e, %.1e, shrinking ~ log N / 2N)" % tuple(errs),
   errs[0] > errs[1] > errs[2] and errs[2] < 1e-3)
E0, E1, a1 = var("E0 E1 a1", domain="real")
Z = exp(-E0 / kT) + exp(-E1 / kT)
q0, q1 = exp(-E0 / kT) / Z, exp(-E1 / kT) / Z
a0 = 1 - a1
F_a = a0 * E0 + a1 * E1 + kT * (a0 * log(a0) + a1 * log(a1))
F_eq = -kT * log(Z)
KLs = a0 * log(a0 / q0) + a1 * log(a1 / q1)
ok("F[a] - F_eq = kT KL(a || Boltzmann) exactly (two levels)",
   bool((F_a - F_eq - kT * KLs).simplify_log().simplify_full() == 0)
   or bool((F_a - F_eq - kT * KLs).canonicalize_radical().simplify_full() == 0)
   or bool((F_a - F_eq - kT * KLs).log_expand().simplify_full() == 0))
print("  => a deviation of N degrees of freedom costs exp(-N KL) = exp(-N (F_copy - F_eq,copy)/kT): the classical")
print("     (most probable) behaviour is the free-energy minimum, sharp as N -> infinity.")

# ---------------------------------------------------------------------------
print("\n[M5] How long determinism lasts: t* = ln N / (2 lambda) + const (fixed threshold)")
exec(r'''
def lorenz(S):
    x_, y_, z_ = S[:, 0], S[:, 1], S[:, 2]
    return np.stack([10.0 * (y_ - x_), x_ * (28.0 - z_) - y_, x_ * y_ - 8.0 / 3.0 * z_], -1)


def rk4(f, S, h):
    k1 = f(S); k2 = f(S + h / 2 * k1); k3 = f(S + h / 2 * k2); k4 = f(S + h * k3)
    return S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def horizon(f, S0, eps, n=64, h=0.002, Tmax=60.0, thr=1.0, seed=3):
    rng = np.random.default_rng(seed)
    S = np.tile(S0, (n, 1)); t_ = 0.0
    while t_ < Tmax:
        S = rk4(f, S, h) + eps * np.sqrt(h) * rng.standard_normal(S.shape); t_ += h
        if np.std(S[:, 0]) > thr:
            return t_, None
    return None, float(np.std(S[:, 0]))


S0 = np.array([1.0, 1.0, 20.0])
for _ in range(5000):
    S0 = rk4(lorenz, S0[None, :], 0.002)[0]          # start on the attractor
epss = [1e-3, 1e-6, 1e-9, 1e-12]
ts = [horizon(lorenz, S0, e)[0] for e in epss]
lnN = [np.log(1.0 / e ** 2) for e in epss]
slope = np.polyfit([np.log(1.0 / e) for e in epss], ts, 1)[0]
print("  Lorenz: noise eps = %s -> horizon t* = %s" % (epss, [round(x_, 2) for x_ in ts]))
print("  slope dt*/d ln(1/eps) = %.3f;  1/lambda_Lorenz = 1/0.9056 = %.3f" % (slope, 1 / 0.9056))
ok("chaotic horizon grows only logarithmically: slope within 25% of 1/lambda", abs(slope * 0.9056 - 1) < 0.25)
ok("t* = ln N / (2 lambda) + const with N = 1/eps^2: each 10^6 in N buys ~ln(10^6)/(2 lambda) = 7.6",
   all(abs((ts[i + 1] - ts[i]) - np.log(1e6) / (2 * 0.9056)) < 2.5 for i in range(3)))


def sho(S):
    return np.stack([S[:, 1], -S[:, 0], 0 * S[:, 2]], -1)


sp = [horizon(sho, np.array([1.0, 0.0, 0.0]), e, Tmax=40.0)[1] for e in (1e-6, 1e-9)]
print("  harmonic oscillator (lambda = 0), spread at t = 40: eps 1e-6 -> %.2e, 1e-9 -> %.2e" % tuple(sp))
ok("integrable control: no logarithmic horizon seen by t = 40, spread linear in eps (ratio %.0f vs 1000)" % (sp[0] / sp[1]),
   sp[0] < 1e-4 and 800 < sp[0] / sp[1] < 1250)
lam_leaf, N_leaf = 0.17, 1.0 / 4e-17
print("  falling leaf (bp8): lambda %.2f, N = W l / kT = %.1e -> t* = %.0f time units, against a fall"
      % (lam_leaf, N_leaf, np.log(N_leaf) / (2 * lam_leaf)))
print("  time of ~300: thermal noise reaches the landing point well before the leaf does (bp8 [F4]).")
''', globals())

print("\n  => Classical determinism is the large-N, low-noise limit of a probabilistic process: the")
print("     damped path is the most probable path, sharp as exp(-N I), and stationary action is its")
print("     weak-friction limit; chaos spends that sharpness at rate 2 lambda, so the deterministic")
print("     window is t* = ln N / (2 lambda) up to a threshold constant.")
print("\nAll checks passed.")
