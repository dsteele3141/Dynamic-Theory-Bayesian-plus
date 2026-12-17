#!/usr/bin/env sage
# bp21_fluctuation_theorems - DT-Bayesian-plus, thermodynamic sector (Interps 25, 27): the second
#   law of macroscopic thermodynamics is the high-probability limit of exact fluctuation theorems
#
# Source (primary): DT's second law (an input of the framework, SM Table S2); Paper A row 3
#   (F - F_eq = kT KL); bp9 M4 (Sanov: macroscopic deviations cost kT KL); bp17 (macro-law mean
#   squared error O(1/N)).
# Context (standard): Jarzynski equality <exp(-W/kT)> = exp(-dF/kT) (Jarzynski 1997); Crooks
#   fluctuation theorem P_F(W)/P_R(-W) = exp((W - dF)/kT) (Crooks 1999); Jensen's inequality;
#   overdamped Langevin dynamics in a harmonic trap (Seifert 2012 review).
#
# Inputs:
#   context        - the above.
#   identification - work and free energy are DT's first-law work term and Paper A's F.
#   ansatz         - an overdamped Brownian particle (gamma = kT = 1) in a harmonic trap, dragged
#                    at constant speed or stiffened linearly in time (trap stiffness k, written
#                    kappa in the SM), starting in equilibrium, in a common bath at temperature T.
#
# Results:
#   [T1] JARZYNSKI. Dragged trap (dF = 0): <exp(-W)> = 1 while <W> > 0, and W is Gaussian with
#        mean v^2 [tau - (1 - e^{-k tau})/k] and variance 2kT<W>. Stiffened trap (k 1 -> 4,
#        dF = kT ln 2): <exp(-W)> = 1/2 while <W> > dF. The reverse estimator exp(-W_R) has a
#        finite first and an infinite second moment for this protocol (Codex v2), so the reverse
#        check uses the exact expectation of the discretised Gaussian process,
#        det(I + dk C)^(-1/2) with C the pre-increment position covariance (0.4998 and 2.0023
#        against the continuum targets 1/2 and 2), not a 3-SE Monte Carlo test; the Monte Carlo
#        value is printed without an error bar, as an illustration. Exact Gaussian identity
#        <exp(-bW)> = exp(-b mu + b^2 sigma^2/2) = 1 iff sigma^2 = 2 mu/b.
#   [T2] CROOKS. Forward (k 1 -> 4) and reverse (k 4 -> 1) work distributions satisfy
#        ln[P_F(W)/P_R(-W)] = W - dF: theoretical slope 1 and crossing at W = dF (fitted 0.989
#        and 0.695 against dF = 0.693). Each histogram is
#        normalised by its FULL sample size (separate density=True normalisation on a window
#        shifts the crossing by ln(Z_R/Z_F); Codex v2).
#   [T3] THE SECOND LAW AS A LIMIT. In the dragged trap the work is Gaussian with mean
#        dissipation mu = <W> - dF per copy; single trajectories "violate" W >= dF with
#        probability Phi(-sqrt(mu/2kT)) with the analytic mu (matches simulation); for N
#        independent copies the probability that the total work falls below N dF is
#        Phi(-sqrt(N mu/2kT)) <= exp(-N mu/4kT)/2 (a logarithmic rate mu/4kT per copy), so the
#        deterministic second law W >= dF is the N -> oo limit, sharp as e^{-N I} (bp9 M4). For
#        general independent copies with positive mean dissipation the law of large numbers
#        suffices.
#   [T4] (print) Scale: a mole-scale work of 1 J at 300 K has mu/kT ~ 2e20 (the exponential
#        estimate assumes Gaussian work).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e)
    for f in (lambda u: u.simplify_full(), lambda u: u.expand().simplify_full(),
              lambda u: u.canonicalize_radical()):
        try:
            if bool(f(e) == 0):
                return True
        except Exception:
            pass
    return False


print("=" * 70)
print("bp21_fluctuation_theorems.sage  (DT-Bayesian-plus: the second law as a limit)")
print("=" * 70)

exec(r'''
rng = np.random.default_rng(21)
def dragged(k=4.0, v=0.5, tau=2.0, dt=1e-3, n=100000):
    x = rng.standard_normal(n) / np.sqrt(k)            # equilibrium in the trap at lambda = 0
    lam = 0.0; W = np.zeros(n); s = np.sqrt(2*dt)
    for _ in range(int(tau/dt)):
        dlam = v*dt
        W += -k*(x - lam)*dlam                          # dH/dlambda dlambda, at the current x
        lam += dlam
        x += -k*(x - lam)*dt + s*rng.standard_normal(n)
    return W
def stiffen(k0, k1, tau=1.0, dt=1e-3, n=100000):
    x = rng.standard_normal(n) / np.sqrt(k0)
    W = np.zeros(n); s = np.sqrt(2*dt); steps = int(tau/dt); dk = (k1 - k0)/steps; k = k0
    for _ in range(steps):
        W += 0.5*x*x*dk
        k += dk
        x += -k*x*dt + s*rng.standard_normal(n)
    return W
Wd = dragged()
Wf = stiffen(1.0, 4.0)
Wr = stiffen(4.0, 1.0)
''', globals())

# ---------------------------------------------------------------------------
print("\n[T1] Jarzynski: exact for every trajectory ensemble, second law on average")
k_, v_, tau_ = 4.0, 0.5, 2.0
mu_th = v_ ** 2 * (tau_ - (1 - np.exp(-k_ * tau_)) / k_)
exec(r'''
def stats(W, dF):
    e = np.exp(-W); n = len(W)
    return float(np.mean(e)), float(np.std(e)/np.sqrt(n)), float(np.mean(W)), float(np.std(W)/np.sqrt(n)), float(np.var(W))
jd = stats(Wd, 0.0)
jf = stats(Wf, np.log(2.0))
jr = stats(Wr, -np.log(2.0))
''', globals())
print("  dragged trap: <e^-W> = %.4f +- %.4f, <W> = %.4f +- %.4f (theory %.4f), Var W = %.4f (2<W> = %.4f)"
      % (jd[0], jd[1], jd[2], jd[3], mu_th, jd[4], 2 * jd[2]))
ok("dragged trap (dF = 0): <exp(-W)> = 1 within 3 SE, while <W> > 0 (dissipated work)", abs(jd[0] - 1) < 3 * jd[1] and jd[2] > 10 * jd[3])
ok("dragged trap: <W> = v^2 [tau - (1 - e^{-k tau})/k] within 3 SE + dt bias, and Var W = 2kT <W> (Gaussian work, to 3%)",
   abs(jd[2] - mu_th) < 3 * jd[3] + 2e-3 and abs(jd[4] / (2 * jd[2]) - 1) < 0.03)
print("  stiffened trap k 1 -> 4: <e^-W> = %.4f +- %.4f (e^-dF = 0.5), <W> = %.4f > dF = ln 2 = %.4f" % (jf[0], jf[1], jf[2], np.log(2)))
print("  reverse k 4 -> 1:        <e^-W> = %.4f (Monte Carlo illustration; infinite-variance estimator, no error bar; e^+dF = 2)" % jr[0])
exec(r'''
def exact_moment(k0, k1, m, tau=1.0, dt=1e-3):
    # x_0 ~ N(0, 1/k0); x_{i+1} = a_i x_i + sqrt(2dt) xi_i, a_i = 1 - k_{i+1} dt; W = (dk/2) sum_{i<steps} x_i^2.
    # E[exp(-m W)] = det(I + m dk C)^(-1/2) if I + m dk C > 0, else infinite.
    steps = int(tau/dt); dk = (k1 - k0)/steps
    a = np.array([1 - (k0 + dk*(i+1))*dt for i in range(steps)])
    V = np.empty(steps); V[0] = 1.0/k0
    for i in range(steps-1): V[i+1] = a[i]**2*V[i] + 2*dt
    L = np.concatenate([[0.0], np.cumsum(np.log(a[:steps-1]))])   # log prod a_0..a_{j-1}
    i_, j_ = np.meshgrid(np.arange(steps), np.arange(steps), indexing='ij')
    lo = np.minimum(i_, j_); hi = np.maximum(i_, j_)
    C = V[lo]*np.exp(L[hi] - L[lo])
    ev = np.linalg.eigvalsh(np.eye(steps) + m*dk*C)
    return (float(np.exp(-0.5*np.sum(np.log(ev)))) if ev.min() > 0 else float('inf')), float(ev.min())
exF, _ = exact_moment(1.0, 4.0, 1)
exR, _ = exact_moment(4.0, 1.0, 1)
exR2, mR2 = exact_moment(4.0, 1.0, 2)
''', globals())
print("  exact (discretised Gaussian): <e^-W_F> = %.5f, <e^-W_R> = %.5f; <e^-2W_R> = %s (min eigenvalue %.4f)"
      % (exF, exR, "infinite" if exR2 == float('inf') else "%.3f" % exR2, mR2))
print("  Monte Carlo reverse value above is an illustration only: its estimator has infinite variance")
ok("stiffened trap: <exp(-W)> = exp(-dF) = 1/2 (forward) and 2 (reverse), dF = (kT/2) ln(k1/k0): exact for the discretised process to 0.5%, and the forward Monte Carlo within 3 SE + 0.5%",
   abs(exF - 0.5) < 2.5e-3 and abs(exR - 2.0) < 1e-2 and abs(jf[0] - 0.5) < 3 * jf[1] + 2.5e-3)
ok("reverse estimator exp(-W_R) has infinite second moment (I + 2 dk C not positive definite)", exR2 == float('inf'))
ok("second law on average (Jensen): <W> > dF forward and <W_R> > -dF reverse", jf[2] > np.log(2) and jr[2] > -np.log(2))

b, mu, sig2, w = var("b mu sig2 w")
for s_ in (b, sig2):
    assume(s_ > 0)
gauss = exp(-(w - mu) ** 2 / (2 * sig2)) / sqrt(2 * pi * sig2)
J = integrate(exp(-b * w) * gauss, w, -oo, oo)
ok("Gaussian work: <exp(-bW)> = exp(-b mu + b^2 sigma^2/2) (exact integral)", zero(J - exp(-b * mu + b ** 2 * sig2 / 2)))
ok("... = 1 (Jarzynski with dF = 0) iff sigma^2 = 2 mu/b: fluctuation and dissipation are tied", zero(J.subs({sig2: 2 * mu / b}) - 1))

# ---------------------------------------------------------------------------
print("\n[T2] Crooks: forward and reverse work distributions")
exec(r'''
dF = np.log(2.0)
bins = np.linspace(-1.0, 3.0, 81)
cF, _ = np.histogram(Wf, bins=bins); cR, _ = np.histogram(-Wr, bins=bins)
bw = bins[1] - bins[0]
hF = cF/(len(Wf)*bw); hR = cR/(len(Wr)*bw)          # normalised by the FULL sample sizes
outF = 1 - cF.sum()/len(Wf); outR = 1 - cR.sum()/len(Wr)
mid = 0.5*(bins[1:] + bins[:-1])
sel = (cF >= 300) & (cR >= 300)
lr = np.log(hF[sel]/hR[sel])
slope, icpt = np.polyfit(mid[sel], lr, 1)
cross = -icpt/slope
nsel = int(np.sum(sel))
''', globals())
print("  mass outside [-1, 3]: forward %.4f, reverse %.4f" % (outF, outR))
print("  ln[P_F(W)/P_R(-W)] fitted over %d bins: slope %.4f (theory 1), crossing at W = %.4f (dF = %.4f)" % (nsel, slope, cross, dF))
ok("Crooks: ln[P_F(W)/P_R(-W)] = (W - dF)/kT: slope within 5% of 1, crossing within 0.05 of dF",
   nsel >= 10 and abs(slope - 1) < 0.05 and abs(cross - dF) < 0.05)

# ---------------------------------------------------------------------------
print("\n[T3] The second law is the high-probability limit")
exec(r'''
from scipy.stats import norm
frac = float(np.mean(Wd < 0.0)); se_f = float(np.sqrt(frac*(1-frac)/len(Wd)))
mu_d = float(mu_th)                                  # analytic continuum mean, not the sample mean
pred = float(norm.cdf(-np.sqrt(mu_d/2)))
tab = [(N, float(norm.cdf(-np.sqrt(N*mu_d/2))), float(0.5*np.exp(-N*mu_d/4))) for N in (1, 10, 100, 1000)]
''', globals())
print("  dragged trap: P(W < dF = 0) = %.4f +- %.4f; Gaussian prediction Phi(-sqrt(<W>/2kT)) = %.4f" % (frac, se_f, pred))
ok("single trajectories 'violate' W >= dF with probability Phi(-sqrt(mu/2kT)) (simulation within 3 SE + 0.003)",
   frac > 0.05 and abs(frac - pred) < 3 * se_f + 3e-3)
for N_, P_, B_ in tab:
    print("  N = %4d copies: P(total W < dF) = %.2e  (bound e^{-N mu/4kT}/2 = %.2e)" % (N_, P_, B_))
x_ = var("x_")
assume(x_ > 0)
ok("Gaussian tail bound Phi(-x) <= e^{-x^2/2}/2 (checked at x = 0.5, 1, 2, 4, 8)",
   all(float(0.5 * erfc(xx / sqrt(2))) <= float(0.5 * exp(-xx ** 2 / 2)) for xx in (0.5, 1, 2, 4, 8)))
ok("violation probability falls monotonically to < 1e-20 by N = 1000: the deterministic second law is the N -> oo limit",
   all(tab[i][1] > tab[i + 1][1] for i in range(3)) and tab[-1][1] < 1e-20 and all(P_ <= B_ for _, P_, B_ in tab))

# ---------------------------------------------------------------------------
print("\n[T4] (print) Scale")
print("  1 J of dissipated work at 300 K: <W>/kT = %.1e, so P(violation) ~ exp(-%.0e)" % (1 / (1.380649e-23 * 300), 1 / (4 * 1.380649e-23 * 300)))
print("  => the second law of macroscopic thermodynamics is exact only as a limit; for one molecule it is")
print("     a statement about averages (Jarzynski) and about likelihoods (Crooks).")

print("\nAll checks passed.")
