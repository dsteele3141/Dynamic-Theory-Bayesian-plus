#!/usr/bin/env sage
# bp17_predictive_closure - DT-Bayesian-plus: Interp 27 made precise. Which level is
#   foundational? The one whose own variables predict its future as well as the micro details do
#   (predictive / informational closure). Plus the Loschmidt check: the bottom-up arrow needs a
#   special initial state.
#
# Source (primary): Interp 27 (micro from macro); bp9 (deterministic window), bp12 (finite
#   information; chaos uses one nat per Lyapunov time), bp8/bp13 (ontic FDT noise); CP3 (arrow of
#   time: the sign of dS is the only time-odd input; the low-entropy start is not supplied).
# Context (standard): Kemeny-Snell lumpability (1960); Ehrenfest urn (1907); Kac ring (1956/1959);
#   Loschmidt reversibility objection; causal emergence and informational closure (Hoel, Albantakis
#   & Tononi 2013; Rosas et al. 2024, "software in the natural world"); Boltzmann entropy.
#
# Inputs:
#   context        - the above.
#   identification - "level L is foundational for a process" := L's variables are predictively
#                    closed (micro detail adds no information about L's future beyond L's present);
#                    the noise that erases micro detail is DT's ontic noise (bp8, bp12, bp13).
#   ansatz         - the micro models (Ehrenfest urn; Kac ring with resampled markers, its refresh
#                    rule and initial ensemble) (SM Table S2). Their extension to generic many-body
#                    dynamics is not checked here.
#
# Results:
#   [F1] Exact closure (Ehrenfest urn, N = 10, 1024 micro states, exact over QQ): the count n is
#        lumpable (Kemeny-Snell); P(n_tau | micro_0) depends only on n_0 for tau = 1..6, so the
#        micro detail carries exactly zero extra information. The macro chain has its own second
#        law: KL to the binomial never rises. The urn moves one ball per step, so the count's
#        parity alternates and, from n = 10, KL tends to ln 2, not 0 (one bit of parity is kept
#        forever; Codex v7). A lazy urn (each step: stay with probability 1/2) is aperiodic; its
#        micro chain is lumpable too and its KL tends to 0.
#   [F2] Closure is a property, not automatic: with unequal ball rates the same coarse-graining
#        fails Kemeny-Snell and micro detail carries information (> 0) about the macro future.
#   [F3] Kac ring (deterministic, reversible, recurrent): the macro law delta(t) = (1 - 2 mu)^t
#        delta_0 holds with rms deviations ~ N^-1/2 (mean squared O(1/N)); exact recurrence at 2N
#        steps; exact reversal.
#   [F4] Predictive closure with ontic noise (all colours start at +1; independent markers with
#        density mu, each refreshed after a move with probability p; Y = mean colour at t,
#        M = initial marker pattern; 2t < N): the prediction error
#        given the full micro state rises to that of the macro law; the fraction of the macro
#        law's mean squared error that the starting markers remove, R = Var(E[Y|M])/Var(Y), falls
#        from 100% (t = 1) to 45% (t = 6), 3.2% (t = 21) and 0.1% (t = 40), computed EXACTLY by a
#        finite sum over path overlaps, offsets 0 <= d < t (Codex v2), and matched by the
#        simulation's pooled estimate -- micro detail stops mattering (approximate mean-square
#        closure; only the equal-rate urn is exactly lumpable), and the macro law's mean squared
#        error is O(1/N). Without noise micro predicts forever but needs all 2N bits exactly
#        (bp12).
#   [F5] Loschmidt: the actual evolved state reverses exactly to delta_0, but among 10^4 random
#        micro states with the same macro value none does; the Boltzmann count puts the special
#        set at exp(-dS) (print). The bottom-up arrow needs a low-entropy start (a premise);
#        DT takes the second law as a premise (CP3). Recorded in the premise ledger (SM S6,
#        Table S3).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


print("=" * 70)
print("bp17_predictive_closure.sage  (DT-Bayesian-plus: Interp 27 made precise)")
print("=" * 70)


def urn_chain(N, rates):
    """micro chain on {0,1}^N: ball i (in urn A if bit = 1) is picked with prob rates[i]/sum and
    switches urn. Exact over QQ."""
    S = 2 ** N
    tot = sum(rates)
    T = matrix(QQ, S, S)
    for s in range(S):
        for i in range(N):
            T[s, s ^^ (1 << i)] += QQ(rates[i]) / tot
    return T


def popcount(s):
    return bin(s).count("1")


def lumpable(T, N):
    S = 2 ** N
    blocks = [[s for s in range(S) if popcount(s) == k] for k in range(N + 1)]
    for blk in blocks:
        ref = None
        for s in blk:
            row = tuple(sum(T[s, u] for u in b2) for b2 in blocks)
            if ref is None:
                ref = row
            elif row != ref:
                return False
    return True


# ---------------------------------------------------------------------------
print("\n[F1] Exact closure: the Ehrenfest urn")
N1 = 10
T1 = urn_chain(N1, [1] * N1)
ok("Kemeny-Snell: every micro state with the same count n has the same transition "
   "probabilities into each count (exact over QQ, 1024 states)", lumpable(T1, N1))
S1 = 2 ** N1
blocks = [[s for s in range(S1) if popcount(s) == k] for k in range(N1 + 1)]
Bmat = matrix(QQ, S1, N1 + 1, lambda s, k: 1 if popcount(s) == k else 0)
same = True
Tt = identity_matrix(QQ, S1)
for tau in range(1, 7):
    Tt = Tt * T1
    Pm = Tt * Bmat                          # P(n_tau | micro_0), exact
    for blk in blocks:
        if any(Pm.row(s) != Pm.row(blk[0]) for s in blk):
            same = False
ok("P(n_tau | micro_0) depends only on n_0 for tau = 1..6 (exact): the micro detail carries "
   "exactly zero extra information about the macro future", same)
exec(r'''
import numpy as np
from math import comb
Nn = 10
M = np.zeros((Nn + 1, Nn + 1))
for n in range(Nn + 1):
    if n > 0: M[n, n - 1] = n / Nn
    if n < Nn: M[n, n + 1] = (Nn - n) / Nn
binom = np.array([comb(Nn, n) for n in range(Nn + 1)], dtype=float) / 2 ** Nn
p = np.zeros(Nn + 1); p[Nn] = 1.0
F1_kl = []
for t in range(40):
    q = p[p > 0]; b = binom[p > 0]
    F1_kl.append(float(np.sum(q * np.log(q / b))))
    p = p @ M                                 # the urn itself: one ball per step (periodic)
p = np.zeros(Nn + 1); p[Nn] = 1.0
F1_kl_lazy = []
for t in range(40):
    q = p[p > 0]; b = binom[p > 0]
    F1_kl_lazy.append(float(np.sum(q * np.log(q / b))))
    p = 0.5 * (p + p @ M)                     # lazy urn: stay with probability 1/2 (aperiodic)
''', globals())
print("  urn (one ball per step): KL(p_n(t) || binomial) at t = 0, 5, 10, 20, 39: %s;  ln 2 = %.8f"
      % (" ".join("%.8f" % F1_kl[i] for i in (0, 5, 10, 20, 39)), float(log(2))))
ok("the closed macro chain has its own second law: KL to the equilibrium binomial never rises "
   "(%.3f -> %.8f); the count's parity alternates, so from n = 10 KL tends to ln 2, not 0 (excess %.1e "
   "at t = 39): one bit of parity is kept" % (F1_kl[0], F1_kl[-1], F1_kl[-1] - float(log(2))),
   all(F1_kl[i + 1] <= F1_kl[i] + 1e-12 for i in range(len(F1_kl) - 1))
   and F1_kl[-1] >= float(log(2)) - 1e-12 and F1_kl[-1] - float(log(2)) < 1e-2)
T1L = (identity_matrix(QQ, S1) + T1) / 2
print("  lazy urn: KL at t = 0, 5, 10, 20, 39: %s"
      % " ".join("%.4f" % F1_kl_lazy[i] for i in (0, 5, 10, 20, 39)))
ok("lazy urn (stay with probability 1/2 at the micro level): still exactly lumpable (Kemeny-Snell over QQ), "
   "aperiodic, and its macro KL never rises and tends to 0 (%.1e at t = 39)" % F1_kl_lazy[-1],
   lumpable(T1L, N1)
   and all(F1_kl_lazy[i + 1] <= F1_kl_lazy[i] + 1e-12 for i in range(len(F1_kl_lazy) - 1))
   and F1_kl_lazy[-1] < 1e-2)

# ---------------------------------------------------------------------------
print("\n[F2] Closure is not automatic: unequal rates break it")
N2 = 8
rates2 = [1, 1, 1, 1, 3, 3, 3, 3]
T2 = urn_chain(N2, rates2)
ok("with ball rates (1,1,1,1,3,3,3,3) the count n is NOT lumpable (Kemeny-Snell fails)",
   not lumpable(T2, N2))
exec(r'''
def cond_mi(Tn, N, tau):
    """I(micro_0 ; n_tau | n_0) in nats, micro_0 uniform within each block."""
    S = 2 ** N
    Tt = np.linalg.matrix_power(Tn, tau)
    pc = np.array([bin(s).count("1") for s in range(S)])
    Pm = np.zeros((S, N + 1))
    for k in range(N + 1):
        Pm[:, k] = Tt[:, pc == k].sum(axis=1)
    I = 0.0
    for k in range(N + 1):
        rows = Pm[pc == k]
        avg = rows.mean(axis=0)
        w = (pc == k).sum() / S
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(rows > 0, rows * np.log(rows / avg), 0.0)
        I += w * terms.sum(axis=1).mean()
    return float(I)
''', globals())
T2n = np.array(T2, dtype=float)
T1n = np.array(urn_chain(8, [1] * 8), dtype=float)
mi2 = [cond_mi(T2n, 8, tau) for tau in (1, 2, 4, 8, 16)]
mi1 = [cond_mi(T1n, 8, tau) for tau in (1, 2, 4, 8, 16)]
print("  I(micro_0; n_tau | n_0), tau = 1, 2, 4, 8, 16: unequal rates %s; equal rates %s"
      % (" ".join("%.1e" % v for v in mi2), " ".join("%.0e" % abs(v) for v in mi1)))
ok("micro detail is informative when closure fails (I = %.1e nats at tau = 1) and exactly 0 "
   "when it holds" % mi2[0], mi2[0] > 1e-3 and max(abs(v) for v in mi1) < 1e-12)

# ---------------------------------------------------------------------------
print("\n[F3] Kac ring: reversible, recurrent micro dynamics; a closed macro law")
exec(r'''
rng = np.random.default_rng(17)
def kac_step(c, m):
    return np.roll(c * np.where(m, -1, 1), 1)
def kac_back(c, m):
    return np.roll(c, -1) * np.where(m, -1, 1)
mu = 0.05
F3_dev = []
for N in (500, 2000, 8000, 32000):
    devs = []
    for _ in range(8):
        m = rng.random(N) < mu
        c = np.ones(N)
        mu_eff = m.mean()
        d = []
        for t in range(40):
            d.append(abs(c.mean() - (1 - 2 * mu_eff) ** t))
            c = kac_step(c, m)
        devs.append(max(d))
    F3_dev.append((N, float(np.mean(devs))))
F3_slope = float(np.polyfit(np.log([a for a, b in F3_dev]), np.log([b for a, b in F3_dev]), 1)[0])
Nr = 600
m = rng.random(Nr) < mu
c0 = np.where(rng.random(Nr) < 0.5, 1.0, -1.0)
c = c0.copy()
first_return = None
for t in range(1, 2 * Nr + 1):
    c = kac_step(c, m)
    if first_return is None and np.array_equal(c, c0) and t > 0:
        first_return = t
F3_rec = np.array_equal(c, c0)
c = np.ones(Nr)
for t in range(37):
    c = kac_step(c, m)
for t in range(37):
    c = kac_back(c, m)
F3_rev = np.array_equal(c, np.ones(Nr))
''', globals())
for (N, dv) in F3_dev:
    print("  N = %6d: max |delta(t) - (1 - 2 mu)^t| over t < 40 = %.4f" % (N, dv))
ok("macro law delta(t) = (1 - 2 mu)^t delta_0 with deviations ~ N^-1/2 (log-slope %.3f)" % F3_slope,
   abs(F3_slope + 0.5) < 0.1)
ok("the micro dynamics is recurrent (exact return at 2N = %d steps; first return %s) and "
   "reversible (exact reversal after 37 steps)" % (2 * Nr, first_return), F3_rec and F3_rev)

# ---------------------------------------------------------------------------
print("\n[F4] Predictive closure with ontic noise: micro detail stops mattering")
exec(r'''
def noisy_run(m0, N, steps, p, R):
    """R noise realisations from the same micro state (all balls white, markers m0)."""
    C = np.ones((R, N))
    Mk = np.tile(m0, (R, 1))
    out = np.zeros((steps + 1, R))
    out[0] = 1.0
    for t in range(1, steps + 1):
        C = np.roll(C * np.where(Mk, -1, 1), 1, axis=1)
        res = rng.random((R, N)) < p
        Mk = np.where(res, rng.random((R, N)) < mu, Mk)
        out[t] = C.mean(axis=1)
    return out
N4, p4, steps, R, K = 1000, 0.2, 40, 120, 40
runs = []
for _ in range(K):
    m0 = rng.random(N4) < mu
    runs.append(noisy_run(m0, N4, steps, p4, R))
runs = np.array(runs)                                  # K micro states x (steps+1) x R
grand = runs.mean(axis=(0, 2))                          # best macro predictor (delta_0 = 1 for all)
E_macro = ((runs - grand[None, :, None]) ** 2).mean(axis=(0, 2))
E_micro = runs.var(axis=2, ddof=1).mean(axis=0)
F4 = [(t, float(E_macro[t]), float(E_micro[t])) for t in range(1, steps + 1)]
# variance reduction: the pooled fraction of the macro law's mean squared error that knowing the
# full micro state removes (one estimand; bootstrap standard error over the K patterns).
# 2026-12-17 (Codex v1 #10): replaces "1/2 ln(E_macro/E_micro) nats", which is not a mutual
# information here (the count takes at most N+1 values, so I <= ln(N+1)).
# 2026-12-17 (Codex v2 #5): the POOLED fraction R = 1 - E[Var(Y|M)]/Var(Y) (one estimand), not
# a mean of per-pattern ratios; and its exact value from the path-overlap sum.
Var_tot = runs.reshape(K, steps + 1, R).transpose(1, 0, 2).reshape(steps + 1, K * R).var(axis=1, ddof=1)
frac = 1.0 - E_micro[1:] / Var_tot[1:]          # t = 0 (zero variance) sliced away first
def R_exact(t, a=1 - 2*mu, r=1 - p4):
    LA = 0.0; LB = 0.0
    for d in range(t):
        A = a**(2*d) * (a*a + (1 - a*a) * r**d)**(t - d) - a**(2*t)
        B = a**(2*d) * np.prod([a*a + (1 - a*a) * r**(2*j + d) for j in range(t - d)]) - a**(2*t)
        w = 1 if d == 0 else 2
        LA += w*A; LB += w*B
    return LB / LA
Rex = np.array([R_exact(t) for t in range(1, steps + 1)])
# bootstrap over the K starting patterns for the pooled estimate's standard error
bs = []
for _ in range(200):
    ix = rng.integers(0, K, K); rb = runs[ix]
    vt = rb.transpose(1, 0, 2).reshape(steps + 1, K * R).var(axis=1, ddof=1)
    bs.append(1.0 - rb.var(axis=2, ddof=1).mean(axis=0)[1:] / vt[1:])
frac_se = np.array(bs).std(axis=0)
''', globals())
for (t, em, ei) in F4[::5] + [F4[-1]]:
    print("  tau = %2d   E_macro = %.2e   E_micro = %.2e   error removed: simulated %5.1f%% +- %.1f%%, exact %6.3f%%"
          % (t, em, ei, 100 * frac[t - 1], 100 * frac_se[t - 1], 100 * Rex[t - 1]))
ratio1 = F4[0][2] / F4[0][1]
late = [ei / em for (t, em, ei) in F4 if t >= 25]
dev = np.abs(frac - Rex)
ok("at tau = 1 the full micro state predicts far better than the macro law (E_micro/E_macro = %.2f;"
   " the one-step count is exact given the micro state)" % ratio1, ratio1 < 0.3)
ok("exact fraction removed, R = Var(E[Y|M])/Var(Y): 100%% at t = 1, falling monotonically to "
   "%.1f%% (t = 6), %.2f%% (t = 21), %.3f%% (t = 40)" % (100 * Rex[5], 100 * Rex[20], 100 * Rex[39]),
   abs(Rex[0] - 1) < 1e-12 and all(Rex[i] > Rex[i + 1] for i in range(steps - 1)) and Rex[39] < 0.002)
ok("the simulation's pooled fraction matches the exact one at every t = 1..40 (within 3 bootstrap "
   "SE + 0.01; max deviation %.3f)" % float(dev.max()), all(dev < 3 * frac_se + 0.01))
exec(r'''
runs4 = np.array([noisy_run(rng.random(4 * N4) < mu, 4 * N4, steps, p4, 60) for _ in range(20)])
g4 = runs4.mean(axis=(0, 2))
E_macro4 = ((runs4 - g4[None, :, None]) ** 2).mean(axis=(0, 2))
scal = float(np.mean(E_macro[10:] / E_macro4[10:]))
''', globals())
print("  macro-law error: max N E_macro = %.2f (N = %d); E_macro(N)/E_macro(4N) = %.2f"
      % (N4 * max(em for (t, em, ei) in F4), N4, scal))
ok("the macro law's mean squared error is O(1/N) (rms O(N^-1/2)): fourfold N cuts it by "
   "%.2f" % scal, 3.2 < scal < 4.8)
print("  without noise (p = 0) the micro state predicts exactly forever -- but only from all")
print("  2N = %d bits of colours and markers held exactly; without that microstate information," % (2 * N4))
print("  or with any ontic noise, the window closes (bp12).")

# ---------------------------------------------------------------------------
print("\n[F5] Loschmidt: the arrow needs a special initial state")
exec(r'''
N5, T5 = 2000, 30
m = rng.random(N5) < mu
c = np.ones(N5)
for t in range(T5):
    c = kac_step(c, m)
dT = c.mean()
nb = int(round(N5 * (1 - dT) / 2))                       # number of black balls at T
back_special = c.copy()
for t in range(T5):
    back_special = kac_back(back_special, m)
count = 0
best = 0.0
for _ in range(10000):
    cc = np.ones(N5); cc[rng.choice(N5, nb, replace=False)] = -1
    b = cc.copy()
    for t in range(T5):
        b = kac_back(b, m)
    best = max(best, abs(b.mean()))
    if abs(b.mean()) >= 0.5:
        count += 1
from math import lgamma
def lnC(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
dS = lnC(N5, nb) - lnC(N5, int(round(N5 * (1 - 0.5) / 2)))
''', globals())
print("  delta(T = %d) = %.4f; the actual micro state run backwards returns to delta = %.4f"
      % (T5, dT, back_special.mean()))
print("  10^4 random micro states with the same delta(T), run backwards: largest |delta| = %.4f; "
      "%d reach 0.5" % (best, count))
print("  Boltzmann count (ratio at delta = 0.5): states at delta(T) outnumber states at delta = 0.5 by exp(%.0f)" % dS)
ok("the actual state reverses exactly to delta_0 = 1 (reversible micro law)",
   abs(back_special.mean() - 1) < 1e-12)
ok("but none of 10^4 typical states with the same macro value does (all stay near equilibrium): "
   "the bottom-up arrow needs a low-entropy start", count == 0 and best < 0.2)

print("\nOntic vs epistemic: predictive closure is a fact about the world's dynamics (ontic); which")
print("  description a knower uses, and the premise ledger comparing derivations, are epistemic.")

print("\nAll checks passed.")
