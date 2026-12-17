#!/usr/bin/env sage
# cp28_laplace_demon - Classic problem 28: Laplace's demon. Can an intellect that knew every position
#   and velocity predict the whole future? What does a physical demon need, and what does it cost?
#
# Source (primary): DT-Bayesian-plus bp3, bp8, bp9, bp12, bp14, bp17 (42_DT-Bayesian-plus;
#   Interps 25, 27, 28); CP6 (Landauer); CP3 (arrow of time).
# Context (standard): Laplace 1814; Lyapunov exponents; Landauer 1961; Bekenstein 1981; the
#   Kalman-Bucy filter and Duncan's theorem (1970: mutual-information rate = mean-square error /
#   2r); Wolpert 2008 and Rukavicka 2014 (inference-device limits; context only).
#
# Inputs:
#   context        - the above.
#   identification - the world's noise is DT's ontic fluctuation-dissipation noise (bp8, bp12),
#                    present at every T > 0 and as hbar w/2 at T = 0; information costs kT ln 2
#                    per bit (CP6).
#   ansatz         - the doubling map (lambda = ln 2) with additive Gaussian noise as the chaotic
#                    world; a random walk observed in white noise as the tracked world.
#
# Results:
#   [D1] Perfect knowledge, finite horizon: a demon that knows x0 EXACTLY still loses the forecast
#        at t_h ~ log2(delta/eps): the horizon grows by one step per halving of the ontic noise
#        (slope 1.00 in log2(1/eps)) and is finite for every eps > 0, whatever the demon's memory.
#   [D2] Micro knowledge becomes worthless: the information that exact x0 gives about the coarse
#        future (which half), I(t) = 1 - E h(P(s_t | x0)) bits, is ~1 bit before t* and < 1e-3 bit
#        a few steps after (wrapped-Gaussian, exact): predictive closure (bp17).
#   [D3] Tracking instead of predicting (the demon as a Kalman-Bucy filter, bp3/bp14): the
#        steady error is P = sqrt(q r) and the information rate is P/(2r) (Duncan), so
#        P x rate = q/2 exactly. With ontic noise q > 0, halving the error doubles the bits per
#        second, and P -> 0 needs infinite information rate: if each bit is erased, the minimum
#        Landauer power is kT ln2 x rate (bits).
#        Discrete simulation confirms P = sqrt(q r).
#   [D4] (print) Budgets: bits to predict a mole of gas for 1 s; the Landauer cost; the
#        Bekenstein cap of a demon the size of the observable universe; the T = 0 quantum floor.
#   Finding: no physical demon can be Laplace's demon -- ontic noise caps the horizon regardless of
#   memory (D1), micro knowledge loses its value beyond it (D2), and tracking costs power inversely
#   proportional to the error (D3). Only an unphysical demon outside the world with unbounded
#   information escapes, which no experiment could test (bp12).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e)
    for f in (lambda u: u.simplify_full(), lambda u: u.canonicalize_radical()):
        try:
            if bool(f(e) == 0):
                return True
        except Exception:
            pass
    return False


print("=" * 70)
print("cp28_laplace_demon.sage  (classic problem 28)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[D1] A demon with perfect initial knowledge still has a finite horizon")
exec(r'''
import numpy as np
rng = np.random.default_rng(28)
def circ(u):
    return np.abs((u + 0.5) % 1.0 - 0.5)
delta, R = 0.1, 4000
D1 = []
for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
    x0 = rng.random(R)
    truth = x0.copy()
    demon = x0.copy()                       # exact initial knowledge, noise-free forecast
    th = None
    for t in range(1, 60):
        truth = (2 * truth + eps * rng.normal(size=R)) % 1.0
        demon = (2 * demon) % 1.0
        rms = float(np.sqrt(np.mean(circ(truth - demon) ** 2)))
        if rms > delta:
            th = t
            break
    D1.append((eps, th))
xs = np.log2([1 / e for e, _ in D1])
slope = float(np.polyfit(xs, [t for _, t in D1], 1)[0])
''', globals())
for (eps, th) in D1:
    print("  noise eps = %.0e: forecast lost (rms > %.1f) at t = %d  (log2(delta/eps) = %.1f)"
          % (eps, delta, th, float(log(delta / eps, 2))))
ok("the horizon grows by one step per halving of the noise (slope %.3f vs log2(1/eps)) and is "
   "finite for every eps > 0, though the demon knew x0 exactly" % slope,
   abs(slope - 1) < 0.1 and all(th is not None for _, th in D1))

# ---------------------------------------------------------------------------
print("\n[D2] Beyond the horizon the demon's micro knowledge is worthless")
exec(r'''
from scipy.special import erf
from math import sqrt as msqrt
def p_right(m, s):
    """P((m + eta) mod 1 > 1/2), eta ~ N(0, s^2), m an array (wrapped normal, exact sum).
    For s >= 1 the answer is 1/2 to within exp(-2 pi^2 s^2) < 3e-9."""
    if s >= 1.0:
        return np.full_like(m, 0.5)
    tot = np.zeros_like(m)
    for k in range(-3, 4):
        lo, hi = 0.5 + k - m, 1.0 + k - m
        tot += 0.5 * (erf(hi / (msqrt(2) * s)) - erf(lo / (msqrt(2) * s)))
    return tot
def h2v(q):
    q = np.clip(q, 1e-300, 1 - 1e-16)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
eps2 = 1e-6
x0s = rng.random(200000)
D2 = []
for t in range(1, 31):
    s_t = eps2 * msqrt((4 ** t - 1) / 3)        # accumulated noise sd at step t
    m_t = np.ldexp(x0s, t) % 1.0                 # exact doubling of the float x0 (no rounding)
    I = 1.0 - float(np.mean(h2v(p_right(m_t, s_t))))   # the marginal of s_t is 1/2
    D2.append((t, s_t, I))
tstar = float(np.log2(1 / eps2))
''', globals())
for (t, s_t, I) in D2[::3]:
    print("  t = %2d  accumulated noise sd = %.2e  I(exact x0 ; coarse s_t) = %.4f bit" % (t, s_t, I))
early = [I for (t, s, I) in D2 if t <= tstar - 8]
late = [I for (t, s, I) in D2 if t >= tstar + 3]
ok("exact x0 is worth ~1 bit about the coarse future well before t* = log2(1/eps) = %.1f "
   "(min %.3f for t <= t* - 8; it falls as the accumulated noise spreads)" % (tstar, min(early)),
   min(early) > 0.95)
ok("and < 1e-3 bit from t* + 3 on (max %.1e): the macro level is predictively closed (bp17)"
   % max(late), max(late) < 1e-3)

# ---------------------------------------------------------------------------
print("\n[D3] Tracking costs information: error x information rate = q/2")
q, r, P = var("q r P")
assume(q > 0)
assume(r > 0)
Pss = solve(q - P ** 2 / r == 0, P)
Pss = [s.rhs() for s in Pss if bool(s.rhs() > 0)][0]
rate = Pss / (2 * r)                        # Duncan: I-rate = E[(x - xhat)^2] / (2 r) nats per time
ok("Kalman-Bucy steady state for dx = sqrt(q) dW, dy = x dt + sqrt(r) dV: P = sqrt(q r)",
   zero(Pss - sqrt(q * r)))
ok("information rate P/(2r) = (1/2) sqrt(q/r), so P x rate = q/2 exactly: halving the error "
   "doubles the bits per second, and P -> 0 needs an infinite rate",
   zero(Pss * rate - q / 2) and zero(rate - sqrt(q / r) / 2))
exec(r'''
D3 = []
for (qq, rr) in ((1.0, 0.25), (0.5, 1.0), (2.0, 0.05)):
    dt = 1e-4
    Pd = 1.0
    for _ in range(200000):
        Pp = Pd + qq * dt
        Pd = Pp - Pp ** 2 / (Pp + rr / dt)    # discrete update with measurement variance r/dt
    D3.append((qq, rr, Pd, np.sqrt(qq * rr)))
''', globals())
for (qq, rr, Pd, Pa) in D3:
    print("  q = %.2f, r = %.2f: discrete Kalman steady P = %.5f, sqrt(q r) = %.5f" % (qq, rr, Pd, Pa))
ok("discrete Kalman filters (dt = 1e-4) converge to sqrt(q r) within 1 percent",
   all(abs(Pd / Pa - 1) < 0.01 for (_, _, Pd, Pa) in D3))
print("  so, if each bit is erased, the demon's minimum Landauer power is kT ln2 x rate = kT q/(2P) per")
print("  tracked degree of freedom: with ontic noise q > 0 (FDT, bp8; hbar w/2 at T = 0, bp12),")
print("  zero error costs infinite power.")

# ---------------------------------------------------------------------------
print("\n[D4] Budgets (print)")
kB, hbar_, c_ = 1.380649e-23, 1.054571817e-34, 2.99792458e8
NA = 6.02214076e23
lam_gas = 1e10                                # collision-rate Lyapunov exponent of a gas, 1/s
dof = 6 * NA
bits_per_s = dof * lam_gas / log(2.0)
print("  a mole of gas, 1 s ahead: %.1e bits (6 N_A dof x lambda/ln 2, lambda ~ 1e10 /s)" % bits_per_s)
print("  Landauer cost to erase them once at 300 K: %.1e J" % (bits_per_s * kB * 300 * log(2.0)))
R_u, M_u = 4.4e26, 1.5e53                     # observable universe radius (m), mass (kg)
I_bek = 2 * pi.n() * R_u * M_u * c_ ** 2 / (hbar_ * c_ * log(2.0))
print("  Bekenstein cap for a demon the size of the observable universe: %.1e bits" % I_bek)
print("  -> it could store that gas's 1-s forecast, but [D1] makes storage irrelevant: the noise")
print("     re-randomises the gas every ln(delta/eps)/lambda regardless of memory.")
m_N2, omega = 4.65e-26, 1e13
print("  T = 0 floor for an N2 molecule: zero-point width sqrt(hbar/2 m w) = %.1e m (bp12)"
      % sqrt(hbar_ / (2 * m_N2 * omega)))

print("\nFinding: no physical demon is Laplace's demon. Ontic noise caps the horizon whatever the")
print("  demon's memory (D1); beyond it micro knowledge has no predictive value and the macro laws")
print("  are what remain (D2, bp17); tracking instead of predicting costs information at a rate")
print("  inversely proportional to the error (D3), with Landauer's minimum cost at erasure. Ontic: the noise and the")
print("  horizon. Epistemic: the demon's knowledge, its Bayes filter and its budget.")

print("\nAll checks passed.")
