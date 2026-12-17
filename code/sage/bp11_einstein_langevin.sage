#!/usr/bin/env sage
# bp11_einstein_langevin - DT-Bayesian-plus, classical sector (Interp 25): the field equations of the
#   u4 = 0 gravity sector as a mean-field law, with fluctuations ~ 1/sqrt(N)
#
# Source (primary): Interp 25; GR-SM (u4 = 0: Einstein's equations on the 4D mass hypersurface);
#   DT-BHE (Hawking emission; S = A/4 per unit length of the mass axis); bp9 (large-N limit);
#   bp10 (chaos sets how long the limit lasts).
# Context (standard): Einstein, Phys. Z. 10, 185 (1909) (radiation fluctuations); Hu & Verdaguer,
#   Living Rev. Rel. 11, 3 (2008) (stochastic gravity, Einstein-Langevin equation); Belinskii,
#   Khalatnikov & Lifshitz 1970 and Barrow, Phys. Rep. 85, 1 (1982) (Mixmaster chaos, Gauss map);
#   Hawking 1975; Page 1976.
#
# Inputs:
#   context        - the above.
#   imported       - GR-SM's field equations and their Newtonian (weak-field) limit (derived there).
#   identification - the semiclassical/mean-field reading: field equations sourced by <T>, noise
#                    kernel = fluctuations of T (Einstein-Langevin). The counts are kept apart:
#                    N_gamma (cavity photons, E1), N_m (source masses, E2), N_H (total Hawking quanta,
#                    E4), and stochastic gravity's matter-field count; none is the entropy produced.
#   ansatz         - independent equal point masses placed uniformly in a ball at fixed total mass
#                    for [E2]; blackbody massless bosons (no greybody factors) for the count in [E4]
#                    (SM Table S2).
#
# Results:
#   [E1] Planck mode: Var(n) = nbar + nbar^2 (particle + wave terms, Einstein 1909); blackbody
#        energy fluctuation <dE^2> = kT^2 dE/dT = 4 a k V T^5 (the thermal ensemble, summing the
#        one-mode identity); (dE/E)^2 N_gamma = 120 zeta(3)/pi^4, independent of T and V: a
#        radiation source fluctuates as 1/sqrt(N_gamma).
#   [E2] granular source: the magnitude of the Newtonian potential at the centre of N_m independent
#        equal masses placed uniformly in a ball (fixed total M) has mean (3/2) G M/R (Poisson's
#        equation for the mean density) and relative scatter exactly 1/sqrt(3 N_m) (exact
#        integrals; Monte Carlo N_m = 100, 1000, 10000 within 10%).
#   [E3] GR's own chaos: the BKL era map u -> frac(1/u) (Gauss map) has invariant density
#        1/((1+x) ln 2) and Lyapunov exponent pi^2/(6 ln 2) = 2.373 per era (exact integral; orbit
#        average): near a cosmological singularity the mean-field equations amplify fluctuations.
#   [E4] black-hole evaporation: Int c^2 dM / (k T_H) = S_BH / k exactly (first law); with the
#        blackbody mean energy per quantum, pi^4/(30 zeta(3)) kT_H, the number of Hawking quanta is
#        (30 zeta(3)/pi^4) S_BH/k = 0.370 S_BH/k (exact; before greybody factors): the total count
#        N_H is proportional to S. The 1/sqrt(S) scale printed after it is illustrative only.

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
print("bp11_einstein_langevin.sage  (DT-Bayesian-plus, classical sector, Interp 25)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[E1] The source fluctuates: Einstein's 1909 radiation fluctuations")
y = var("y", domain="positive")                 # y = beta * epsilon for one Planck mode
lnZ = -log(1 - exp(-y))
nbar = -diff(lnZ, y)
varn = diff(lnZ, y, 2)
ok("Planck mode: <n> = 1/(e^y - 1)", zero(nbar - 1 / (exp(y) - 1)))
ok("Var(n) = nbar + nbar^2 (particle term + wave term)", zero(varn - (nbar + nbar ** 2)))
k, T, V, hb, c = var("k T V hb c", domain="positive")
a_rad = pi ** 2 * k ** 4 / (15 * hb ** 3 * c ** 3)
E = a_rad * V * T ** 4
varE = k * T ** 2 * diff(E, T)
Ng = 2 * zeta(3) * k ** 3 * T ** 3 * V / (pi ** 2 * hb ** 3 * c ** 3)
prod = (varE / E ** 2 * Ng).simplify_full()
print("  <dE^2> = k T^2 dE/dT = %s;  (dE/E)^2 N_photons = %s = %.4f" % (varE.factor(), prod, RR(prod)))
ok("(dE/E)^2 N_photons = 120 zeta(3)/pi^4, independent of T and V: relative fluctuation ~ 1/sqrt(N)",
   zero(prod - 120 * zeta(3) / pi ** 4) and diff(prod, T) == 0 and diff(prod, V) == 0)

# ---------------------------------------------------------------------------
print("\n[E2] Granular source: Poisson's equation holds for the mean, scatter 1/sqrt(3N)")
r, R = var("r R", domain="positive")
pdf = 3 * r ** 2 / R ** 3                       # radius of a point uniform in a ball
m1 = integrate(pdf / r, r, 0, R)
m2 = integrate(pdf / r ** 2, r, 0, R)
ok("<1/r> = 3/(2R): mean potential at the centre = (3/2) G M / R (the smooth-density value)",
   zero(m1 - QQ(3) / (2 * R)))
rel = sqrt(m2 - m1 ** 2) / m1
ok("Var(1/r) = 3/(4 R^2): relative scatter of the potential from N masses = 1/sqrt(3N)",
   zero(m2 - m1 ** 2 - QQ(3) / (4 * R ** 2)) and zero(rel - 1 / sqrt(3)))
exec(r'''
rng = np.random.default_rng(11)
meas = []
for N in (100, 1000, 10000):
    phis = np.empty(3000)
    for j in range(3000):
        rr = rng.random(N) ** (1.0 / 3.0)
        phis[j] = np.mean(1.0 / rr)                  # G M / R = 1, m = M/N
    meas.append((N, phis.mean(), phis.std() / phis.mean() * np.sqrt(3 * N)))
    print("  N = %5d: mean %.4f (exact 1.5), relative sd x sqrt(3N) = %.3f (exact 1)" % meas[-1])
ok("Monte Carlo: mean within 1% of 3/2 and sqrt(3N) x relative sd within 10% of 1, N = 100..10000",
   all(abs(m_ - 1.5) < 0.015 and abs(s_ - 1) < 0.1 for (_, m_, s_) in meas))
''', globals())

# ---------------------------------------------------------------------------
print("\n[E3] GR's own chaos: the BKL (Mixmaster) era map is the Gauss map")
x = var("x")
dens = 1 / ((1 + x) * log(2))
ok("invariant density 1/((1+x) ln 2) is normalised", zero(integrate(dens, x, 0, 1) - 1))
lyap = integrate(2 * log(1 / x) * dens, x, 0, 1)
ok("Lyapunov exponent per era = Int 2 ln(1/x) dmu = pi^2/(6 ln 2) = %.4f" % RR(lyap),
   zero(lyap - pi ** 2 / (6 * log(2))))
exec(r'''
u = 0.5 ** 0.5 - 0.1; s_ = 0.0; n_ = 10 ** 6
for _ in range(n_):
    s_ += -2.0 * np.log(u)
    u = 1.0 / u; u -= int(u)
    if u == 0.0:
        u = 0.123456789
lam_orbit = s_ / n_
print("  orbit average over 10^6 eras: %.4f" % lam_orbit)
ok("orbit average within 1% of pi^2/(6 ln 2)", abs(lam_orbit / (np.pi ** 2 / (6 * np.log(2))) - 1) < 0.01)
''', globals())
print("  => weak-field gravity is linear (noise passes through without growth), but near a")
print("     cosmological singularity the mean-field equations themselves amplify every fluctuation")
print("     by e^2.37 per era.")

# ---------------------------------------------------------------------------
print("\n[E4] Black-hole evaporation: number of Hawking quanta proportional to S_BH / k")
G_, M, Mp = var("G_ M Mp", domain="positive")
kTH = hb * c ** 3 / (8 * pi * G_ * M)
S_BH = 4 * pi * G_ * k * M ** 2 / (hb * c)
Nq = integrate((c ** 2 / kTH).subs({M: Mp}), Mp, 0, M)
ok("Int_0^M c^2 dM' / (k T_H(M')) = S_BH / k exactly (first law c^2 dM = T dS)", zero(Nq - S_BH / k))
# 2026-12-17 (Codex v1 #8): the count divides the emitted energy by the MEAN energy per quantum,
# which for blackbody massless bosons is (pi^4 / (30 zeta(3))) kT ~ 2.70 kT, not kT. The count is
# therefore 30 zeta(3)/pi^4 ~ 0.370 of S_BH/k (before greybody factors; cf. Muck 2016): N ~ S, not = S.
xx = var("xx", domain="positive")
I3 = integrate(xx ** 3 / (exp(xx) - 1), xx, 0, oo)
I2 = integrate(xx ** 2 / (exp(xx) - 1), xx, 0, oo)
Ebar = (I3 / I2) * kTH
ok("blackbody massless bosons: mean energy per quantum = (pi^4/(30 zeta(3))) kT = %.3f kT" % float(I3 / I2),
   zero(I3 / I2 - pi ** 4 / (30 * zeta(3))))
Nq_bb = integrate((c ** 2 / Ebar).subs({M: Mp}), Mp, 0, M)
ok("number of blackbody Hawking quanta = (30 zeta(3)/pi^4) S_BH/k = %.3f S_BH/k: proportional to the "
   "entropy, not equal to it" % float(30 * zeta(3) / pi ** 4),
   zero(Nq_bb - 30 * zeta(3) / pi ** 4 * S_BH / k) and abs(float(30 * zeta(3) / pi ** 4) - 0.370) < 0.001)
exec(r'''
G0, hb0, c0, kB0, Msun = 6.674e-11, 1.0546e-34, 2.998e8, 1.380649e-23, 1.989e30
for name, Mx in (("1 solar mass", Msun), ("1e12 kg primordial", 1e12)):
    S = 4 * np.pi * G0 * Mx ** 2 / (hb0 * c0)
    print("  %s: S_BH/k = %.1e; illustrative counting scale 1/sqrt(S) = %.1e (print)" % (name, S, S ** -0.5))
''', globals())
print("  => a black hole's total Hawking count N_H is proportional to its entropy; the field equations\n     themselves are GR-SM's, read here as a mean-field law (E1-E2).")

print("\nAll checks passed.")
