#!/usr/bin/env sage
# bp10_gravitational_chaos - DT-Bayesian-plus, classical sector (Interp 25): Newtonian gravity's
#   clockwork is the integrable corner; chaotic orbits have a finite deterministic window
#
# Source (primary): Interp 25; bp9 (the damped path is most probable, least action its weak-friction
#   limit; t* = ln N / (2 lambda)); bp8 [F1] (FDT: a gamma > 0 coupling carries noise); GR-SM / SR-EM (Newtonian gravity as the weak-field,
#   slow-motion limit of DT's u4 = 0 sector).
# Context (standard): Kepler problem (integrable); Chenciner & Montgomery, Ann. Math. 152, 881 (2000)
#   (figure-eight three-body orbit, linearly stable); Burrau 1913, Szebehely & Peters, AJ 72, 876
#   (1967) (Pythagorean three-body problem); Henon & Heiles, AJ 69, 73 (1964) (stellar orbits in a
#   galactic potential); Laskar, Nature 338, 237 (1989) (Lyapunov time of the inner Solar System
#   ~5 Myr).
#
# Inputs:
#   context        - the above.
#   identification - Newtonian gravity = the recovered weak-field limit; noise floor from bp8/bp9.
#   assumption     - G = 1 units; DOP853 with rtol 1e-13 for the N-body runs; Henon-Heiles energy 1/8;
#                    for the horizon estimates (print only): Laskar's 5 Myr, a CMB-temperature
#                    (2.7 K) equipartition floor for the Earth, a 10^4 K floor for a galactic star.
#
# Results:
#   [G1] Kepler two-body (integrable): nearby orbits separate LINEARLY (log-log slope 1.00), by the
#        period shear d omega/d a = -(3/2) omega / a: clockwork.
#   [G2] figure-eight three-body (KAM-stable): power-law separation (slope ~1.1), amplification
#        < 1e5 over ~280 periods: clockwork even with three bodies.
#   [G3] Pythagorean three-body (masses 3, 4, 5 from rest): final relative energy error of the
#        reference run < 1e-9, separation of a 1e-10 offset grows ~e^24 by t = 64 (finite-time
#        lambda > 0.2); at t = 70 bodies 4 and 5 form a bound pair and body 3 is more than 5 units
#        from it (it escapes, Szebehely-Peters).
#   [G4] Henon-Heiles (a star in a galactic potential), one energy, two orbits: chaotic lambda ~0.05,
#        regular ~0; with noise eps, the chaotic horizon grows as ln(1/eps)/lambda while the regular
#        spread stays linear in eps.
#   [G5] horizon estimates (print only): inner Solar System t* ~ 300 Myr at a thermal floor, well
#        inside its 4.6 Gyr age; a weakly chaotic galactic orbit's thermal t* exceeds the Hubble
#        time -- the deterministic limit is quantitative, set by ln N / (2 lambda) against the age.

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


print("=" * 70)
print("bp10_gravitational_chaos.sage  (DT-Bayesian-plus, classical sector, Interp 25)")
print("=" * 70)

aa, GM = var("aa GM", domain="positive")
omega = sqrt(GM) * aa ** (-QQ(3) / 2)

exec(r'''
from scipy.integrate import solve_ivp


def nbody(m):
    m = np.array(m, float); n = len(m)
    def f(t, s):
        r = s[:2 * n].reshape(n, 2)
        d = r[None, :, :] - r[:, None, :]
        dist3 = np.linalg.norm(d, axis=2) ** 3 + np.eye(n)
        a = np.sum(m[None, :, None] * d / dist3[:, :, None], axis=1)
        return np.concatenate([s[2 * n:], a.ravel()])
    return f


def energy(m, s):
    m = np.array(m, float); n = len(m)
    r = s[:2 * n].reshape(n, 2); v = s[2 * n:].reshape(n, 2)
    T = 0.5 * np.sum(m * np.sum(v * v, axis=1))
    U = -sum(m[i] * m[j] / np.linalg.norm(r[i] - r[j]) for i in range(n) for j in range(i + 1, n))
    return T + U


KW = dict(method="DOP853", rtol=1e-13, atol=1e-15)


def separation(f, s0, d0, ts, idx):
    s1 = s0.copy(); s1[idx] += d0
    a = solve_ivp(f, (0, ts[-1]), s0, t_eval=ts, **KW).y
    b = solve_ivp(f, (0, ts[-1]), s1, t_eval=ts, **KW).y
    return np.linalg.norm(a - b, axis=0), a
''', globals())

# ---------------------------------------------------------------------------
print("\n[G1] Kepler two-body: integrable, separation grows linearly (period shear)")
ok("Kepler's third law omega = sqrt(GM) a^(-3/2) gives d omega/d a = -(3/2) omega / a (shear, no stretching)",
   bool((diff(omega, aa) + QQ(3) / 2 * omega / aa).simplify_full() == 0))
exec(r'''
f = nbody([1.0, 1e-6])
s0 = np.array([0, 0, 1, 0, 0, 0, 0, np.sqrt(1.5)])          # e = 0.5, a = 2
Pk = 2 * np.pi * 2.0 ** 1.5
ts = np.array([10, 100, 1000]) * Pk
d, _ = separation(f, s0, 1e-8, ts, 7)
sl = np.polyfit(np.log(ts), np.log(d), 1)[0]
print("  velocity offset 1e-8: separation after 10, 100, 1000 orbits = %.2e, %.2e, %.2e (slope %.3f)"
      % (d[0], d[1], d[2], sl))
ok("Kepler separation is linear in time (log-log slope 0.95-1.05): clockwork", 0.95 < sl < 1.05)
''', globals())

# ---------------------------------------------------------------------------
print("\n[G2] Figure-eight three-body orbit (Chenciner-Montgomery): stable, power-law separation")
exec(r'''
x1 = np.array([0.97000436, -0.24308753]); v3 = np.array([-0.93240737, -0.86473146])
s8 = np.concatenate([x1, -x1, [0, 0], -v3 / 2, -v3 / 2, v3]); f8 = nbody([1, 1, 1])
ts = np.array([60.0, 600.0, 1800.0])
d, tr = separation(f8, s8, 1e-8, ts, 6)
sl8 = np.polyfit(np.log(ts), np.log(d), 1)[0]
dE8 = abs(energy([1, 1, 1], tr[:, -1]) / energy([1, 1, 1], s8) - 1)
print("  offset 1e-8: separation at t = 60, 600, 1800 (~280 periods) = %.2e, %.2e, %.2e (slope %.2f); |dE/E| %.1e"
      % (d[0], d[1], d[2], sl8, dE8))
ok("figure-eight: power-law growth (slope < 1.5), amplification < 1e5 over ~280 periods",
   sl8 < 1.5 and d[-1] / 1e-8 < 1e5 and dE8 < 1e-9)
''', globals())

# ---------------------------------------------------------------------------
print("\n[G3] Pythagorean three-body problem (masses 3, 4, 5 released from rest): chaos, then escape")
exec(r'''
mP = [3.0, 4.0, 5.0]
sP = np.array([1, 3, -2, -1, 1, -1, 0, 0, 0, 0, 0, 0], float); fP = nbody(mP)
ts = np.linspace(1, 70, 70)
d, tr = separation(fP, sP, 1e-10, ts, 0)
dEP = abs(energy(mP, tr[:, -1]) / energy(mP, sP) - 1)
ftle = np.log(d[63] / 1e-10) / ts[63]
print("  offset 1e-10 in x1: separation at t = 15, 36, 50, 64 = %.1e, %.1e, %.1e, %.1e; finite-time lambda %.2f"
      % (d[14], d[35], d[49], d[63], ftle))
ok("final relative energy error of the reference run < 1e-9 (|dE/E| = %.1e)" % dEP, dEP < 1e-9)
ok("a 1e-10 offset is amplified > 1e9 by t = 64 (finite-time lambda > 0.2): gravitational chaos",
   d[63] / 1e-10 > 1e9 and ftle > 0.2)
r = tr[:6, -1].reshape(3, 2); v = tr[6:, -1].reshape(3, 2)
m4, m5 = mP[1], mP[2]
rel_r = np.linalg.norm(r[1] - r[2]); rel_v = np.linalg.norm(v[1] - v[2])
E45 = 0.5 * m4 * m5 / (m4 + m5) * rel_v ** 2 - m4 * m5 / rel_r
cm45 = (m4 * r[1] + m5 * r[2]) / (m4 + m5)
print("  t = 70: (4,5) separation %.2f, binding energy %.2f; body 3 at distance %.1f from the binary"
      % (rel_r, E45, np.linalg.norm(r[0] - cm45)))
ok("t = 70: bound (4, 5) binary (E < 0) and body 3 more than 5 units from it (Szebehely-Peters: escape)",
   E45 < 0 and np.linalg.norm(r[0] - cm45) > 5)
''', globals())

# ---------------------------------------------------------------------------
print("\n[G4] Henon-Heiles: a star in a galactic potential; one energy, chaotic and regular orbits")
exec(r'''
def fhh(S):
    x, y, px, py = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
    return np.stack([px, py, -x - 2 * x * y, -y - x * x + y * y], -1)


def rk4(S, h):
    k1 = fhh(S); k2 = fhh(S + h / 2 * k1); k3 = fhh(S + h / 2 * k2); k4 = fhh(S + h * k3)
    return S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def ic(E, y, py):
    V = y * y / 2 - y ** 3 / 3
    return np.array([0.0, y, np.sqrt(2 * (E - V) - py * py), py])


def lyap_hh(S, T=3000.0, h=0.01, d0=1e-8):
    S2 = S.copy(); S2[0] += d0; tot = 0.0; n = 0
    for k in range(int(T / h)):
        S = rk4(S, h); S2 = rk4(S2, h)
        if k % 100 == 99:
            dd = np.linalg.norm(S2 - S); tot += np.log(dd / d0); n += 1; S2 = S + (S2 - S) * d0 / dd
    return tot / (n * 100 * h)


def hh_noise(S0, eps, T=1500.0, h=0.01, n=32, thr=0.1, seed=5):
    rng = np.random.default_rng(seed)
    S = np.tile(S0, (n, 1)); t_ = 0.0
    while t_ < T:
        S = rk4(S, h); S[:, 2:] += eps * np.sqrt(h) * rng.standard_normal((n, 2)); t_ += h
        if np.std(S[:, 0]) > thr:
            return t_, None
    return None, float(np.std(S[:, 0]))


E = 1.0 / 8
Sc, Sr = ic(E, -0.1, 0.0), ic(E, 0.3, 0.0)
lc, lr = lyap_hh(Sc), lyap_hh(Sr)
print("  E = 1/8: orbit A (y0 = -0.1) lambda = %.4f;  orbit B (y0 = 0.3) lambda = %.4f" % (lc, lr))
ok("same galaxy, same energy: orbit A chaotic (lambda > 0.03), orbit B regular (lambda < 0.005)",
   lc > 0.03 and lr < 0.005)
epss = [1e-6, 1e-9, 1e-12]
th_ = [hh_noise(Sc, e)[0] for e in epss]
slope = np.polyfit([np.log(1 / e) for e in epss], th_, 1)[0]
print("  orbit A with noise eps = %s: horizon (spread 0.1) t* = %s; slope %.1f vs 1/lambda = %.1f"
      % (epss, [round(x_, 1) for x_ in th_], slope, 1 / lc))
ok("chaotic orbit: t* grows as ln(1/eps)/lambda (slope within 35% of 1/lambda)", abs(slope * lc - 1) < 0.35)
sp = [hh_noise(Sr, e)[1] for e in (1e-6, 1e-9)]
print("  orbit B, spread at t = 1500: eps 1e-6 -> %.2e, 1e-9 -> %.2e" % tuple(sp))
ok("regular orbit: no horizon, spread linear in eps (ratio %.0f vs 1000)" % (sp[0] / sp[1]),
   sp[0] < 1e-2 and 700 < sp[0] / sp[1] < 1400)
''', globals())

# ---------------------------------------------------------------------------
print("\n[G5] Horizon estimates t* = ln N / (2 lambda) (print only; inputs are assumptions)")
exec(r'''
kB = 1.380649e-23
N_E = 5.97e24 * (2.98e4) ** 2 / (kB * 2.725)
tE = np.log(N_E) / 2 * 5.0
print("  Earth: N = M v^2 / kT_CMB = %.1e; Laskar Lyapunov time 5 Myr -> t* = %.0f Myr vs age 4600 Myr" % (N_E, tE))
N_S = 1.99e30 * (2.2e5) ** 2 / (kB * 1e4)
unit = 230.0 / (2 * np.pi)
tS = np.log(N_S) / (2 * lc) * unit
print("  Sun-like star, Henon-Heiles orbit A (time unit %.0f Myr), 10^4 K floor: N = %.1e -> t* = %.0f Gyr vs 13.8"
      % (unit, N_S, tS / 1000))
print("  => even at a thermal floor the inner planets' phases are unpredictable beyond ~0.3 Gyr, well")
print("     inside the Solar System's age; a weakly chaotic stellar orbit stays effectively deterministic")
print("     at that floor (real encounters with other stars are far larger noise). The deterministic")
print("     limit is quantitative: ln N / (2 lambda) against the time of interest.")
''', globals())

print("\nAll checks passed.")
