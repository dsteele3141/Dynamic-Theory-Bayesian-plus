#!/usr/bin/env sage
# bp12_finite_information - DT-Bayesian-plus (Interps 25, 26): why the randomness is irreducible for
#   any physical observer and any finite-information description
#
# Source (primary): Interps 25, 26; bp8 [F1] (FDT noise wherever gamma > 0); bp9-bp11 (deterministic
#   window ln N / (2 lambda); Hawking quanta proportional to S); classical_thermodynamics_recovery [E] (the third law
#   needs quantum statistics); DT-BHE (S_BH = A/4).
# Context (standard): Nernst 1912 (unattainability); Callen & Welton 1951 (quantum FDT, zero-point
#   term); Bekenstein, PRD 23, 287 (1981) (entropy bound); Bell 1964, CHSH 1969, Tsirelson 1980;
#   Del Santo & Gisin, PRA 100, 062107 (2019) (finite information quantities).
#
# Inputs:
#   context        - the above.
#   identification - "information about the state" = bits; Bekenstein's bound = DT's entropy (bp11).
#   assumption     - doubling map and circle rotation as the minimal chaotic / integrable models;
#                    spin-1/2 paramagnet for the cooling cycle.
#
# Results:
#   [I1] T > 0 always (third law): the paramagnet's entropy depends only on B/T, so each isentropic
#        demagnetisation multiplies T by B2/B1 and T_n = T0 (B2/B1)^n > 0 for every n; the quantum
#        FDT noise (hbar w/2) coth(hbar w/2kT) -> hbar w/2 > 0 as T -> 0 and -> kT at high T.
#   [I2] chaos consumes information (exact rationals): two states agreeing to I = 40 bits stay within
#        2^-(I-n) for n < I steps of the doubling map and differ by O(1) at step I; float64 (53-bit)
#        simulations collapse to 0 within 60 steps; a circle rotation with frequency known to I bits
#        drifts by n 2^-I, so its window is 2^I steps: finite information => finite window, chaotic
#        (~ I) or integrable (~ 2^I).
#   [I3] Bekenstein: I_max = 2 pi R E / (hbar c ln 2) bits; for a black hole (R = 2GM/c^2, E = Mc^2)
#        it equals S_BH/k exactly (in nats), the ceiling to which bp11's Hawking count is proportional.
#   [I4] Bell: with measurement settings chosen independently of the strategy (setting independence,
#        no superdeterminism), all 16 local deterministic strategies give |CHSH| <= 2 (exact
#        enumeration); the singlet reaches 2 sqrt 2: a deterministic layer under quantum outcomes
#        must be non-local or violate setting independence.

from sage.all import *
import numpy as np
import itertools


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def frac1(q):                     # fractional part (Sage's QQ % 1 is modular, not frac)
    return q - floor(q)


def zero(e):
    e = SR(e).simplify_full()
    if bool(e == 0):
        return True
    return bool(e.canonicalize_radical().simplify_full() == 0)


print("=" * 70)
print("bp12_finite_information.sage  (DT-Bayesian-plus, Interps 25-26)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[I1] T > 0 always: unattainability and the zero-point floor")
mu, B, k, T, hb, w = var("mu B k T hb w", domain="positive")
xx = mu * B / (k * T)
Z1 = 2 * cosh(xx)
S = k * (log(Z1) - xx * tanh(xx))                # spin-1/2 entropy S = k (ln Z - x tanh x)
ok("paramagnet entropy depends only on B/T (B dS/dB + T dS/dT = 0): isentropic steps keep B/T fixed",
   zero(B * diff(S, B) + T * diff(S, T)))
print("  => each demagnetisation B1 -> B2 maps T -> T B2/B1: T_n = T0 (B2/B1)^n > 0 for every n")
print("     (Nernst unattainability; a system with S(0) > 0 classical statistics would not obey it).")
Eq = hb * w / 2 / tanh(hb * w / (2 * k * T))     # quantum FDT noise energy per mode
ok("quantum FDT noise (hbar w/2) coth(hbar w/2kT) -> hbar w/2 as T -> 0 (zero-point floor > 0)",
   zero(limit(Eq, T=0, dir="+") - hb * w / 2))
ok("and -> kT at high temperature (classical FDT, bp8 [F1])",
   zero(limit(Eq / (k * T), T=oo) - 1))

# ---------------------------------------------------------------------------
print("\n[I2] Chaos consumes information; finite information means a finite window")
I_bits = 40
x0 = QQ(123456789123) / 2 ** 41 + QQ(1) / 3 / 2 ** 41       # exact rational state
y0 = x0 + QQ(1) / 2 ** (I_bits + 1)                          # agrees with x0 to I_bits bits
xs_, ys_ = x0, y0
dist = []
for n in range(I_bits + 1):
    d = abs(xs_ - ys_); d = min(d, 1 - d)
    dist.append(d)
    xs_, ys_ = frac1(2 * xs_), frac1(2 * ys_)
ok("doubling map, exact rationals: states agreeing to I = 40 bits stay within 2^-(I-n) for n < I",
   all(dist[n] <= QQ(1) / 2 ** (I_bits - n) for n in range(I_bits)))
ok("... and differ by O(1) (= 1/2) at step I: one bit consumed per step (lambda = ln 2)",
   dist[I_bits] == QQ(1) / 2)
exec(r'''
rng = np.random.default_rng(1)
steps = []
for _ in range(100):
    x_ = rng.random(); n_ = 0
    while x_ != 0.0 and n_ < 200:
        x_ = (2.0 * x_) % 1.0; n_ += 1
    steps.append(n_)
print("  float64 doubling map, 100 random starts: collapses to exactly 0 after %d-%d steps" % (min(steps), max(steps)))
ok("a 53-bit deterministic simulation runs out of information: every run hits 0 within 60 steps",
   max(steps) <= 60)
''', globals())
Ir = 16
om_true = QQ(1) / 7
om_known = om_true + QQ(1) / 2 ** (Ir + 2)                   # frequency known to Ir bits
pa, pb, err = QQ(0), QQ(0), {}
for n in range(1, 2 ** Ir + 1):                              # iterate both orbits exactly
    pa, pb = frac1(pa + om_true), frac1(pb + om_known)
    if n in (2 ** (Ir - 4), 2 ** Ir - 1, 2 ** Ir):
        d = abs(pa - pb); err[n] = min(d, 1 - d)
print("  rotation, I = 16 bits: phase error at n = 2^12, 2^16 - 1, 2^16: %s, %s, %s"
      % (err[2 ** (Ir - 4)], err[2 ** Ir - 1], err[2 ** Ir]))
ok("integrable rotation: error grows linearly, < 1/4 until n = 2^I and = 1/4 at n = 2^I (window 2^I)",
   err[2 ** (Ir - 4)] == QQ(1) / 64 and err[2 ** Ir - 1] < QQ(1) / 4 and err[2 ** Ir] == QQ(1) / 4)
print("  => with I bits, a chaotic orbit is predictable for ~ I ln2 / lambda, an integrable one for ~ 2^I:")
print("     both finite. Determinism for all time needs infinitely many bits of the initial state.")

# ---------------------------------------------------------------------------
print("\n[I3] Bekenstein: the information ceiling is the entropy")
G_, M, c = var("G_ M c", domain="positive")
R_bh, E_bh = 2 * G_ * M / c ** 2, M * c ** 2
bek_nats = 2 * pi * R_bh * E_bh / (hb * c)
S_BH = 4 * pi * G_ * M ** 2 / (hb * c)
ok("Bekenstein bound 2 pi R E/(hbar c) for a black hole equals S_BH/k exactly (saturated)",
   zero(bek_nats - S_BH))
exec(r'''
hb0, c0 = 1.0546e-34, 2.998e8
leaf = 2 * np.pi * 0.025 * (2e-4 * c0 ** 2) / (hb0 * c0 * np.log(2))
print("  leaf (R = 2.5 cm, m = 0.2 g): I_max = %.1e bits -> chaotic window <= I ln2/lambda = %.0e time units"
      % (leaf, leaf * np.log(2) / 0.17))
print("  thermal floor (bp8): only ~ln(N)/2 = %.0f nats usable -> window ~110 units: the practical limit"
      % (np.log(2.5e16) / 2))
print("  observable universe: ~1e122 bits: every chaotic subsystem has a finite window in principle.")
''', globals())

# ---------------------------------------------------------------------------
print("\n[I4] Bell/CHSH (setting independence): a deterministic layer under quantum outcomes must be non-local")
best = max(abs(a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1)
           for a0, a1, b0, b1 in itertools.product([-1, 1], repeat=4))
ok("all 16 local deterministic strategies: max |CHSH| = 2 (exact enumeration)", best == 2)
def Ecorr(a, b):                                   # singlet correlation for analyser angles a, b
    return -cos(a - b)


chsh_q = Ecorr(0, pi / 4) + Ecorr(0, -pi / 4) + Ecorr(pi / 2, pi / 4) - Ecorr(pi / 2, -pi / 4)
ok("singlet at angles (0, pi/2; pi/4, -pi/4): |CHSH| = 2 sqrt 2 > 2 (Tsirelson)",
   zero(abs(chsh_q) - 2 * sqrt(2)))
print("  => quantum randomness cannot be ignorance of LOCAL deterministic variables; a deterministic")
print("     substrate must be non-local (Bohm) or 'superdeterministic', and with [I2]-[I3] it would also")
print("     need more information than any region can hold.")

print("\n  => Irreducible for every physical observer (third law + FDT) and for every finite-information")
print("     description (Bekenstein + chaos), unless the world hides non-local variables (CHSH excludes")
print("     only local ones) or dynamics indistinguishable from noise (a fluctuation spectrum alone")
print("     cannot tell ontic noise from unresolved dynamics): two loopholes, neither needed here.")
print("\nAll checks passed.")
