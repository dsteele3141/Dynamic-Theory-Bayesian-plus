#!/usr/bin/env sage
# bp19_em_classical_limit - DT-Bayesian-plus, classical sector (Interps 25, 26): classical
#   electrodynamics, imported from SR-EM, read deterministically as the high-probability limit of
#   a noisy field and a radiating charge
#
# Source (primary): SR-EM (Maxwell's equations and the Lorentz force recovered on DT's route 3,
#   P = 0 with P the pressure; imported here); bp16 (EM couplings are position couplings; coherent states are the field's pointer);
#   bp11 E1 (Einstein 1909 field fluctuations); bp9 (Onsager-Machlup path cost; least action =
#   weak-friction limit); bp8 F1 (fluctuation-dissipation); bp12 I1 (zero-point noise).
# Context (standard): Larmor formula; Abraham-Lorentz radiation reaction, its runaway root and
#   the reduced-order (Landau-Lifshitz) form; Planck's 1900 oscillator-field relation
#   u(w) = w^2 U / (pi^2 c^3); Einstein-Hopf 1910 (radiation drag balanced by field
#   fluctuations); Ford-O'Connell 1991 (modified radiation-reaction response, no runaways);
#   Glauber 1963 (coherent states, Poisson photon statistics).
#
# Inputs:
#   context        - the above.
#   imported       - Maxwell's equations and the Lorentz force (SR-EM).
#   identification - a radiating charge is a route-3 system (P = 0) coupled to the field, a
#                    gamma > 0 process: its dissipative coupling is the radiation-reaction force,
#                    with the field as environment.
#   ansatz         - a nonrelativistic charged harmonic oscillator in the dipole limit;
#                    isotropic radiation of energy density u(w) per unit angular frequency;
#                    weak damping, so the field noise acts as white near resonance; a uniform
#                    magnetic field for the path check.
#
# Results:
#   [M1] FIELD LIMIT. A coherent state has Poisson photon statistics, Var(n) = nbar, so the
#        relative number fluctuation is nbar^(-1/2); its field quadrature aligned with the
#        coherent phase has mean 2 sqrt(nbar) and variance 1 (vacuum) for every nbar (Fock-space check, nbar = 4, 25, 100): the
#        classical field value is the nbar -> oo limit, the EM case of N -> oo. Thermal light
#        is not sharp mode by mode (relative fluctuation -> 1 as nbar -> oo, Einstein 1909)
#        and becomes sharp only over many modes, sqrt((1 + 1/nbar)/M).
#   [M2] RADIATION REACTION IS THE DISSIPATIVE COUPLING. Larmor's cycle-averaged power over
#        the oscillator energy is tau w^2 (tau = q^2/(6 pi eps0 m c^3)); on the conservative
#        orbit the Abraham-Lorentz force m tau x''' is the velocity damping -m tau w^2 x'
#        (reduced order). The exact Abraham-Lorentz equation has a runaway root ~ 1/tau
#        besides the damped pair (Re s = -tau w^2/2): the deterministic equation is not
#        self-consistent. The runaway lies in the point-charge response, not the noise: Ford and
#        O'Connell remove it with a finite charge structure and causal cutoff (Codex v2); M2 solves
#        only the original cubic, and Re s = -tau w^2/2 holds to leading order.
#   [M3] THE COUPLING THAT DISSIPATES ALSO FLUCTUATES. Absorption from isotropic radiation,
#        pi q^2 u/(6 eps0 m), balances radiation damping when U = pi^2 c^3 u / w^2 (Planck
#        1900): charge and mass cancel, so the equilibrium is independent of the coupling.
#        With the mode density, U = the energy of one field mode. kT per mode gives the
#        divergent Rayleigh-Jeans density; (hbar w/2) coth(hbar w/2kT) gives Planck with a
#        finite Stefan-Boltzmann integral (pi^4/15) and the zero-point hbar w/2 at T = 0.
#        Langevin runs: with noise the oscillator holds kT for two damping rates; without
#        noise it decays to zero, which a bath at T cannot allow.
#   [M4] MOST PROBABLE PATH (phenomenological Langevin model: imposed isotropic drag Gam, white
#        force covariance 2 m Gam kT; a single Gam is the radiation reaction only for Omega << w,
#        since the first-order reduction in B gives x''' = -(w^2+Omega^2) v - Omega w^2 J x). The magnetic force does no work (v.(v x B) = 0), so on the damped
#        Lorentz path dE/dt = -m Gam |v|^2 exactly: the zero-cost Onsager-Machlup path is the
#        damped Lorentz-force equation. The conservative Lorentz path (in a well and a uniform
#        B; the run has m = w = 1, qB = 0.7, so Omega/w = 0.7, outside Omega << w: these costs
#        test the imposed drag only) pays m Gam Int |v|^2 dt / (4 kT), linear in Gam:
#        deterministic Lorentz motion is the weak-drag limit of the most probable path, as in bp9.
#   [M5] (print) Scales: electron tau = 6.3e-24 s; optical Q ~ 1/(tau w) ~ 5e7; a 1 mW laser
#        at 1 um delivers ~5e9 photons per microsecond (relative fluctuation ~1e-5); a 100 MHz mode at
#        300 K holds ~6e4 thermal photons.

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
print("bp19_em_classical_limit.sage  (DT-Bayesian-plus: classical electrodynamics as a limit)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[M1] The classical field is the large-photon-number limit")
nb, z, M = var("nb z M")
assume(nb > 0)
assume(M > 0)
G = exp(nb * (z - 1))                                   # Poisson generating function (coherent state)
mean_n = diff(G, z).subs(z=1)
var_n = (diff(G, z, 2) + diff(G, z) - diff(G, z) ** 2).subs(z=1)
ok("coherent state: Poisson statistics, mean n = nbar and Var(n) = nbar", zero(mean_n - nb) and zero(var_n - nb))
ok("relative number fluctuation nbar^(-1/2) -> 0 as nbar -> oo", limit(sqrt(var_n) / mean_n, nb=oo) == 0)

exec(r'''
import math
def coherent_quadrature(nbar, nmax=600):
    alpha = math.sqrt(nbar)
    n = np.arange(nmax)
    logc = -nbar / 2 + n * math.log(alpha) - 0.5 * np.array([math.lgamma(k + 1) for k in n])
    c = np.exp(logc)
    a = np.diag(np.sqrt(np.arange(1, nmax)), 1)          # annihilation operator
    X = a + a.T                                            # field quadrature
    mX = c @ X @ c
    vX = c @ X @ X @ c - mX ** 2
    return float(np.sum(c ** 2)), float(mX), float(vX)
res = [(nbar,) + coherent_quadrature(nbar) for nbar in (4.0, 25.0, 100.0)]
''', globals())
for nbar_, norm_, mX_, vX_ in res:
    print("  nbar = %5.0f: norm %.12f, <X> = %.9f (2 sqrt(nbar) = %.9f), Var X = %.9f, sd/<X> = %.4f"
          % (nbar_, norm_, mX_, 2 * sqrt(nbar_), vX_, sqrt(vX_) / mX_))
ok("coherent quadrature: <X> = 2 sqrt(nbar) and Var X = 1 (vacuum) for nbar = 4, 25, 100 (to 1e-9)",
   all(abs(m_ - 2 * np.sqrt(n_)) < 1e-9 and abs(v_ - 1) < 1e-9 for n_, _, m_, v_ in res))

rel_thermal = sqrt((nb + nb ** 2) / M) / nb
ok("thermal light, M modes: relative energy fluctuation = sqrt((1 + 1/nbar)/M) (Einstein 1909 per mode)",
   zero(rel_thermal ** 2 - (1 + 1 / nb) / M))
ok("one thermal mode never sharpens (relative fluctuation -> 1 as nbar -> oo); many modes do (-> 0 as M -> oo)",
   limit(rel_thermal.subs(M=1), nb=oo) == 1 and limit(rel_thermal, M=oo) == 0)
print("  => a phase-aligned coherent quadrature concentrates relative to its mean (sd/<X> = 1/(2 sqrt nbar));")
print("     photon counts alone do not fix the phase (a uniform phase mixture has the same counts, zero")
print("     mean field and Var X = 2 nbar + 1). Thermal energy sharpens over many modes: the EM case of N -> oo.")

# ---------------------------------------------------------------------------
print("\n[M2] Radiation reaction is the dissipative coupling")
m, tau, w, A, t = var("m tau w A t")
for s_ in (m, tau, w, A):
    assume(s_ > 0)
xo = A * cos(w * t)
E_osc = m * w ** 2 * A ** 2 / 2
P_avg = (w / (2 * pi)) * integrate(m * tau * diff(xo, t, 2) ** 2, t, 0, 2 * pi / w)   # Larmor, cycle mean
ok("Larmor: cycle-averaged power / oscillator energy = tau w^2 (energy damping rate)",
   zero(P_avg / E_osc - tau * w ** 2))
ok("on the conservative orbit the Abraham-Lorentz force m tau x''' = -m tau w^2 x' (velocity damping)",
   zero(tau * diff(xo, t, 3) + tau * w ** 2 * diff(xo, t)))

exec(r'''
tau_n, w_n = 1e-3, 1.0
roots = np.roots([tau_n, -1.0, 0.0, -w_n ** 2])     # tau s^3 - s^2 - w^2 = 0
run = max(r.real for r in roots if abs(r.imag) < 1e-12)
pair = [r for r in roots if abs(r.imag) > 1e-6]
re_pair = pair[0].real
''', globals())
print("  exact Abraham-Lorentz, tau w = 1e-3: runaway root %.4f (1/tau = %.1f), damped pair Re s = %.6e"
      " (-tau w^2/2 = %.6e)" % (run, 1 / tau_n, re_pair, -tau_n * w_n ** 2 / 2))
ok("exact Abraham-Lorentz equation: damped pair Re s ~ -tau w^2/2 (leading order; to 1%) plus a runaway root > 0.9/tau",
   abs(re_pair / (-tau_n * w_n ** 2 / 2) - 1) < 1e-2 and run > 0.9 / tau_n)
print("  => the point-charge Abraham-Lorentz equation is not self-consistent (runaway, in the response,")
print("     not the noise); reduced order (Landau-Lifshitz) or a finite charge with causal cutoff")
print("     (Ford-O'Connell) removes it. This check solves only the original cubic.")

# ---------------------------------------------------------------------------
print("\n[M3] The coupling that dissipates also fluctuates: Einstein-Hopf and Planck")
q, eps0, c, u, emode, kT, hb, Lam = var("q eps0 c u emode kT hb Lam")
for s_ in (q, eps0, c, u, kT, hb, Lam):
    assume(s_ > 0)
tau_q = q ** 2 / (6 * pi * eps0 * m * c ** 3)
S1 = q ** 2 * u / (3 * eps0)                    # one-sided force spectrum q^2 <E_x^2>_w, isotropic
P_abs = pi * S1 / (2 * m)                       # resonant absorption by a weakly damped oscillator
U_eq = P_abs / (tau_q * w ** 2)
ok("absorption = radiation damping at U = pi^2 c^3 u / w^2 (Planck 1900)", zero(U_eq - pi ** 2 * c ** 3 * u / w ** 2))
ok("the balance is independent of the coupling: charge and mass cancel", zero(diff(U_eq, q)) and zero(diff(U_eq, m)))
U_mode = U_eq.subs({u: w ** 2 * emode / (pi ** 2 * c ** 3)})
ok("with the mode density w^2/(pi^2 c^3), the oscillator holds the energy of one field mode", zero(U_mode - emode))
RJ = integrate(w ** 2 * kT / (pi ** 2 * c ** 3), w, 0, Lam)
ok("kT per mode (classical field): the energy density up to cutoff grows as Lam^3 -> oo (Rayleigh-Jeans)",
   zero(RJ - Lam ** 3 * kT / (3 * pi ** 2 * c ** 3)) and limit(RJ, Lam=oo) == oo)
x_ = var("x_")
eq_mode = hb * w / 2 * coth(hb * w / (2 * kT))
ok("quantum FDT mode energy (hbar w/2) coth(hbar w/2kT) -> hbar w/2 as T -> 0 (zero-point jitter remains)",
   limit(eq_mode, kT=0, dir="+") == hb * w / 2)
SB = numerical_integral(lambda s: float(s) ** 3 / (exp(float(s)) - 1) if s > 0 else 0.0, 0, 200)[0]
ok("Planck (thermal part): Int x^3/(e^x - 1) dx = pi^4/15, a finite Stefan-Boltzmann density (to 1e-9)",
   abs(SB - float(pi ** 4 / 15)) < 1e-9)

exec(r'''
rng = np.random.default_rng(19)
def langevin_energy(gam, kT, T, dt=0.005, n=4000, noise=True):
    x = np.zeros(n); v = np.zeros(n)
    if not noise:
        x[:] = np.sqrt(2.0)                            # start with energy 1
    steps = int(T / dt); s = np.sqrt(2 * gam * kT * dt)
    acc = []; t0 = int(2 * steps / 3)
    for k in range(steps):
        v += (-x - gam * v) * dt + (s * rng.standard_normal(n) if noise else 0.0)
        x += v * dt
        if k >= t0 and k % 50 == 0:
            acc.append(np.mean(0.5 * (v ** 2 + x ** 2)))
    return float(np.mean(acc)), float(np.mean(0.5 * (v ** 2 + x ** 2)))
E_a, _ = langevin_energy(0.05, 1.0, 300.0)
E_b, _ = langevin_energy(0.2, 1.0, 300.0)
_, E_c = langevin_energy(0.05, 1.0, 300.0, noise=False)
''', globals())
print("  Langevin oscillator, kT = 1: stationary <E> = %.4f (Gam = 0.05), %.4f (Gam = 0.2); no noise: E(300) = %.2e"
      % (E_a, E_b, E_c))
ok("with field noise the oscillator holds kT for both damping rates (to 4%): equilibrium is set by the bath",
   abs(E_a - 1) < 0.04 and abs(E_b - 1) < 0.04)
ok("radiation damping without noise drains the oscillator (E < 1e-5): a bath at T > 0 forbids noiseless damping",
   E_c < 1e-5)

# ---------------------------------------------------------------------------
print("\n[M4] The most probable path in the imposed-drag Langevin model is the damped Lorentz motion (single drag)")
v1, v2, v3, B1, B2, B3 = var("v1 v2 v3 B1 B2 B3")
vv = vector([v1, v2, v3]); BB = vector([B1, B2, B3])
ok("the magnetic force does no work: v.(v x B) = 0", zero(vv.dot_product(vv.cross_product(BB))))
Gam, qB = var("Gam qB")
X1 = function("X1")(t); X2 = function("X2")(t)
# damped Lorentz motion in a well, uniform B along z: m x'' = -m w^2 x + q v x B - m Gam v
acc1 = -w ** 2 * X1 + qB / m * diff(X2, t) - Gam * diff(X1, t)
acc2 = -w ** 2 * X2 - qB / m * diff(X1, t) - Gam * diff(X2, t)
Ev = m * (diff(X1, t) ** 2 + diff(X2, t) ** 2) / 2 + m * w ** 2 * (X1 ** 2 + X2 ** 2) / 2
dE = diff(Ev, t).subs({diff(X1, t, 2): acc1, diff(X2, t, 2): acc2})
ok("on the damped Lorentz path dE/dt = -m Gam |v|^2 exactly (the magnetic term drops out)",
   zero(dE + m * Gam * (diff(X1, t) ** 2 + diff(X2, t) ** 2)))

exec(r'''
from scipy.integrate import solve_ivp
def cons_path_cost(gam, m=1.0, w=1.0, qB=0.7, kT=1.0, T=20.0, n=40001):
    f = lambda t, y: [y[2], y[3], -w**2*y[0] + qB/m*y[3], -w**2*y[1] - qB/m*y[2]]
    tt = np.linspace(0, T, n)
    s = solve_ivp(f, (0, T), [1.0, 0.0, 0.0, 0.5], t_eval=tt, method="DOP853", rtol=1e-12, atol=1e-12)
    x, y = s.y[0], s.y[1]; h = tt[1] - tt[0]
    vx, vy = np.gradient(x, h), np.gradient(y, h)
    ax, ay = np.gradient(vx, h), np.gradient(vy, h)
    # Onsager-Machlup residual of the DAMPED equation evaluated on the CONSERVATIVE path
    rx = m*ax + m*w**2*x - qB*vy + m*gam*vx
    ry = m*ay + m*w**2*y + qB*vx + m*gam*vy
    sl = slice(5, -5)
    I = np.trapezoid((rx**2 + ry**2)[sl], tt[sl]) / (4*m*gam*kT)
    I_formula = m*gam*np.trapezoid((vx**2 + vy**2)[sl], tt[sl]) / (4*kT)
    return I, I_formula
Ia, Fa = cons_path_cost(0.1)
Ib, Fb = cons_path_cost(0.01)
''', globals())
print("  conservative Lorentz path (well + uniform B) under radiation damping Gam = 0.1, 0.01:"
      " I = %.5f, %.6f (m Gam Int v^2/4kT = %.5f, %.6f)" % (Ia, Ib, Fa, Fb))
ok("the conservative Lorentz path costs m Gam Int |v|^2 dt/(4kT) (to 1e-4), falling linearly with Gam (ratio 10):"
   " deterministic Lorentz motion = weak-radiation limit", abs(Ia / Fa - 1) < 1e-4 and abs(Ib / Fb - 1) < 1e-4
   and abs(Ia / Ib - 10) < 1e-3)

# ---------------------------------------------------------------------------
print("\n[M5] (print) Scales")
exec(r'''
e_, me_, c_, eps_, hb_, kB_ = 1.602176634e-19, 9.1093837e-31, 2.99792458e8, 8.8541878128e-12, 1.054571817e-34, 1.380649e-23
tau_e = e_**2 / (6*np.pi*eps_*me_*c_**3)
w_opt = 3.5e15
nph = 1e-3 / (2*np.pi*hb_*c_/1e-6) * 1e-6
n_rf = kB_*300 / (hb_*2*np.pi*1e8)
''', globals())
print("  electron tau = %.3e s; optical line w = 3.5e15 rad/s: damping %.2e /s, Q = %.1e" % (tau_e, tau_e * w_opt ** 2, 1 / (tau_e * w_opt)))
print("  1 mW laser at 1 um: %.1e photons per microsecond, relative fluctuation %.1e" % (nph, 1 / np.sqrt(nph)))
print("  100 MHz mode at 300 K: %.1e thermal photons" % n_rf)
print("  => everyday fields and charges sit deep in the high-probability limit: given Maxwell's")
print("     equations and the Lorentz force (SR-EM), their deterministic reading is that limit.")

print("\nAll checks passed.")
