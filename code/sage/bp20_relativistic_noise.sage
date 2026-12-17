#!/usr/bin/env sage
# bp20_relativistic_noise - DT-Bayesian-plus, classical sector (Interps 25, 26): special
#   relativity constrains the noise, and Newtonian mechanics is its low-velocity limit
#
# Source (primary): SR-EM (special relativity and its low-velocity Newtonian limit recovered in
#   DT); bp9 (Onsager-Machlup cost, the damped equation as the most probable path); bp8 F1
#   (fluctuation-dissipation); bp19 (the electromagnetic sector).
# Context (standard): Juttner 1911 equilibrium f ~ exp(-E/kT), E = sqrt(p^2 c^2 + m^2 c^4), with
#   normalisation and mean energy in modified Bessel functions; relativistic Langevin and
#   Ornstein-Uhlenbeck processes (Debbasch, Mallick & Rivet 1997; Dunkel & Hanggi 2009 review);
#   the covariant thermal weight exp(-beta_mu p^mu), beta^mu = u^mu / kT (bath four-velocity).
#
# Inputs:
#   context        - the above.
#   identification - the bath that supplies the noise has a rest frame (its four-velocity u^mu);
#                    fluctuation-dissipation holds in that frame.
#   imported       - special relativity and its Newtonian limit (SR-EM).
#   ansatz         - a one-dimensional relativistic Langevin process dp = -alpha v dt + sqrt(2D) dW
#                    (Ito) with D = alpha kT; a harmonic well for the path check.
#   Dimensions: R1's normalisation, <E> and <v^2> use the 3D measure d^3p; R1's 15.7% tail and
#   R2-R3 are one-dimensional. The printed Z is the shifted normalisation e^z Z.
#
# Results:
#   [R1] JUTTNER. Every speed v = p c^2/E is below c (exactly); the 3D normalisation is
#        4 pi m^2 c kT K2(z) (z = m c^2/kT) and <E> = m c^2 K1/K2 + 3kT (quadrature, z = 0.5,
#        1, 10); for kT << mc^2 the kinetic energy -> 3kT/2 and <v^2> -> 3kT/m (Maxwell-
#        Boltzmann, Newtonian), for kT >> mc^2 <E> -> 3kT. Maxwell-Boltzmann at kT = mc^2/2
#        puts 15.7% of the 1D probability at |v| > c; Juttner puts none.
#   [R2] RELATIVISTIC LANGEVIN. The zero-flux condition of the Fokker-Planck equation with
#        D = alpha kT and drift -alpha v is solved by exp(-E/kT): fluctuation-dissipation gives
#        the Juttner state. Simulated at kT = 0.5 and 0.01 mc^2 the ensemble reaches the 1D
#        Juttner mean energy, with every speed below c.
#   [R3] CAUSAL NOISE. Every relativistic trajectory stays inside its light cone (max |dx|/ct <
#        1), whereas the nonrelativistic heat kernel puts probability erfc(...) > 0 outside it
#        at every t > 0, tending to 1 as t -> 0.
#   [R4] COVARIANCE. The thermal weight beta_mu p^mu is Lorentz invariant (boost, exact), so the
#        Juttner state is the bath-frame form of one covariant law: the noise singles out the
#        bath's frame, not a preferred frame of the world.
#   [R5] NEWTONIAN LIMIT. The zero-cost path of the relativistic Langevin process is the damped
#        relativistic equation dp/dt = F - alpha v; integrating the deterministic equations over
#        30 time units in a harmonic well, it departs from the damped Newtonian path by ~(v/c)^2:
#        < 3e-4 at initial speed v_max = 0.01c, > 1e-2 at 0.5c. The low-velocity condition
#        recovers bp9's Newtonian mechanics; for the stochastic process the limit is formal here.
#   [R6] (print) kT/mc^2 for an electron at 300 K and in the solar core, a proton at 1e9 K.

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
print("bp20_relativistic_noise.sage  (DT-Bayesian-plus: special relativity and the noise)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[R1] Juttner equilibrium: relativistic thermal noise, Newtonian at low temperature")
p, m, c = var("p m c")
for s_ in (m, c):
    assume(s_ > 0)
E = sqrt(p ** 2 * c ** 2 + m ** 2 * c ** 4)
v = p * c ** 2 / E
ok("every speed is below c: c^2 - v^2 = m^2 c^6 / E^2 > 0 exactly", zero(c ** 2 - v ** 2 - m ** 2 * c ** 6 / E ** 2))
ok("v = dE/dp (the group velocity)", zero(diff(E, p) - v))

exec(r'''
from scipy.integrate import quad
from scipy.special import kve, erfc as sp_erfc
def juttner3(z):                       # units m = c = 1, kT = 1/z
    kT = 1.0 / z
    w = lambda q: 4*np.pi*q*q*np.exp(-(np.sqrt(q*q+1) - 1)/kT)   # shifted for stability
    Z = quad(w, 0, np.inf, limit=400)[0]
    Em = quad(lambda q: w(q)*np.sqrt(q*q+1), 0, np.inf, limit=400)[0] / Z
    v2 = quad(lambda q: w(q)*q*q/(q*q+1), 0, np.inf, limit=400)[0] / Z
    Z_formula = 4*np.pi*kT*kve(2, z)           # = 4 pi m^2 c kT K2(z) e^{z}, matching the shift
    E_formula = kve(1, z)/kve(2, z) + 3*kT
    return Z, Z_formula, Em, E_formula, v2
rows = [(z,) + juttner3(z) for z in (0.5, 1.0, 10.0)]
lo = juttner3(1000.0)
hi = juttner3(0.01)
''', globals())
for z_, Z_, Zf_, Em_, Ef_, v2_ in rows:
    print("  z = mc^2/kT = %5.1f: Z_shifted = %.10f (Bessel %.10f), <E> = %.10f (m c^2 K1/K2 + 3kT = %.10f)" % (z_, Z_, Zf_, Em_, Ef_))
ok("3D Juttner: normalisation 4 pi m^2 c kT K2(z) and <E> = m c^2 K1/K2 + 3kT (quadrature, to 1e-8)",
   all(abs(Z_ / Zf_ - 1) < 1e-8 and abs(Em_ / Ef_ - 1) < 1e-8 for _, Z_, Zf_, Em_, Ef_, _ in rows))
kT_lo = 1 / 1000.0
print("  kT = 1e-3 mc^2: (<E> - mc^2)/kT = %.5f, <v^2>/(kT/m) = %.5f;  kT = 100 mc^2: <E>/kT = %.5f"
      % ((lo[2] - 1) / kT_lo, lo[4] / kT_lo, hi[2] * 0.01))
ok("Newtonian limit kT << mc^2: kinetic energy -> 3kT/2 and <v^2> -> 3kT/m (Maxwell-Boltzmann, to 0.5%)",
   abs((lo[2] - 1) / kT_lo / 1.5 - 1) < 5e-3 and abs(lo[4] / kT_lo / 3 - 1) < 5e-3)
ok("ultrarelativistic limit kT >> mc^2: <E> -> 3kT (to 1%)", abs(hi[2] * 0.01 / 3 - 1) < 1e-2)
exec(r'''
mb_out = float(sp_erfc(1/np.sqrt(2*0.5)))      # 1D Maxwell-Boltzmann, sigma_v^2 = kT/m = 0.5 c^2
''', globals())
print("  1D Maxwell-Boltzmann at kT = mc^2/2: P(|v| > c) = %.4f; Juttner: 0 (every v < c)" % mb_out)
ok("Newtonian thermal noise at kT = mc^2/2 would put %.1f%% of the probability at |v| > c" % (100 * mb_out),
   abs(mb_out - 0.1573) < 1e-3)

# ---------------------------------------------------------------------------
print("\n[R2] Relativistic Langevin: fluctuation-dissipation gives the Juttner state")
kT, D, al = var("kT D al")
for s_ in (kT, D, al):
    assume(s_ > 0)
f = exp(-E / kT)
flux = -D * diff(f, p) - (D / kT) * v * f       # D = al kT, drift -al v = -(D/kT) v
ok("zero Fokker-Planck flux: -D f' - (D/kT) v f = 0 for f = exp(-E/kT)", zero(flux))

exec(r'''
rng = np.random.default_rng(20)
def rel_langevin(kT, alpha=1.0, T=40.0, dt=1e-3, n=20000):
    D = alpha*kT
    p = np.zeros(n); x = np.zeros(n); maxv = 0.0; maxcone = 0.0
    steps = int(T/dt); s = np.sqrt(2*D*dt)
    for k in range(steps):
        v = p/np.sqrt(p*p + 1)
        x += v*dt
        p += -alpha*v*dt + s*rng.standard_normal(n)
        maxv = max(maxv, float(np.max(np.abs(v))))
    tt = steps*dt
    E_sim = float(np.mean(np.sqrt(p*p + 1)))
    w = lambda q: np.exp(-(np.sqrt(q*q+1)-1)/kT)
    Z = quad(w, -np.inf, np.inf, limit=400)[0]
    E_j = quad(lambda q: w(q)*np.sqrt(q*q+1), -np.inf, np.inf, limit=400)[0]/Z
    se = float(np.std(np.sqrt(p*p+1))/np.sqrt(n))
    return E_sim, E_j, se, maxv, float(np.max(np.abs(x))/tt)
r_hot = rel_langevin(0.5)
r_cold = rel_langevin(0.01, T=40.0, dt=2e-3)
''', globals())
for name_, r_ in (("kT = 0.5 mc^2 ", r_hot), ("kT = 0.01 mc^2", r_cold)):
    print("  %s: <E> = %.5f (1D Juttner %.5f, SE %.1e), max |v|/c = %.4f, max |dx|/(ct) = %.4f" % ((name_,) + r_))
ok("simulated relativistic Langevin reaches the 1D Juttner mean energy (within 4 SE + dt bias 1e-3) at both temperatures",
   all(abs(r_[0] - r_[1]) < 4 * r_[2] + 1e-3 for r_ in (r_hot, r_cold)))
ok("every simulated speed stays below c", r_hot[3] < 1 and r_cold[3] < 1)

# ---------------------------------------------------------------------------
print("\n[R3] Causal noise: relativistic paths stay inside the light cone")
ok("relativistic Langevin: every trajectory stays inside its light cone (max |dx|/ct < 1)", r_hot[4] < 1 and r_cold[4] < 1)
t, Dx = var("t Dx")
assume(t > 0)
assume(Dx > 0)
outside = erfc(c * t / sqrt(4 * Dx * t))       # nonrelativistic heat kernel mass beyond |x| = ct
o1 = outside.subs({c: 1, Dx: 1, t: 1}).n(); o2 = outside.subs({c: 1, Dx: 1, t: 1/100}).n()
print("  heat kernel (c = Dx = 1): mass beyond |x| = ct is %.3f at t = 1, %.3f at t = 0.01" % (o1, o2))
ok("nonrelativistic diffusion puts probability erfc(c t/sqrt(4 Dx t)) > 0 outside the light cone, -> 1 as t -> 0",
   o1 > 0 and o2 > o1 and limit(outside, t=0, dir="+") == 1)

# ---------------------------------------------------------------------------
print("\n[R4] Covariance: the thermal weight beta_mu p^mu is Lorentz invariant")
Ep, px, V, u0, u1 = var("Ep px V u0 u1")
assume(abs(V) < 1)
g = 1 / sqrt(1 - V ** 2)
Lb = matrix(SR, [[g, -g * V], [-g * V, g]])       # boost, c = 1
eta = diagonal_matrix(SR, [1, -1])
ok("a boost preserves the Minkowski metric: L^T eta L = eta", all(zero(e_) for e_ in (Lb.T * eta * Lb - eta).list()))
pv = vector(SR, [Ep, px]); uv = vector(SR, [u0, u1])
ok("beta_mu p^mu = (u.p)/kT is the same in every frame: the Juttner weight is one covariant law",
   zero((Lb * uv) * eta * (Lb * pv) - uv * eta * pv))

# ---------------------------------------------------------------------------
print("\n[R5] Newtonian limit: the damped relativistic path approaches the damped Newtonian one")
exec(r'''
from scipy.integrate import solve_ivp
def path_gap(vmax, alpha=0.05, w=1.0, T=30.0):
    A = vmax / w
    rel = lambda t, y: [y[1]/np.sqrt(1 + y[1]**2), -w*w*y[0] - alpha*y[1]/np.sqrt(1 + y[1]**2)]
    new = lambda t, y: [y[1], -w*w*y[0] - alpha*y[1]]
    p0 = vmax/np.sqrt(1 - vmax**2)
    tt = np.linspace(0, T, 3001)
    a = solve_ivp(rel, (0, T), [0.0, p0], t_eval=tt, rtol=1e-12, atol=1e-14, method="DOP853")
    b = solve_ivp(new, (0, T), [0.0, vmax], t_eval=tt, rtol=1e-12, atol=1e-14, method="DOP853")
    return float(np.max(np.abs(a.y[0] - b.y[0])) / A)
gaps = {vm: path_gap(vm) for vm in (0.01, 0.1, 0.5)}
''', globals())
print("  max |x_rel - x_Newton| / amplitude over 30 time units: v_max = 0.01c: %.2e, 0.1c: %.2e, 0.5c: %.2e"
      % (gaps[0.01], gaps[0.1], gaps[0.5]))
ok("the damped relativistic path departs from the damped Newtonian one by ~(v/c)^2: < 3e-4 at 0.01c, > 1e-2 at 0.5c",
   gaps[0.01] < 3e-4 and gaps[0.5] > 1e-2 and gaps[0.01] < gaps[0.1] < gaps[0.5])
ok("the gap scales as (v/c)^2: gap(0.1c)/gap(0.01c) within 30% of 100", abs(gaps[0.1] / gaps[0.01] / 100 - 1) < 0.3)

# ---------------------------------------------------------------------------
print("\n[R6] (print) How relativistic is thermal noise?")
exec(r'''
kB_, me_c2, mp_c2 = 1.380649e-23, 8.1871057769e-14, 1.50327761802e-10
pr = [("electron, 300 K", kB_*300/me_c2), ("electron, solar core 1.5e7 K", kB_*1.5e7/me_c2),
      ("proton, 1e9 K", kB_*1e9/mp_c2)]
''', globals())
for name_, r_ in pr:
    print("  %-30s kT/mc^2 = %.1e" % (name_, r_))
print("  => everyday thermal noise is deep in the Newtonian limit; special relativity bounds the noise")
print("     (speeds < c, causal paths) and the low-velocity condition recovers Newtonian mechanics")
print("     (R5 integrates the deterministic equations; the stochastic version of the limit is formal here).")

print("\nAll checks passed.")
