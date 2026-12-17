#!/usr/bin/env sage
# bp16_em_pointer - DT-Bayesian-plus: electromagnetism keeps the pointer at position
#   (premise P2, an operational premise, illustrated for dipole couplings; bp15)
#
# Source (primary): bp15 (P2 illustrated for potential couplings f(x)); route 3 / SR-EM (Maxwell and
#   the Lorentz force on route 3, P = 0 with P the pressure; minimal coupling p - qA); bp13 (decoherence, coherent
#   states); Interps 4, 26.
# Context (standard): Goppert-Mayer 1931 gauge transformation (velocity gauge p.A -> length gauge
#   -q x.E in the long-wavelength limit); Power-Zienau-Woolley multipolar form; gauge invariance
#   of position densities and of the kinetic momentum p - qA; Aharonov-Bohm 1959; pointer states
#   of a field mode under loss are coherent states (Zurek-Habib-Paz 1993; Glauber 1963).
#
# Inputs:
#   context        - the above.
#   identification - charged matter couples through minimal coupling p - qA (SR-EM); the field
#                    loses energy to an environment through the linear coupling a (x) b^dag.
#   ansatz         - long wavelength: A(t) spatially uniform over the system (dipole limit;
#                    multipole corrections are of order (size / wavelength), print); a driven
#                    anharmonic well (G2) and a photon-loss channel (G3) as model systems.
#
# Results:
#   [G1] Goppert-Mayer, exact symbolic: psi = exp(i q x A(t)/hbar) phi solves the minimal-coupling
#        Schrodinger equation iff phi solves the length-gauge one with coupling -q x E,
#        E = -dA/dt. The momentum coupling p.A becomes a POSITION coupling. Position density
#        |psi|^2 = |phi|^2 and kinetic momentum (p - qA) psi <-> p phi are gauge-invariant;
#        canonical momentum is not (so it cannot be a pointer).
#   [G2] Numerical: a charged particle in a well driven by a pulse, split-step in both gauges:
#        position densities agree at every time (to the splitting error, which falls as dt^2);
#        canonical momentum distributions differ by the shift A(t), kinetic ones agree.
#   [G3] The field's own pointer: under photon loss (Lindblad a) a coherent state stays exactly
#        pure while a Fock state and a cat state of the same mean energy decohere: the
#        einselected field states are coherent = classical field values.
#   [G4] (print) Magnetic-dipole / electric-dipole ~ alpha for atoms; Aharonov-Bohm phases depend
#        only on the winding of position-space paths (a function of position histories), so they
#        shift interference but select no other pointer.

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
print("bp16_em_pointer.sage  (DT-Bayesian-plus: electromagnetism and the pointer)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[G1] Goppert-Mayer: minimal coupling p.A is a position coupling -q x E in disguise")
x, t, q, hb, m = var("x t q hb m")
assume(hb > 0)
assume(m > 0)
phi = function("phi")(x, t)
A = function("A")(t)
V = function("V")(x)
U = exp(I * q * x * A / hb)
psi = U * phi


def Pi(f):                                       # kinetic momentum p - qA
    return -I * hb * diff(f, x) - q * A * f


E = -diff(A, t)
R_psi = I * hb * diff(psi, t) - (Pi(Pi(psi)) / (2 * m) + V * psi)
R_phi = I * hb * diff(phi, t) - (-hb ** 2 / (2 * m) * diff(phi, x, 2) + V * phi - q * x * E * phi)
ok("i hbar psi_t - [(p - qA)^2/2m + V] psi = exp(i q x A/hbar) x {i hbar phi_t - [p^2/2m + V "
   "- q x E] phi}: velocity gauge <=> length gauge, exactly",
   zero((R_psi / U - R_phi).expand()))
ok("kinetic momentum: (p - qA) psi = exp(i q x A/hbar) p phi (gauge-invariant)",
   zero((Pi(psi) / U - (-I * hb * diff(phi, x))).expand()))
print("  position density |psi|^2 = |phi|^2 since the gauge map is a position-dependent phase "
      "(checked numerically in [G2])")
p_can = -I * hb * diff(psi, x) / U
ok("canonical momentum is NOT invariant: p psi = exp(i q x A/hbar)(p phi + q A phi) -- shifted by "
   "qA, so it is gauge-dependent and cannot be a pointer",
   zero((p_can - (-I * hb * diff(phi, x) + q * A * phi)).expand()))

# ---------------------------------------------------------------------------
print("\n[G2] Numerical: a driven charge in a well, both gauges (hbar = m = q = 1)")
exec(r'''
import numpy as np
Ng, Lx = 1024, 60.0
xg = np.linspace(-Lx / 2, Lx / 2, Ng, endpoint=False)
dx = xg[1] - xg[0]
k = 2 * np.pi * np.fft.fftfreq(Ng, d=dx)
Vx = 0.5 * xg ** 2 / (1 + 0.05 * xg ** 2)          # an anharmonic well
w_L, A0, Tp = 0.8, 1.2, 20.0
def Af(t):
    return A0 * np.sin(np.pi * t / Tp) ** 2 * np.sin(w_L * t)
def Ef(t, h=1e-6):
    return -(Af(t + h) - Af(t - h)) / (2 * h)
# ground state by imaginary time
g = np.exp(-xg ** 2 / 2).astype(complex)
for _ in range(4000):
    g = g * np.exp(-Vx * 0.005 / 2)
    g = np.fft.ifft(np.exp(-k ** 2 / 2 * 0.005) * np.fft.fft(g))
    g = g * np.exp(-Vx * 0.005 / 2)
    g /= np.sqrt(np.sum(abs(g) ** 2) * dx)
def run(dt, t_end):
    ps_v, ps_l = g.copy(), g.copy()
    n = int(round(t_end / dt))
    for s in range(n):
        tm = (s + 0.5) * dt
        # velocity gauge: (k - A)^2/2 kinetic, V
        ps_v = ps_v * np.exp(-1j * Vx * dt / 2)
        ps_v = np.fft.ifft(np.exp(-1j * (k - Af(tm)) ** 2 / 2 * dt) * np.fft.fft(ps_v))
        ps_v = ps_v * np.exp(-1j * Vx * dt / 2)
        # length gauge: k^2/2 kinetic, V - x E
        W = Vx - xg * Ef(tm)
        ps_l = ps_l * np.exp(-1j * W * dt / 2)
        ps_l = np.fft.ifft(np.exp(-1j * k ** 2 / 2 * dt) * np.fft.fft(ps_l))
        ps_l = ps_l * np.exp(-1j * W * dt / 2)
    return ps_v, ps_l
t_mid = 7.3
G2 = {}
for dt in (0.004, 0.002):
    pv, pl = run(dt, t_mid)
    dens = float(np.max(np.abs(abs(pv) ** 2 - abs(pl) ** 2)))
    Pv = np.abs(np.fft.fft(pv)) ** 2; Pv /= Pv.sum()
    Pl = np.abs(np.fft.fft(pl)) ** 2; Pl /= Pl.sum()
    mk_v = float(np.sum(k * Pv)); mk_l = float(np.sum(k * Pl))
    G2[dt] = (dens, mk_v, mk_l)
A_mid = float(Af(t_mid))
xmean = float(np.sum(xg * abs(pl) ** 2) * dx)
''', globals())
for dt_, (dn, mv, ml) in sorted(G2.items(), reverse=True):
    print("  dt = %.3f: max |rho_v - rho_l| = %.2e;  <p_can>: velocity %.5f, length %.5f; A(t) = %.5f"
          % (dt_, dn, mv, ml, A_mid))
print("  <x>(t = %.1f) = %.4f (the charge is driven)" % (t_mid, xmean))
d1, d2 = G2[0.004][0], G2[0.002][0]
ok("position densities agree in both gauges (max dev %.1e at dt = 0.002), and the gap falls as "
   "dt^2 (ratio %.2f): it is splitting error only" % (d2, d1 / d2), d2 < 1e-4 and 3.5 < d1 / d2 < 4.5)
mv, ml = G2[0.002][1], G2[0.002][2]
ok("canonical momenta differ by exactly the shift: <p>_vel - <p>_len = A(t) (%.5f vs %.5f); the "
   "kinetic momentum <p - A>_vel = <p>_len" % (mv - ml, A_mid),
   abs((mv - ml) - A_mid) < 1e-4 and abs(xmean) > 1e-2)

# ---------------------------------------------------------------------------
print("\n[G3] The field's pointer: coherent states survive photon loss")
exec(r'''
from scipy.linalg import expm
nf = 26
a = np.diag(np.sqrt(np.arange(1, nf)), 1).astype(complex)
ad = a.conj().T
I_ = np.eye(nf)
kap = 1.0
# vectorised Lindblad (row-major vec): L rho = kap (a rho a^dag - {a^dag a, rho}/2)
Lsup = kap * (np.kron(a, a.conj()) - 0.5 * np.kron(ad @ a, I_) - 0.5 * np.kron(I_, (ad @ a).T))
def coh(al):
    v = np.zeros(nf, dtype=complex); v[0] = 1
    from math import factorial
    v = np.array([np.exp(-abs(al) ** 2 / 2) * al ** n / np.sqrt(float(factorial(n))) for n in range(nf)])
    return v / np.linalg.norm(v)
al = 2.0
states = {"coherent |2>": coh(al), "Fock |4>": np.eye(nf)[4].astype(complex),
          "cat |2> + |-2>": (coh(al) + coh(-al)) / np.linalg.norm(coh(al) + coh(-al))}
G3 = {}
for name, v in states.items():
    rho0 = np.outer(v, v.conj())
    pur = []
    for tt in (0.1, 0.3, 1.0):
        r = (expm(Lsup * tt) @ rho0.reshape(-1)).reshape(nf, nf)
        pur.append(float(np.trace(r @ r).real))
    G3[name] = pur
''', globals())
for name, pur in G3.items():
    print("  %-16s purity at kappa t = 0.1, 0.3, 1.0: %s" % (name, " ".join("%.6f" % p_ for p_ in pur)))
ok("a coherent state stays pure under loss (purity 1 - %.0e): the field's pointer states are "
   "coherent states, i.e. classical field values" % (1 - min(G3["coherent |2>"])),
   min(G3["coherent |2>"]) > 1 - 1e-8)
ok("Fock and cat states of the same mean energy lose purity (< 0.75 at kappa t = 0.3)",
   G3["Fock |4>"][1] < 0.75 and G3["cat |2> + |-2>"][1] < 0.75)

# ---------------------------------------------------------------------------
print("\n[G4] Beyond the dipole limit (print)")
alpha = 1 / 137.035999
print("  magnetic-dipole / electric-dipole coupling for atoms ~ v/c ~ alpha = %.4f;" % alpha)
print("  multipole corrections ~ (size / wavelength): 0.1 nm / 500 nm = %.0e." % (0.1 / 500))
print("  Aharonov-Bohm: the phase q Phi/hbar depends only on how a position-space path winds round")
print("  the flux -- a function of position histories -- so it shifts interference but selects no")
print("  other pointer. Zeeman mu.B(x) couplings are position-dependent through B(x): Stern-Gerlach (bp15).")

print("\nOntic vs epistemic: gauge freedom is a freedom in the DESCRIPTION; the position density and")
print("  kinetic momentum are the ontic, gauge-invariant quantities, and position is what the")
print("  world's couplings record. Which gauge a knower calculates in is epistemic bookkeeping.")

print("\nAll checks passed.")
