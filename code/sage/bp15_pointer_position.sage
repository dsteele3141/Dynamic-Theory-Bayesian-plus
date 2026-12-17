#!/usr/bin/env sage
# bp15_pointer_position - DT-Bayesian-plus: realising premise P2 (measurements are position
#   readouts after reversible evolution), an operational premise, in models of route-3 mechanics
#
# Source (primary): routes chart (route 3, P = 0 with P the pressure; mechanics: forces from position-dependent
#   potentials, V(x_i - x_j)); bp6 (premise P2; controllability: any basis is reachable by a
#   reversible W); bp13 (decoherence model; the pointer basis was GIVEN by a QND coupling there);
#   bp2 (Bayes on the record = Luders); Interps 4, 26.
# Context (standard): einselection and the predictability sieve (Zurek 1981, 1993, 2003);
#   Zurek-Habib-Paz, PRL 70, 1187 (1993) (coherent states are the most predictable under
#   quantum Brownian motion); Joos & Zeh 1985 (scattering decoherence); Stern-Gerlach as a
#   position measurement of spin (Bell; Caticha's Entropic Dynamics reduces all measurements to
#   position: credit, S6).
#
# Inputs:
#   context        - the above.
#   identification - route 3: the interactions modelled here are potentials, functions of the
#                    positions (V(x), V(x_i - x_j), scattering phases exp(i k.x)); environment
#                    records as in bp13. Terms: the readout is the apparatus observable (P2);
#                    pointer states are the states stable under a specified channel; a record is
#                    an accessible correlation with the readout.
#   ansatz         - environment couplings are generic smooth functions of position (local fields).
#   (Momentum couplings p.A from electromagnetism are reduced to position couplings x.E in the
#    long-wavelength dipole gauge (Goppert-Mayer); not checked here.)
#
# Results:
#   [Q1] The pointer algebra: operators commuting with a generic position coupling f(x) (distinct
#        values on a grid) are exactly the functions of x (commutant = diagonal, exact over QQ);
#        momentum does not commute. So the states such couplings leave untouched are position
#        states: the pointer IS position (einselection).
#   [Q2] Predictability sieve with dynamics (oscillator + position decoherence): a pure Gaussian's
#        linear-entropy production rate is 4 D <dx^2>/hbar^2 (exact, from the master equation);
#        averaged over a period it is minimal for the coherent state (s^2 + s^-2 >= 2); a
#        squeeze/angle scan of exact Gaussian moments confirms the minimum at s = 1. For a
#        macroscopic body the coherent width sqrt(hbar/m w) is ~1e-16 m: a point (print).
#   [Q3] Scattering writes position: isotropic scattering of wavenumber k decoheres rho(x, x') by
#        1 - sin(k dx)/(k dx) per event -- zero on the diagonal, k^2 dx^2/6 for small dx,
#        saturating at 1 (Joos-Zeh).
#   [Q4] Lattice simulation (16 sites, hopping, 6 environment spins with position-dependent
#        couplings, full Hamiltonian): every position eigenstate produces less entropy than every
#        momentum eigenstate and each of 8 sampled random states; the einselected basis is position.
#   [Q5] Stern-Gerlach: spin -> position by a reversible (gamma = 0) coupling F sigma_z z (separation
#        F t^2/m, exact Heisenberg solution); split-step wave packets: branch overlap -> 0, and
#        Bayes on the sign of z gives spin up with probability |a|^2 and the Luders state (bp2).
#        A spin measurement IS a position reading after reversible evolution: P2(b) in a case.

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e)
    for f in (lambda u: u.simplify_full(), lambda u: u.canonicalize_radical(),
              lambda u: u.simplify_trig().simplify_full(),
              lambda u: u.trig_reduce().simplify_full()):
        try:
            if bool(f(e) == 0):
                return True
        except Exception:
            pass
    return False


print("=" * 70)
print("bp15_pointer_position.sage  (DT-Bayesian-plus: realising P2 in models)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[Q1] Position couplings select position: the commutant of f(x) is the functions of x")
n = 6
xs_ = [QQ(k) for k in range(n)]
fx = diagonal_matrix(QQ, [x_ ** 2 - 3 * x_ + QQ(1) / 7 * x_ ** 3 for x_ in xs_])   # generic f(x)
ok("f(x) takes distinct values on the grid (a generic position coupling)",
   len(set(fx.diagonal())) == n)
rows = []
for i in range(n):
    for j in range(n):
        E = matrix(QQ, n, n)
        E[i, j] = 1
        rows.append((E * fx - fx * E).list())
Mlin = matrix(QQ, rows).transpose()            # A |-> A f - f A on the basis E_ij
ker = Mlin.right_kernel()
diag_only = all(all(v[i * n + j] == 0 for i in range(n) for j in range(n) if i != j)
                for v in ker.basis())
ok("commutant of f(x) has dimension %d = n and contains only diagonal (position) operators"
   % ker.dimension(), ker.dimension() == n and diag_only)
F = matrix(CDF, n, n, lambda a, b: exp(2 * pi * I * a * b / n) / sqrt(n))
Pm = F * diagonal_matrix(CDF, [((k + n // 2) % n) - n // 2 for k in range(n)]) * F.conjugate_transpose()
ok("lattice momentum does not commute with f(x) (||[f, p]|| = %.2f): momentum states are disturbed"
   % (fx.change_ring(CDF) * Pm - Pm * fx.change_ring(CDF)).norm(),
   (fx.change_ring(CDF) * Pm - Pm * fx.change_ring(CDF)).norm() > 1)

# ---------------------------------------------------------------------------
print("\n[Q2] Predictability sieve: the coherent state is the most predictable")
s, lam, wt = var("s lam wt")
assume(s > 0)
assume(lam > 0)
# squeezed Gaussian: <dx^2>(t) = (lam^2/2)(s^2 cos^2 wt + s^-2 sin^2 wt), lam^2 = hbar/(m w)
dx2 = lam ** 2 / 2 * (s ** 2 * cos(wt) ** 2 + sin(wt) ** 2 / s ** 2)
avg = integrate(dx2, wt, 0, 2 * pi) / (2 * pi)
ok("period-averaged <dx^2> = (lam^2/4)(s^2 + s^-2)", zero(avg - lam ** 2 / 4 * (s ** 2 + s ** -2)))
ok("(s^2 + s^-2) - 2 = (s - 1/s)^2 >= 0: minimal (= lam^2/2) iff s = 1, the coherent state",
   zero((s ** 2 + s ** -2 - 2) - (s - 1 / s) ** 2))
# exact entropy-production rate from the master equation, on a pure Gaussian (Fock check)
exec(r'''
import numpy as np
from scipy.linalg import expm
nf = 60
a = np.diag(np.sqrt(np.arange(1, nf)), 1).astype(complex)
X = (a + a.conj().T) / np.sqrt(2)                 # hbar = m = w = 1, lam = 1
P = (a - a.conj().T) / (1j * np.sqrt(2))
vac = np.zeros(nf, dtype=complex); vac[0] = 1
Q2_rate = 0.0
for r in (0.0, 0.3, -0.5):
    Sq = expm(r / 2 * (a @ a - a.conj().T @ a.conj().T))
    psi = Sq @ vac
    rho = np.outer(psi, psi.conj())
    Dc = 0.01
    Lrho = -Dc * (X @ (X @ rho - rho @ X) - (X @ rho - rho @ X) @ X)
    dpur = 2 * np.trace(rho @ Lrho).real
    varx = (psi.conj() @ X @ X @ psi).real - (psi.conj() @ X @ psi).real ** 2
    Q2_rate = max(Q2_rate, abs(-dpur - 4 * Dc * varx))
''', globals())
ok("d(1 - Tr rho^2)/dt = 4 D <dx^2> / hbar^2 for pure states under -D[x,[x,rho]]/hbar^2 "
   "(Fock space, squeezed states; max dev %.1e)" % Q2_rate, Q2_rate < 1e-10)
exec(r'''
def lin_entropy(r, phi, Dc=1e-3, T=2 * np.pi, steps=400):
    # exact Gaussian moments: d sigma/dt = A sigma + sigma A^T + diag(0, 2 Dc)
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    sig = R @ np.diag([np.exp(2 * r) / 2, np.exp(-2 * r) / 2]) @ R.T
    G = np.diag([0.0, 2 * Dc])
    # Van Loan exact integration
    M = np.zeros((4, 4)); M[:2, :2] = A; M[:2, 2:] = G; M[2:, 2:] = -A.T
    E = expm(M * T)
    Phi = E[:2, :2]
    Qn = E[:2, 2:] @ Phi.T
    sigT = Phi @ sig @ Phi.T + Qn
    purity = 0.5 / np.sqrt(np.linalg.det(sigT))
    return 1 - purity
grid = [(r, ph, lin_entropy(r, ph)) for r in np.linspace(-0.8, 0.8, 17)
        for ph in np.linspace(0, np.pi, 7)]
best = min(grid, key=lambda g: g[2])
coh = lin_entropy(0.0, 0.0, Dc=1e-4)
pred = 4 * 1e-4 * 0.5 * 2 * np.pi                 # 4 D <dx^2> T with <dx^2> = 1/2 (weak D)
''', globals())
print("  squeeze/angle scan (17 x 7): minimum at r = %.2f; coherent S_lin(T) = %.5f (weak-D "
      "prediction %.5f)" % (best[0], coh, pred))
ok("exact Gaussian evolution over a period: linear entropy minimal at r = 0 (coherent), "
   "matching 4 D (lam^2/2) T within 1 percent", abs(best[0]) < 1e-12 and abs(coh / pred - 1) < 0.01)
hb_ = 1.054571817e-34
for (lbl, mm, w_) in (("1 g on a 1 Hz pendulum", 1e-3, 2 * pi.n()),
                      ("dust 1e-14 kg, 1 kHz trap", 1e-14, 2e3 * pi.n()),
                      ("electron, 1 THz trap", 9.109e-31, 2e12 * pi.n())):
    print("  %-28s coherent width sqrt(hbar/m w) = %.1e m" % (lbl, sqrt(hb_ / (mm * w_))))

# ---------------------------------------------------------------------------
print("\n[Q3] Scattering reads position: isotropic decoherence factor 1 - sin(k dx)/(k dx)")
th, u = var("th u")
assume(u > 0)
avg_phase = integrate(sin(th) * cos(u * cos(th)), th, 0, pi) / 2      # imaginary part odd -> 0
odd = integrate(sin(th) * sin(u * cos(th)), th, 0, pi)
Fdec = 1 - avg_phase
ok("<exp(i k n.dx)> over directions = sin(u)/u (u = k dx); the sine part averages to 0",
   zero(avg_phase - sin(u) / u) and zero(odd))
ok("decoherence per event 1 - sin(u)/u = u^2/6 + O(u^4) (zero on the diagonal x = x')",
   zero(Fdec.taylor(u, 0, 3) - u ** 2 / 6) and bool(limit(Fdec, u=0) == 0))
ok("and saturates at 1 for k dx >> 1 (one scattering event resolves the position)",
   bool(limit(Fdec, u=oo) == 1))

# ---------------------------------------------------------------------------
print("\n[Q4] Lattice: position-dependent couplings einselect position")
exec(r'''
rng = np.random.default_rng(15)
L, Ne, Jh = 16, 6, 0.05
xg = np.arange(L)
Hs = np.zeros((L, L), dtype=complex)
for j in range(L):
    Hs[j, (j + 1) % L] = Hs[(j + 1) % L, j] = -Jh
sx = np.array([[0, 1], [1, 0]], dtype=complex)
I2 = np.eye(2, dtype=complex)
def env_op(m, k):
    out = np.array([[1.0 + 0j]])
    for j in range(Ne):
        out = np.kron(out, m if j == k else I2)
    return out
H = np.kron(Hs, np.eye(2 ** Ne))
for k in range(Ne):
    q, ph = rng.integers(1, 4), rng.uniform(0, 2 * np.pi)
    fk = 0.4 * np.cos(2 * np.pi * q * xg / L + ph)          # local field: a function of x
    H = H + np.kron(np.diag(fk), env_op(sx, k))
w_, V_ = np.linalg.eigh(H)
ts = np.linspace(2, 20, 10)
Us = [(V_ * np.exp(-1j * w_ * t)) @ V_.conj().T for t in ts]
e0 = np.zeros(2 ** Ne, dtype=complex); e0[0] = 1
def mean_S(phi):
    psi0 = np.kron(phi, e0)
    out = []
    for U in Us:
        M = (U @ psi0).reshape(L, -1)
        r = M @ M.conj().T
        ev = np.linalg.eigvalsh(r); ev = ev[ev > 1e-14]
        out.append(float(-np.sum(ev * np.log(ev))))
    return float(np.mean(out))
S_pos = [mean_S(np.eye(L)[j].astype(complex)) for j in range(L)]
S_mom = [mean_S(np.exp(2j * np.pi * kk * xg / L) / np.sqrt(L)) for kk in range(L)]
S_rand = []
for _ in range(8):
    v = rng.normal(size=L) + 1j * rng.normal(size=L)
    S_rand.append(mean_S(v / np.linalg.norm(v)))
''', globals())
print("  time-averaged system entropy: position states %.3f-%.3f, momentum states %.3f-%.3f, "
      "random %.3f-%.3f" % (min(S_pos), max(S_pos), min(S_mom), max(S_mom), min(S_rand), max(S_rand)))
ok("every position eigenstate produces less entropy than every momentum eigenstate "
   "(max %.3f < min %.3f)" % (max(S_pos), min(S_mom)), max(S_pos) < min(S_mom))
ok("and less than each of 8 sampled random states: the einselected (pointer) basis is position",
   max(S_pos) < min(S_rand))

# ---------------------------------------------------------------------------
print("\n[Q5] Stern-Gerlach: a spin measurement is a position reading after reversible evolution")
t, m, Fz, z0, p0, sz = var("t m Fz z0 p0 sz")
zt = z0 + p0 * t / m + sz * Fz * t ** 2 / (2 * m)
pt = p0 + sz * Fz * t
ok("Heisenberg solution for H = p^2/2m - Fz sigma_z z: dz/dt = p/m, dp/dt = Fz sigma_z; "
   "branch separation z(+1) - z(-1) = Fz t^2 / m",
   zero(diff(zt, t) - pt / m) and zero(diff(pt, t) - sz * Fz)
   and zero(zt.subs({sz: 1}) - zt.subs({sz: -1}) - Fz * t ** 2 / m))
exec(r'''
Ng, Lz = 4096, 200.0
z = np.linspace(-Lz / 2, Lz / 2, Ng, endpoint=False)
dz = z[1] - z[0]
k = 2 * np.pi * np.fft.fftfreq(Ng, d=dz)
F_, dt, nst = 0.5, 0.01, 1200                     # hbar = m = 1, t_final = 12
phi0 = np.exp(-z ** 2 / 4) / (2 * np.pi) ** 0.25  # sigma = 1
a_, b_ = np.sqrt(0.7), np.sqrt(0.3) * np.exp(0.9j)
up, dn = a_ * phi0.astype(complex), b_ * phi0.astype(complex)
kin = np.exp(-1j * k ** 2 / 2 * dt)
Q5_ov = []
for st in range(1, nst + 1):
    up = up * np.exp(1j * F_ * z * dt / 2); dn = dn * np.exp(-1j * F_ * z * dt / 2)
    up = np.fft.ifft(kin * np.fft.fft(up)); dn = np.fft.ifft(kin * np.fft.fft(dn))
    up = up * np.exp(1j * F_ * z * dt / 2); dn = dn * np.exp(-1j * F_ * z * dt / 2)
    if st % 200 == 0:
        Q5_ov.append((st * dt, abs(np.sum(up.conj() * dn) * dz) / (abs(a_) * abs(b_))))
pos = z > 0
p_up = float(np.sum(np.abs(up[pos]) ** 2 + np.abs(dn[pos]) ** 2) * dz)
# Bayes on the reading z > 0: posterior spin state
r_spin = np.array([[np.sum(np.abs(up[pos]) ** 2), np.sum(up[pos] * dn[pos].conj())],
                   [np.sum(dn[pos] * up[pos].conj()), np.sum(np.abs(dn[pos]) ** 2)]]) * dz
r_spin = r_spin / np.trace(r_spin)
mean_up = float(np.sum(z * np.abs(up) ** 2) * dz / abs(a_) ** 2)
norm_err = abs(float((np.sum(np.abs(up) ** 2) + np.sum(np.abs(dn) ** 2)) * dz) - 1)
''', globals())
for (tt, ov) in Q5_ov:
    print("  t = %4.1f   branch overlap |<dn|up>| = %.2e" % (tt, ov))
print("  <z> of the up branch at t = 12: %.4f (F t^2 / 2m = %.4f)" % (mean_up, 0.5 * 0.5 * 144))
ok("split-step packets (reversible, norm kept to %.0e): <z_up> = F t^2/2m within 1e-6"
   % norm_err, norm_err < 1e-10 and abs(mean_up - 36.0) < 1e-6)
ovs = [o for (_, o) in Q5_ov]
k_floor = next(i for i, o in enumerate(ovs) if o < 1e-12)
ok("branch overlap falls to machine precision (< 1e-12 from t = %.0f on): the spin record is now "
   "in position" % Q5_ov[k_floor][0],
   all(ovs[i + 1] < ovs[i] for i in range(k_floor)) and all(o < 1e-12 for o in ovs[k_floor:]))
ok("Bayes on the position reading z > 0: P = |a|^2 = 0.7 (Born) and posterior = |up><up| "
   "(Luders, bp2)", abs(p_up - 0.7) < 1e-9 and abs(r_spin[0, 0] - 1) < 1e-9 and abs(r_spin[0, 1]) < 1e-9)

print("\nOntic vs epistemic: the pointer states are ONTIC (selected by the world's position-")
print("  dependent couplings, whoever is watching), and so is a physical reading, one realised")
print("  readout; its interpretation and the Bayes update on it are EPISTEMIC (the knower's).")
print("  P2 stays an operational premise, illustrated in these models: for the potential couplings")
print("  modelled, position is the einselected pointer, and another observable is read as position")
print("  after a reversible (gamma = 0) coupling, as in Stern-Gerlach.")

print("\nAll checks passed.")
