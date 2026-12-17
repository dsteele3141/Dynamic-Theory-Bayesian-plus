#!/usr/bin/env sage
# bp13_decoherence_model - DT-Bayesian-plus: an explicit decoherence model with environment
#   entropy production (open item from Interps 4 and 26)
#
# Source (primary): routes chart (route 3, P = 0 with P the pressure); gamma = 0 reversible, gamma > 0
#   dissipative (Interps 2, 4, 26; the P -> gamma correction of 2026-12-17); bp2_luders_record (the
#   record as a minimal copy; Bayes on it = Luders); bp8 (FDT noise ties every gamma > 0 coupling
#   to a fluctuation); bp9 (deterministic window ln N / 2 lambda); bp12
#   (zero-point floor hbar w/2 coth(hbar w/2kT)); Paper A row 3 (kT KL).
# Context (standard): pure-dephasing (QND) models, spin bath (Zurek 1982; Cucchietti-Paz-Zurek
#   2005) and spin-boson (Breuer-Petruccione 2002, sec. 4.2); entropy production as mutual
#   information plus relative entropy (Esposito, Lindenberg & Van den Broeck, NJP 12, 013013,
#   2010); Caldeira-Leggett 1983 and Zurek's decoherence time; einselection / predictability
#   sieve (Zurek 1993, 2003); quantum Darwinism (Zurek 2009).
#
# Inputs:
#   context        - the above.
#   identification - the system-environment coupling (gamma > 0) is implemented by a unitary on the
#                    composite; tracing out the environment, the system's entropy rises and Sigma
#                    is the entropy produced in the coarse-grained (system, environment-marginal)
#                    description.
#   ansatz         - the environment begins in its Gibbs state at beta, uncorrelated with the system
#                    (factorised start) (SM Table S2); the coupling is QND (commutes with the
#                    pointer observable sigma_z): the pointer basis is GIVEN by the coupling here;
#                    why it is position is P2 (bp15-bp16). Gamma conventions: E5's drift uses
#                    d<p^2>/dt = -4 gamma <p^2> + 2D (a factor 2 relative to bp8/bp9).
#
# Results:
#   [E1] Exact dephasing: for H = sigma_z (x) sum g_k sigma_x^k (full 2^(N+1) Hamiltonian, N = 8),
#        populations are exactly conserved and the coherence is rho_01(0) prod cos(2 g_k t); the
#        system's entropy rises from 0 towards H(p), the bp2 record.
#   [E2] Pointer states write nothing: eigenstates of sigma_z stay pure for all t; a generic pure
#        state ends with entropy H(p_z); the sigma_x eigenstates produce the maximum ln 2.
#   [E3] Environment entropy production (thermal spin bath, ELB 2010): Sigma = Delta S_S +
#        beta Delta E_E = I(S:E) + D(rho_E || rho_E^eq) >= 0 exactly at every t (dimensionless,
#        from a factorised start with a Gibbs bath): I is the system-environment mutual
#        information, D the environment's relative entropy to equilibrium; both need gamma > 0.
#        Sigma is cumulative and need not grow.
#   [E4] FDT sets the rate (hbar = 1): for one bosonic mode the exact coherence factor is
#        exp(-(4 g^2/w^2)(1 - cos wt) coth(beta w/2)) -- the coth is bp12's FDT factor; it returns
#        to full contrast at 2 pi/w for every g;
#        ohmic high T gives Gamma = pi eta kT t (linear: rate ~ friction x temperature); at T = 0
#        Gamma = (eta/2) ln(1 + wc^2 t^2) still grows (zero-point floor decoheres).
#   [E5] Caldeira-Leggett: the same D = 2 m gamma kT that gives equipartition <p^2> = m kT
#        (FDT, Einstein relation) decays rho(x, x') at rate D (x - x')^2 / hbar^2; decoherence
#        outruns relaxation by (dx / lambda_th)^2 (print: 1e40 for a gram at 1 cm).
#   [E6] Irreversibility is a large-N limit for NON-RESONANT couplings (no nontrivial
#        sum_k eps_k g_k = 0 with eps_k in {-1, 0, 1}; randomly drawn couplings qualify with
#        probability 1): the long-time average of |r|^2 is 2^-N (slope -ln 2), so recoherence is
#        exponentially rare, like bp9's window and the fluctuation theorem. Equal couplings
#        (E7, E9b) are resonant: r = cos(2gt)^N recoheres periodically, and the period average
#        of |r|^2 is binomial(2N, N)/4^N ~ 1/sqrt(pi N) (231/1024 = 0.2256 for N = 6), a power
#        law (Codex v6).
#   [E7] Redundant records (quantum Darwinism): perfect copies already give orthogonal branches
#        after one copy, so I(S:F) = H(p) for every fragment f < N and 2 H(p) for f = N; partial copies plateau at H(p); Bayes on one
#        environment spin gives the Luders state (bp2). Every reader agrees on the outcome;
#        which outcome is written is not decided here.
#   [E8] Decoherence without a record (Codex v4): with one environment spin in its maximally
#        mixed state (H_E = 0, any beta) and H = g sigma_z (x) sigma_x, the system's coherence
#        falls as cos(2gt) and vanishes at gt = pi/4, where Sigma = I(S:E) = ln 2; yet the
#        environment's conditional states for the two readout values are identical at every t,
#        so no measurement on it says anything about the readout. With the environment pure
#        (as in E1, E7) the same coupling makes them distinguishable (trace distance |sin 2gt|).
#        A record of the readout needs distinguishable conditional environment states;
#        decoherence and entropy production alone do not supply one.
#   [E9] Shared and lasting records (Codex v5): readability by the whole environment is not
#        redundancy, and a record at one time need not persist. (a) Non-redundant: g_1 t = pi/4,
#        g_j t = pi/2 (j > 1): the whole environment distinguishes the readout (I(S:E) = 2 H(p)),
#        spin 1 alone holds all of it (2 H(p), as the state of system + spin 1 is pure), and the
#        other five hold nothing, so observers with disjoint
#        fragments cannot both read it. (b) Not lasting: E7's perfect copies (all g = 1) at
#        t = pi/4, with the coupling left on to t = pi/2, are undone: the conditional
#        environment states coincide and the system's contrast returns to 1. Observer
#        agreement needs redundant encoding (E7 at the copying time, cp27 M4); persistence needs
#        the copies to leave the interaction and be retained.

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    e = SR(e)
    for f in (lambda u: u.simplify_full(), lambda u: u.canonicalize_radical(),
              lambda u: u.simplify_full().canonicalize_radical()):
        try:
            if bool(f(e) == 0):
                return True
        except Exception:
            pass
    return False


print("=" * 70)
print("bp13_decoherence_model.sage  (DT-Bayesian-plus: explicit decoherence)")
print("=" * 70)

exec(r'''
import numpy as np
rng = np.random.default_rng(13)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

def op_on(m, k, n):
    """m acting on site k of n qubits."""
    out = np.array([[1.0 + 0j]])
    for j in range(n):
        out = np.kron(out, m if j == k else I2)
    return out

def evolve(H, t):
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * w * t)) @ V.conj().T

def ent(rho):
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    w = w[w > 1e-14]
    return float(-np.sum(w * np.log(w)))

def Hp(p):
    p = np.array([x for x in p if x > 1e-15])
    return float(-np.sum(p * np.log(p)))

def rdm(psi, dims, keep):
    """reduced density matrix of a pure state psi on subsystems keep."""
    n = len(dims)
    T = psi.reshape(dims)
    rest = [i for i in range(n) if i not in keep]
    T = np.transpose(T, keep + rest)
    dk = int(np.prod([dims[i] for i in keep]))
    M = T.reshape(dk, -1)
    return M @ M.conj().T

def ptrace(rho, dims, keep):
    n = len(dims)
    r = rho.reshape(dims + dims)
    for ax in sorted([i for i in range(n) if i not in keep], reverse=True):
        r = np.trace(r, axis1=ax, axis2=ax + r.ndim // 2)
    d = int(np.prod([dims[i] for i in keep]))
    return r.reshape(d, d)

def product_branch_state(a, b, g, t):
    """exact state for H = sz (x) sum g_k sx^k, env starting |0...0>: each sigma_z branch
    rotates every env spin by exp(-+ i g_k t sx)."""
    def env(sign):
        v = np.array([1.0 + 0j])
        for gk in g:
            v = np.kron(v, np.array([np.cos(gk * t), -1j * sign * np.sin(gk * t)]))
        return v
    return np.concatenate([a * env(+1), b * env(-1)])
''', globals())

# ---------------------------------------------------------------------------
print("\n[E1] Exact dephasing by a spin environment (full Hamiltonian, N = 8)")
exec(r'''
N1 = 8
g1 = rng.uniform(0.5, 1.5, N1)
n = N1 + 1
H1 = sum(g1[k] * op_on(sz, 0, n) @ op_on(sx, k + 1, n) for k in range(N1))
a, b = np.sqrt(0.7), np.sqrt(0.3) * np.exp(0.4j)
psi0 = np.zeros(2 ** n, dtype=complex)
psi0[0] = a
psi0[2 ** N1] = b
E1_pop, E1_coh, E1_prod = 0.0, 0.0, 0.0
E1_S = []
for t in np.linspace(0.0, 12.0, 25):
    psi = evolve(H1, t) @ psi0
    rS = rdm(psi, [2] * n, [0])
    E1_pop = max(E1_pop, abs(rS[0, 0].real - 0.7), abs(rS[1, 1].real - 0.3))
    r = np.prod(np.cos(2 * g1 * t))
    E1_coh = max(E1_coh, abs(rS[0, 1] - a * np.conj(b) * r))
    E1_prod = max(E1_prod, np.max(np.abs(psi - product_branch_state(a, b, g1, t))))
    E1_S.append((t, abs(r), ent(rS)))
E1_H = Hp([0.7, 0.3])
E1_late = [s for (t, rr, s) in E1_S if t >= 6]
''', globals())
for (t, rr, s) in E1_S[::4]:
    print("  t = %5.2f   |r| = %.4f   S_S = %.4f   (H(p) = %.4f)" % (t, rr, s, E1_H))
ok("populations rho_00, rho_11 exactly conserved (QND: [H_int, sigma_z] = 0); max dev %.1e" % E1_pop,
   E1_pop < 1e-12)
ok("coherence = rho_01(0) prod_k cos(2 g_k t) exactly; max dev %.1e" % E1_coh, E1_coh < 1e-12)
ok("full-Hamiltonian state = product-of-branches construction (used below for larger N)",
   E1_prod < 1e-12)
ok("S_S rises from 0 to within 2 percent of H(p) for t >= 6 (the bp2 record, now dynamical)",
   E1_S[0][2] < 1e-12 and min(E1_late) > 0.98 * E1_H)

# ---------------------------------------------------------------------------
print("\n[E2] Pointer states write nothing (predictability sieve)")
exec(r'''
g2 = rng.uniform(0.5, 1.5, 12)
tl = 40.0
def final_S(a, b):
    psi = product_branch_state(a, b, g2, tl)
    return ent(rdm(psi, [2, 2 ** 12], [0]))
E2_ptr = max(final_S(1.0, 0.0), final_S(0.0, 1.0))
E2_ptr_all = max(ent(rdm(product_branch_state(1.0, 0.0, g2, t), [2, 2 ** 12], [0]))
                 for t in np.linspace(0, 40, 17))
E2_dev, E2_rmin = 0.0, 0.0
r_late = abs(np.prod(np.cos(2 * g2 * tl)))
for _ in range(60):
    th, ph = np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi)
    a, b = np.cos(th / 2), np.sin(th / 2) * np.exp(1j * ph)
    S = final_S(a, b)
    E2_dev = max(E2_dev, abs(S - Hp([abs(a) ** 2, abs(b) ** 2])))
E2_x = final_S(1 / np.sqrt(2), 1 / np.sqrt(2))
''', globals())
print("  |r(t=40)| = %.1e; sigma_x eigenstate: S = %.6f vs ln 2 = %.6f" % (r_late, E2_x, float(log(2))))
ok("sigma_z eigenstates stay pure at all t (entropy produced %.1e): pointer states write no record"
   % E2_ptr_all, E2_ptr_all < 1e-10)
ok("60 random pure states end with S = H(p_z) (max dev %.1e, set by |r| = %.0e)" % (E2_dev, r_late),
   E2_dev < 1e-3)
ok("equal superpositions produce the maximum ln 2", abs(E2_x - float(log(2))) < 1e-3)

# ---------------------------------------------------------------------------
print("\n[E3] Environment entropy production: Sigma = I(S:E) + D(rho_E || rho_E^eq) >= 0")
exec(r'''
N3, beta = 4, 0.8
n = N3 + 1
w3 = rng.uniform(0.5, 1.5, N3)
g3 = rng.uniform(0.2, 0.5, N3)
HE = sum(0.5 * w3[k] * op_on(sz, k + 1, n) for k in range(N3))
HI = sum(g3[k] * op_on(sz, 0, n) @ op_on(sx, k + 1, n) for k in range(N3))
H3 = HE + HI
HE_only = sum(0.5 * w3[k] * op_on(sz, k, N3) for k in range(N3))
ev, EV = np.linalg.eigh(HE_only)
rhoEq = (EV * np.exp(-beta * ev)) @ EV.conj().T
lnZ = float(np.log(np.trace(rhoEq).real))
rhoEq = rhoEq / np.trace(rhoEq)
logEq = (EV * (-beta * ev - lnZ)) @ EV.conj().T
v = np.array([np.sqrt(0.6), np.sqrt(0.4)], dtype=complex)
rhoS0 = np.outer(v, v.conj())
rho0 = np.kron(rhoS0, rhoEq)
E0 = float(np.trace(rho0 @ HE).real)
SS0, SE0 = ent(rhoS0), ent(rhoEq)
E3_rows, E3_idmax, E3_min = [], 0.0, 1e9
for t in np.linspace(0.25, 30.0, 40):
    U = evolve(H3, t)
    rho = U @ rho0 @ U.conj().T
    rS = ptrace(rho, [2, 2 ** N3], [0])
    rE = ptrace(rho, [2, 2 ** N3], [1])
    SS, SE = ent(rS), ent(rE)
    Et = float(np.trace(rho @ HE).real)
    Sigma = (SS - SS0) + beta * (Et - E0)
    I = SS + SE - ent(rho)
    wE, VE = np.linalg.eigh((rE + rE.conj().T) / 2)
    wE = np.clip(wE, 1e-300, None)
    D = float(np.sum(wE * np.log(wE)) - np.trace(rE @ logEq).real)
    E3_idmax = max(E3_idmax, abs(Sigma - (I + D)))
    E3_min = min(E3_min, Sigma, I, D)
    E3_rows.append((t, SS, beta * (Et - E0), I, D, Sigma))
E3_Stot = abs(ent(rho) - (SS0 + SE0))
''', globals())
print("     t     dS_S   beta dE_E   I(S:E)   D(E||eq)   Sigma")
for row in E3_rows[::6]:
    print("  %5.2f  %7.4f  %8.4f  %8.4f  %8.4f  %8.4f" % row)
ok("total S+E entropy is constant (unitary at the fine-grained level); dev %.1e" % E3_Stot, E3_Stot < 1e-9)
ok("ELB identity Sigma = Delta S_S + beta Delta E_E = I(S:E) + D(rho_E||rho_E^eq) at every t "
   "(max dev %.1e)" % E3_idmax, E3_idmax < 1e-9)
ok("Sigma, I(S:E), D all >= 0: decoherence from a Gibbs start produces entropy (gamma > 0)",
   E3_min > -1e-10)

# ---------------------------------------------------------------------------
print("\n[E4] The rate is set by the FDT: coth(beta w / 2) and the ohmic limits")
exec(r'''
def mode_coherence(w, g, beta, t, nmax=90):
    a_ = np.diag(np.sqrt(np.arange(1, nmax)), 1).astype(complex)
    num = a_.conj().T @ a_
    X = a_ + a_.conj().T
    Hp_ = w * num + g * X
    Hm_ = w * num - g * X
    pth = np.exp(-beta * w * np.arange(nmax))
    rho = np.diag(pth / pth.sum()).astype(complex)
    return np.trace(evolve(Hp_, t) @ rho @ evolve(Hm_, -t))   # tr(U+ rho U-^dag)

E4_dev = 0.0
for (w, g, beta) in ((1.0, 0.3, 0.5), (1.0, 0.2, 3.0), (2.0, 0.5, 0.25)):
    for t in (0.7, 1.9, 3.1, 5.0):
        exact = abs(mode_coherence(w, g, beta, t))
        formula = np.exp(-(4 * g ** 2 / w ** 2) * (1 - np.cos(w * t)) / np.tanh(beta * w / 2))
        E4_dev = max(E4_dev, abs(exact - formula))
''', globals())
ok("one bosonic mode, Fock basis: |r| = exp(-(4g^2/w^2)(1 - cos wt) coth(beta w/2)) "
   "(max dev %.1e); coth = 2 nbar + 1 is bp12's FDT factor" % E4_dev, E4_dev < 1e-8)
w, t, b, eta, wc = var("w t b eta wc")
assume(t > 0)
assume(wc > 0)
u = var("u")
assume(u > 0)
# J = eta w, coth(b w/2) -> 2/(b w): Gamma = (2 eta / b) int_0^oo (1 - cos wt)/w^2 dw;
# substitute u = w t: = (2 eta t / b) K with K = int_0^oo (1 - cos u)/u^2 du; by parts
# (1 - cos u)/u^2 = d/du[-(1 - cos u)/u] + sin(u)/u, with vanishing boundary terms.
bnd = -(1 - cos(u)) / u
parts_ok = zero(diff(bnd, u) + sin(u) / u - (1 - cos(u)) / u ** 2)
lim0, limoo = limit(bnd, u=0, dir="+"), limit(bnd, u=oo)
K = integrate(sin(u) / u, u, 0, oo) + (limoo - lim0)
GammaHT_int = (2 * eta * t / b) * K
print("  K = int_0^oo (1 - cos u)/u^2 du = %s (by parts; boundary terms %s, %s);  Gamma(t) = %s"
      % (K, lim0, limoo, GammaHT_int))
ok("ohmic, high T: Gamma(t) = pi eta t / beta = pi eta kT t (rate = friction x temperature, FDT)",
   parts_ok and zero(GammaHT_int - pi * eta * t / b))
dev0 = 0.0
for (wcv, tv) in ((1.0, 0.5), (5.0, 2.0), (20.0, 3.0)):
    num_ = numerical_integral(lambda x: exp(-x / wcv) * (1 - cos(x * tv)) / x, 1e-12, oo)[0]
    dev0 = max(dev0, abs(num_ - 0.5 * log(1 + wcv ** 2 * tv ** 2)))
print("  numerical check of (1/2) ln(1 + wc^2 t^2) at three points: max dev %.1e" % dev0)
# exact: both sides vanish at t = 0 and have the same t-derivative,
# d/dt int e^(-w/wc)(1 - cos wt)/w dw = int e^(-w/wc) sin(wt) dw (a Laplace transform)
dGam = integrate(exp(-w / wc) * sin(w * t), w, 0, oo)
ok("ohmic, T = 0: Gamma(t)/eta = (1/2) ln(1 + wc^2 t^2) (exact, via d/dt = %s): the zero-point "
   "floor alone decoheres, without bound" % dGam,
   zero(dGam - diff(log(1 + wc ** 2 * t ** 2) / 2, t)) and dev0 < 1e-6)

# ---------------------------------------------------------------------------
print("\n[E5] Caldeira-Leggett: one D for equipartition and for decoherence")
p, v, gam, D, y, hb, m, kT = var("p v gam D y hb m kT")
assume(v > 0)
assume(hb > 0)
assume(y > 0)            # separation x - x' (the y < 0 case follows by evenness)
W = exp(-p ** 2 / (2 * v)) / sqrt(2 * pi * v)
LW = 2 * gam * diff(p * W, p) + D * diff(W, p, 2)                    # Wigner Fokker-Planck terms
dp2 = integrate(p ** 2 * LW, p, -oo, oo)
ok("d<p^2>/dt = -4 gam <p^2> + 2 D (Gaussian Wigner moment)", zero(dp2 - (-4 * gam * v + 2 * D)))
vstat = solve(dp2 == 0, v)[0].rhs()
ok("stationary <p^2> = D/(2 gam) = m kT iff D = 2 m gam kT (FDT / Einstein relation)",
   zero(vstat.subs({D: 2 * m * gam * kT}) - m * kT))
# rho(x + y/2, x - y/2) = int W cos(k p) dp with k = y/hbar (W even in p). By parts:
# W'' cos(kp) = d/dp[W' cos(kp) + k W sin(kp)] - k^2 W cos(kp), boundary terms -> 0.
k_ = y / hb
bt = diff(W, p) * cos(k_ * p) + k_ * W * sin(k_ * p)
by_parts = zero(diff(W, p, 2) * cos(k_ * p) - (diff(bt, p) - k_ ** 2 * W * cos(k_ * p)))
bt_zero = bool(limit(bt, p=oo) == 0) and bool(limit(bt, p=-oo) == 0)
ok("the D d^2/dp^2 term = -D (x - x')^2 / hbar^2 on rho(x, x'): off-diagonals decay at "
   "D dx^2 / hbar^2 (by parts, boundary terms vanish)", by_parts and bt_zero)
hbar_, kB = 1.054571817e-34, 1.380649e-23
for (lbl, mm, dx, T) in (("1 g at 1 cm, 300 K", 1e-3, 1e-2, 300.0),
                         ("dust 1e-14 kg at 1 um, 300 K", 1e-14, 1e-6, 300.0),
                         ("electron at 1 nm, 300 K", 9.109e-31, 1e-9, 300.0)):
    lam = hbar_ / sqrt(2 * mm * kB * T)
    print("  %-30s lambda_th = %.2e m;  tau_R / tau_D = (dx/lambda_th)^2 = %.1e"
          % (lbl, lam, (dx / lam) ** 2))

# ---------------------------------------------------------------------------
print("\n[E6] Irreversibility is a large-N limit: <|r|^2>_t = 2^-N for non-resonant couplings")
exec(r'''
E6 = []
ts = rng.uniform(0, 1e6, 400000)
for N in range(1, 11):
    g = rng.uniform(0.5, 1.5, N)
    r2 = np.ones_like(ts)
    for gk in g:
        r2 *= np.cos(2 * gk * ts) ** 2
    E6.append((N, float(r2.mean()), float(np.mean(np.sqrt(r2) > 0.5))))
Ns = np.array([e[0] for e in E6], dtype=float)
slope = float(np.polyfit(Ns, np.log([e[1] for e in E6]), 1)[0])
E6_rel = max(abs(e[1] * 2 ** e[0] - 1) for e in E6)
''', globals())
for (N, avg, frac) in E6:
    print("  N = %2d   <|r|^2> = %.3e   2^-N = %.3e   time with |r| > 1/2: %.2e" % (N, avg, 2.0 ** -N, frac))
ok("long-time average of |r|^2 = 2^-N within 10 percent for N = 1..10 (max rel dev %.3f)" % E6_rel,
   E6_rel < 0.10)
ok("log-slope %.4f = -ln 2 within 2 percent: recoherence exponentially rare in N for these non-resonant "
   "(randomly drawn) couplings (bp9 window)" % slope,
   abs(slope + float(log(2))) < 0.02 * float(log(2)))
# 2026-12-17 (Codex v6): equal couplings are resonant and recohere as a power law
tt6 = var("tt6")
eq_avg = [integrate(cos(2 * tt6) ** (2 * n), tt6, 0, pi / 2) / (pi / 2) for n in range(1, 11)]
exact_ok = all(zero(eq_avg[n - 1] - binomial(2 * n, n) / 4 ** n) for n in range(1, 11))
for n in (1, 2, 6, 10):
    print("  equal couplings, N = %2d: period average of |r|^2 = %s = %.4f;  1/sqrt(pi N) = %.4f;  2^-N = %.4f;"
          "  time with |r| > 1/2: %.3f" % (n, eq_avg[n - 1], float(eq_avg[n - 1]), 1 / sqrt(float(pi) * n),
          2.0 ** -n, float(2 / pi * arccos(2.0 ** (-1.0 / n)))))
ok("equal (resonant) couplings: the period average of |r|^2 = cos(2gt)^(2N) is binomial(2N, N)/4^N exactly "
   "(N = 1..10; 231/1024 at N = 6, against 2^-6 = 1/64), within 2 percent of 1/sqrt(pi N) at N = 10: a power "
   "law, so the exponential law needs non-resonant couplings",
   exact_ok and zero(eq_avg[5] - SR(231) / 1024) and abs(float(eq_avg[9]) * sqrt(float(pi) * 10) - 1) < 0.02)

# ---------------------------------------------------------------------------
print("\n[E7] Redundant records (quantum Darwinism)")
exec(r'''
def mi_fragments(psi, N):
    dims = [2] + [2] * N
    SS = ent(rdm(psi, dims, [0]))
    out = []
    for f in range(1, N + 1):
        F = list(range(1, f + 1))
        out.append(SS + ent(rdm(psi, dims, F)) - ent(rdm(psi, dims, [0] + F)))
    return out
a, b = np.sqrt(0.65), np.sqrt(0.35)
E7_H = Hp([0.65, 0.35])
N7 = 6
psi = product_branch_state(a, b, np.ones(N7), np.pi / 4)
E7_perf = mi_fragments(psi, N7)
N7b = 12
g7 = rng.uniform(0.5, 0.7, N7b)
psi_b = product_branch_state(a, b, g7, 1.0)
E7_part = mi_fragments(psi_b, N7b)
# Bayes on one environment spin of the perfect copy
e_plus = np.array([1, -1j]) / np.sqrt(2)
T = psi.reshape([2, 2] + [2] * (N7 - 1))
E7_post = []
for ek in (e_plus, e_plus.conj()):
    phi = np.tensordot(T, ek.conj(), axes=([1], [0]))       # project env spin 1 on its record state
    M = phi.reshape(2, -1)
    rS = M @ M.conj().T
    E7_post.append((float(np.trace(rS).real), rS / np.trace(rS)))
''', globals())
print("  perfect copies, N = 6:  I(S:F)/H(p) = " + " ".join("%.4f" % (x / E7_H) for x in E7_perf))
print("  partial copies, N = 12: I(S:F)/H(p) = " + " ".join("%.3f" % (x / E7_H) for x in E7_part))
ok("perfect copies: I(S:F) = H(p) for every fragment f < N, and 2 H(p) at f = N",
   max(abs(x - E7_H) for x in E7_perf[:-1]) < 1e-12 and abs(E7_perf[-1] - 2 * E7_H) < 1e-12)
ok("partial copies: the classical plateau I(S:F) = H(p) within 5 percent for 3 <= f <= 9",
   max(abs(x - E7_H) for x in E7_part[2:9]) < 0.05 * E7_H)
(p0, post0), (p1, post1) = E7_post
ok("Bayes on ONE environment spin gives the Luders states |0><0|, |1><1| with Born weights (bp2)",
   abs(p0 - 0.65) < 1e-12 and abs(p1 - 0.35) < 1e-12
   and np.allclose(post0, np.diag([1, 0])) and np.allclose(post1, np.diag([0, 1])))

# ---------------------------------------------------------------------------
print("\n[E8] Decoherence without a record: a mixed environment (Codex v4)")
exec(r'''
g8 = 1.0
H8 = g8 * np.kron(sz, sx)
plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
rhoS8 = np.outer(plus, plus.conj())
E8 = []
for t in np.linspace(0, np.pi / 4, 9):          # g t from 0 to pi/4
    U = evolve(H8, t)
    row = {}
    for label, rhoE in (("mixed", I2 / 2), ("pure", np.diag([1.0 + 0j, 0.0]))):
        rho = U @ np.kron(rhoS8, rhoE) @ U.conj().T
        rS = ptrace(rho, [2, 2], [0]); rE = ptrace(rho, [2, 2], [1])
        I = ent(rS) + ent(rE) - ent(rho)
        cond = []
        for z in (0, 1):
            Pz = np.zeros((2, 2), dtype=complex); Pz[z, z] = 1
            rz = U @ np.kron(Pz, rhoE) @ U.conj().T
            cond.append(ptrace(rz, [2, 2], [1]))
        tdist = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(cond[0] - cond[1]))))
        row[label] = (abs(rS[0, 1]), ent(rS), I, tdist)
    E8.append((t, row))
''', globals())
print("    g t    mixed: |rho01|  S_S=Sigma  I(S:E)  T(E|0,E|1)    pure: |rho01|  T(E|0,E|1)")
for (t, row) in E8[::2]:
    mx, pu = row["mixed"], row["pure"]
    print("  %5.3f        %.4f    %.4f   %.4f   %.1e          %.4f    %.4f" % (t, mx[0], mx[1], mx[2], mx[3], pu[0], pu[3]))
mx_end, pu_end = E8[-1][1]["mixed"], E8[-1][1]["pure"]
ok("mixed environment (H_E = 0): coherence %.1e at g t = pi/4, Sigma = S_S = I(S:E) = ln 2, yet the "
   "conditional environment states for the two readout values are identical at every t (max trace "
   "distance %.1e): full decoherence and entropy production with no record of the readout"
   % (mx_end[0], max(r["mixed"][3] for (_, r) in E8)),
   mx_end[0] < 1e-12 and abs(mx_end[1] - np.log(2)) < 1e-9 and abs(mx_end[2] - np.log(2)) < 1e-9
   and max(r["mixed"][3] for (_, r) in E8) < 1e-12)
ok("pure environment, same coupling: conditional states separate with trace distance |sin 2gt| (%.6f at "
   "g t = pi/4): a record of the readout needs distinguishable conditional environment states" % pu_end[3],
   max(abs(r["pure"][3] - abs(np.sin(2 * t))) for (t, r) in E8) < 1e-12 and abs(pu_end[3] - 1) < 1e-12)

# ---------------------------------------------------------------------------
print("\n[E9] Shared and lasting records (Codex v5)")
exec(r'''
a9, b9 = np.sqrt(0.65), np.sqrt(0.35)
H9 = Hp([0.65, 0.35])
N9 = 6
dims9 = [2] + [2] * N9
def mi_set(psi, F):
    return ent(rdm(psi, dims9, [0])) + ent(rdm(psi, dims9, F)) - ent(rdm(psi, dims9, [0] + F))
# (a) non-redundant: g1 t = pi/4, gj t = pi/2
g9 = np.array([1.0] + [2.0] * (N9 - 1))
psi_a = product_branch_state(a9, b9, g9, np.pi / 4)
I_all = mi_set(psi_a, list(range(1, N9 + 1)))
I_1 = mi_set(psi_a, [1])
I_rest = mi_set(psi_a, list(range(2, N9 + 1)))
coh_a = abs(rdm(psi_a, dims9, [0])[0, 1])
# (b) not lasting: E7's copies at pi/4, coupling left on to pi/2
psi_q = product_branch_state(a9, b9, np.ones(N9), np.pi / 4)
psi_h = product_branch_state(a9, b9, np.ones(N9), np.pi / 2)
half = 2 ** N9
ov_q = abs(np.vdot(psi_q[:half] / a9, psi_q[half:] / b9))
ov_h = abs(np.vdot(psi_h[:half] / a9, psi_h[half:] / b9))
coh_q = abs(rdm(psi_q, dims9, [0])[0, 1]); coh_h = abs(rdm(psi_h, dims9, [0])[0, 1])
I_h = mi_set(psi_h, list(range(1, N9 + 1)))
''', globals())
print("  (a) g1 t = pi/4, gj t = pi/2: |rho01| = %.1e; I(S:E)/H = %.4f, I(S:spin 1)/H = %.4f, I(S:spins 2-6) = %.1e"
      % (coh_a, I_all / H9, I_1 / H9, I_rest))
print("  (b) all g = 1: t = pi/4  |<E+|E->| = %.1e, |rho01| = %.1e;  t = pi/2  |<E+|E->| = %.6f, |rho01| = %.6f (ab = %.6f)"
      % (ov_q, coh_q, ov_h, coh_h, a9 * b9))
ok("readable is not redundant: the whole environment holds the readout (I = 2 H(p), contrast 0) and spin 1 "
   "alone holds all of it (2 H(p)), but spins 2-6 hold nothing (I = %.1e): observers with disjoint fragments cannot both "
   "read it; agreement needs redundant copies (E7, cp27 M4)" % I_rest,
   coh_a < 1e-12 and abs(I_all - 2 * H9) < 1e-12 and abs(I_1 - 2 * H9) < 1e-12 and I_rest < 1e-12)
ok("a record need not last: E7's perfect copies at t = pi/4 (overlap 0) are undone at t = pi/2 with the "
   "coupling left on (overlap 1, contrast back to ab, I(S:E) = 0): persistence needs the copies to leave "
   "the interaction and be retained",
   ov_q < 1e-12 and abs(ov_h - 1) < 1e-12 and abs(coh_h - a9 * b9) < 1e-12 and abs(I_h) < 1e-10)

print("\nAll checks passed.")
