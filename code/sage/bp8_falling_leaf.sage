#!/usr/bin/env sage
# bp8_falling_leaf - DT-Bayesian-plus, classical sector (Interp 25): a falling leaf's landing point is
#   a probability distribution; clockwork is the low-chaos limit
#
# Source (primary): Interp 25 (classical determinism as the high-probability limit), Interp 28 (the
#   knower as a filter); routes chart (route 3, P = 0 with P the pressure); gamma = 0 conservative,
#   gamma > 0 dissipative (the P -> gamma correction of 2026-12-17);
#   Paper A row 3 (kT KL); bp3 (Kalman).
# Context (standard): Andersen, Pesavento & Wang, JFM 541, 65 (2005) (quasi-steady ODE model of
#   fluttering/tumbling plates, eqs 6.1-6.7, table 4); Field et al., Nature 388, 252 (1997) (chaotic
#   falling disks); Kirchhoff/Lamb (ideal-fluid body dynamics); Callen & Welton 1951 and Kubo 1966
#   (fluctuation-dissipation); Lorenz 1969 and Palmer et al. 2014 (finite predictability); Evensen
#   1994 (ensemble Kalman filter).
#
# Inputs:
#   context        - the above.
#   identification - gamma = 0 <=> conservative (Kirchhoff + lift do no work); gamma > 0 <=>
#                    dissipative drag and torque (entropy written into the wake); thermal noise
#                    amplitude from the fluctuation-dissipation theorem (D = 2 gamma kT / M^2).
#   ansatz         - the APW quasi-steady force model (C_T = 1.0, C_R = 1.0, C_D(0) = 0.15,
#                    C_D(pi/2) = 2.0, l_tau = 0; elliptical plate, thickness ratio 1/6), the APW
#                    "apparently chaotic" experimental case (density ratio 2.7: aluminium in water);
#                    the leaf is represented by a plate with the same dimensionless inertia.
#   ansatz         - the thermal noise scale kT / (W l) = 4e-17 for a 0.2 g, 5 cm leaf in air at
#                    300 K (W = buoyancy-corrected weight); F4's noise model: force noise set by the
#                    local drag, with a small offset (1e-3) in the angular coefficient that is absent
#                    from the angular drag (a chosen thermal-scale noise model, not a consequence of
#                    F1 alone); drop height 100 widths (5 m); camera noise 0.02 widths (SM Table S2).
#
# Results:
#   [F1] FDT / coupling gamma: an Ornstein-Uhlenbeck velocity with damping gamma needs noise
#        D = 2 gamma kT/M^2 to reach equipartition <v^2> = kT/M; at fixed T > 0, D = 0 iff gamma = 0.
#        Uncoupled motion may be noiseless; any gamma > 0 motion carries irreducible thermal noise.
#        The noise intensity grows with the drag; the stationary variance stays kT/M.
#   [F2] energy budget of the plate (symbolic): Kirchhoff + circulation (lift) terms do no work (the
#        conservative skeleton conserves energy exactly); drag and dissipative torque remove energy
#        at a rate >= 0 (gamma > 0).
#   [F3] Lyapunov exponents: chaotic case lambda > 0.1 (two initial conditions); periodic fluttering
#        (density 5) and tumbling (density 2) lambda ~ 0 (clockwork controls).
#   [F4] Thermal-scale noise ensembles (100 drops each; the chosen noise model above): chaotic
#        landing standard deviation ~ 12 widths; periodic controls
#        < 1e-5 widths; a 10^6-fold cut in kT shrinks the chaotic spread by < 2x but the periodic
#        spreads by ~1000x: precision buys almost nothing in the chaotic regime (finite horizon).
#   [F5] ensemble Kalman filter (approximate) tracking the leaf: deterministic steps from a release
#        known to 1e-3, noisy camera readings of position and angle (0.02), separately from F4's
#        thermal kicks; the landing forecast narrows as the leaf descends, but stays wide until the
#        last few widths of the fall. One descent: a consistency check, not a coverage test.

from sage.all import *
import numpy as np
import time


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


print("=" * 70)
print("bp8_falling_leaf.sage  (DT-Bayesian-plus, classical sector, Interp 25)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[F1] Fluctuation-dissipation: the coupling gamma forces noise")
gam, M, kT, D, s2 = var("gam M kT D s2", domain="positive")
# Ornstein-Uhlenbeck dv = -(gam/M) v dt + sqrt(D) dW:  d<v^2>/dt = -2 (gam/M) <v^2> + D
s2_star = solve(-2 * (gam / M) * s2 + D == 0, s2)[0].rhs()
ok("stationary <v^2> = D M / (2 gam)", bool((s2_star - D * M / (2 * gam)).simplify_full() == 0))
D_fdt = solve(s2_star == kT / M, D)[0].rhs()
ok("equipartition <v^2> = kT/M forces D = 2 gam kT / M^2 (Einstein relation)",
   bool((D_fdt - 2 * gam * kT / M ** 2).simplify_full() == 0))
gg = var("gg", domain="real")
ok("at fixed T > 0, D(gamma) = 0 iff gamma = 0: uncoupled motion may be noiseless, gamma > 0 motion cannot",
   solve(2 * gg * kT / M ** 2 == 0, gg) == [gg == 0])

# ---------------------------------------------------------------------------
print("\n[F2] Energy budget of the falling plate (APW eqs 6.1-6.7)")
u, v, w, th = var("u v w th", domain="real")
m, m11, m22, I_, Ia, W, CR, CT, CD0, CD90, lt = var("m m11 m22 I_ Ia W CR CT CD0 CD90 lt", domain="positive")
Vs = sqrt(u ** 2 + v ** 2)
GT = -CT * u * v / Vs
G = GT + CR * w / 2
fac = (CD0 * u ** 2 + CD90 * v ** 2) / (2 * Vs)
du = ((m + m22) * v * w - G * v - W * sin(th) - fac * u) / (m + m11)
dv = (-(m + m11) * u * w + G * u - W * cos(th) - fac * v) / (m + m22)
dw = ((m11 - m22) * u * v + lt * GT * Vs - CD90 / 64 * abs(w) * w) / (I_ + Ia)
dy = u * sin(th) + v * cos(th)
dE = (m + m11) * u * du + (m + m22) * v * dv + (I_ + Ia) * w * dw + W * dy
ok("dE/dt = -(drag power) - (torque power) + l_tau Gamma_T |V| w exactly",
   bool((dE - (-fac * Vs ** 2 - CD90 / 64 * abs(w) * w ** 2 + lt * GT * Vs * w)).simplify_full() == 0))
ok("conservative skeleton (Kirchhoff + lift, no drag, l_tau = 0) conserves energy: dE/dt = 0",
   bool(dE.subs({CD0: 0, CD90: 0, lt: 0}).simplify_full() == 0))
ok("dissipation >= 0: drag power = (CD0 u^2 + CD90 v^2)|V|/2, torque power = CD90 |w| w^2 / 64",
   bool(((fac * Vs ** 2) - (CD0 * u ** 2 + CD90 * v ** 2) * Vs / 2).simplify_full() == 0))
print("  => the leaf's gamma > 0 part is its drag: every fall writes entropy into the wake, and by [F1]")
print("     that coupling also kicks the leaf with thermal noise.")

# ---------------------------------------------------------------------------
# Numeric kernel ([F3]-[F5]) runs as plain Python: Sage's preparsed literals slow numpy loops ~7x.
exec(r'''
CT_, CR_, CD0_, CD90_, LT_ = 1.0, 1.0, 0.15, 2.0, 0.0


def params(rs, be=1.0 / 6):
    l, hh = 1.0, be
    mm = rs * np.pi * l * hh / 4
    return dict(m=mm, m11=np.pi * hh * hh / 4, m22=np.pi * l * l / 4,
                I=mm * (l * l + hh * hh) / 16, Ia=np.pi * (l * l - hh * hh) ** 2 / 128,
                W=(rs - 1) * np.pi * l * hh / 4)


def rhs(S, p):
    uu, vv, ww, tt = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
    V = np.sqrt(uu * uu + vv * vv) + 1e-12
    gt = -CT_ * uu * vv / V
    g_ = gt + 0.5 * CR_ * ww
    f_ = 0.5 * (CD0_ * uu * uu + CD90_ * vv * vv) / V
    a = ((p["m"] + p["m22"]) * vv * ww - g_ * vv - p["W"] * np.sin(tt) - f_ * uu) / (p["m"] + p["m11"])
    b = (-(p["m"] + p["m11"]) * uu * ww + g_ * uu - p["W"] * np.cos(tt) - f_ * vv) / (p["m"] + p["m22"])
    c = ((p["m11"] - p["m22"]) * uu * vv + LT_ * gt * V - CD90_ / 64 * np.abs(ww) * ww) / (p["I"] + p["Ia"])
    return np.stack([a, b, c, ww, uu * np.cos(tt) - vv * np.sin(tt), uu * np.sin(tt) + vv * np.cos(tt)], -1)


def step(S, p, h):
    k1 = rhs(S, p); k2 = rhs(S + h / 2 * k1, p); k3 = rhs(S + h / 2 * k2, p); k4 = rhs(S + h * k3, p)
    return S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


HSTEP = 0.005
S_REL = np.array([0.5, 0.0, 0.0, 0.5, 0.0, 0.0])     # Lyapunov start
S_DROP = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0])    # released from rest, tilted 0.5 rad

# ---------------------------------------------------------------------------
print("\n[F3] Lyapunov exponents (Benettin renormalisation, T = 600 after a transient of 100)")


def lyap(p, S0, T=600.0, d0=1e-8):
    S = np.array(S0, float)
    for _ in range(int(100 / HSTEP)):
        S = step(S, p, HSTEP)
    S2 = S.copy(); S2[3] += d0
    tot = 0.0; nr = 0
    for k in range(int(T / HSTEP)):
        S = step(S, p, HSTEP); S2 = step(S2, p, HSTEP)
        if k % 200 == 199:
            dd = np.linalg.norm((S2 - S)[:4]); tot += np.log(dd / d0); nr += 1
            S2[:4] = S[:4] + (S2 - S)[:4] * d0 / dd; S2[4:] = S[4:]
    return tot / (nr * 200 * HSTEP)


lam_a = lyap(params(2.7), S_REL)
lam_b = lyap(params(2.7), [0.0, 0.3, 0.2, 1.0, 0, 0])
lam_f = lyap(params(5.0), S_REL)
lam_t = lyap(params(2.0), S_REL)
print("  density 2.7 (chaotic): lambda = %.3f, %.3f;  density 5 (flutter) %.4f;  density 2 (tumble) %.4f"
      % (lam_a, lam_b, lam_f, lam_t))
ok("chaotic case: lambda > 0.1 from two initial conditions (e-folding < 10 time units)",
   lam_a > 0.1 and lam_b > 0.1)
ok("periodic flutter and tumbling: |lambda| < 0.01 (clockwork controls)", abs(lam_f) < 0.01 and abs(lam_t) < 0.01)

# ---------------------------------------------------------------------------
print("\n[F4] Thermal (FDT) noise ensembles: where does the leaf land?")
THETA_T = 4e-17     # kT / (W l): 0.2 g, 5 cm leaf, 300 K


def noisy_drop(p, n, thetaT, H=100.0, seed=1):
    n, seed = int(n), int(seed)
    rng = np.random.default_rng(seed)
    S = np.tile(S_DROP, (n, 1)); land = np.full(n, np.nan); tl = np.full(n, np.nan)
    kTn = thetaT * p["W"]; t = 0.0
    while np.isnan(land).any() and t < 5000:
        Sn = step(S, p, HSTEP); t += HSTEP
        V = np.sqrt(S[:, 0] ** 2 + S[:, 1] ** 2) + 1e-12
        gu = 0.5 * (CD0_ * S[:, 0] ** 2 + CD90_ * S[:, 1] ** 2) / V
        gw = CD90_ / 64 * np.abs(S[:, 2]) + 1e-3
        for i, g_, MM in ((0, gu, p["m"] + p["m11"]), (1, gu, p["m"] + p["m22"]), (2, gw, p["I"] + p["Ia"])):
            Sn[:, i] += np.sqrt(2 * g_ * kTn * HSTEP) / MM * rng.standard_normal(n)     # FDT, [F1]
        c = np.isnan(land) & (Sn[:, 5] <= -H)
        f = (S[c, 5] + H) / (S[c, 5] - Sn[c, 5])
        land[c] = S[c, 4] + f * (Sn[c, 4] - S[c, 4]); tl[c] = t
        S = Sn
    return land, tl


res = {}
for rs in (2.7, 5.0, 2.0):
    for thT in (THETA_T, THETA_T * 1e-6):
        land, tl = noisy_drop(params(rs), 100, thT)
        res[(rs, thT)] = np.std(land)
        print("  density %.1f, kT/(W l) = %.0e: landing x mean %8.3f, std %.3e widths, fall time %.0f"
              % (rs, thT, np.mean(land), np.std(land), np.mean(tl)))
ok("chaotic leaf: thermal noise alone spreads the landing point over > 5 widths (macroscopic)",
   res[(2.7, THETA_T)] > 5)
ok("clockwork controls: spread < 1e-5 widths", res[(5.0, THETA_T)] < 1e-5 and res[(2.0, THETA_T)] < 1e-5)
r_ch = res[(2.7, THETA_T)] / res[(2.7, THETA_T * 1e-6)]
r_pf = res[(5.0, THETA_T)] / res[(5.0, THETA_T * 1e-6)]
ok("10^6-fold cut in kT: chaotic spread shrinks by %.2fx (< 2), periodic by %.0fx (500-2000)" % (r_ch, r_pf),
   r_ch < 2 and 500 < r_pf < 2000)

# ---------------------------------------------------------------------------
print("\n[F5] The knower as a filter: ensemble Kalman tracking of the falling leaf")
P27 = params(2.7)
HDROP = 100.0


def to_ground(S):
    S = S.copy(); land = np.full(len(S), np.nan)
    while np.isnan(land).any():
        Sn = step(S, P27, HSTEP)
        c = np.isnan(land) & (Sn[:, 5] <= -HDROP)
        f = (S[c, 5] + HDROP) / (S[c, 5] - Sn[c, 5])
        land[c] = S[c, 4] + f * (Sn[c, 4] - S[c, 4])
        S = Sn
    return land


rng = np.random.default_rng(int(7))
truth = S_DROP.copy()
x_true = to_ground(truth[None, :])[0]
NE, SIG, DTOBS, HOBS = int(200), 0.02, 0.2, [4, 5, 3]      # members, camera noise, obs interval, observe (x, y, theta)
ens = S_DROP + rng.normal(0, 1e-3, (NE, int(6))) * np.array([1, 1, 1, 1, 0, 0])   # release seen to 1e-3
checks = [0.0, -50.0, -80.0, -90.0, -95.0, -98.0]
rows = []
while truth[5] > -HDROP:
    if checks and truth[5] <= checks[0]:
        la = to_ground(ens)
        rows.append((checks.pop(0), float(np.std(la)), float(abs(np.mean(la) - x_true))))
        print("  height %6.1f: landing forecast std %7.3f widths, |mean - truth| %7.3f (%.1f sigma)"
              % (rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][2] / rows[-1][1]))
    for _ in range(int(DTOBS / HSTEP)):
        truth = step(truth, P27, HSTEP); ens = step(ens, P27, HSTEP)
    if truth[5] <= -HDROP:
        break
    yobs = truth[HOBS] + rng.normal(0, SIG, int(3))
    A = 1.01 * (ens - ens.mean(0)); ens = ens.mean(0) + A                       # inflation
    HX = ens[:, HOBS]; HA = HX - HX.mean(0)
    K = (A.T @ HA / (NE - 1)) @ np.linalg.inv(HA.T @ HA / (NE - 1) + SIG ** 2 * np.eye(int(3)))
    ens = ens + (yobs + rng.normal(0, SIG, (NE, int(3))) - HX) @ K.T                 # perturbed-obs EnKF
print("  true landing point x = %.3f widths" % x_true)
sds = [r[1] for r in rows]
ok("at release (1e-3 knowledge of the start) the landing forecast spans > 5 widths", sds[0] > 5)
ok("the forecast narrows monotonically as the leaf descends (Bayesian updating on each frame)",
   all(sds[i + 1] < sds[i] for i in range(len(sds) - 1)))
ok("80% of the way down it is still > 1 width wide (finite horizon)", rows[2][1] > 1)
ok("2 widths above the ground it has collapsed to < 0.05 widths around the truth",
   rows[-1][1] < 0.05 and rows[-1][2] < 0.05)
ok("in this one descent |mean - truth| < 3 sigma at every checkpoint (not a coverage test)", all(r[2] < 3 * r[1] for r in rows))
print("  => the landing point is a posterior that sharpens only as the event approaches: point")
print("     prediction is a limit reached when the remaining time is short against 1/lambda.")

''', globals())

print("\nAll checks passed.")
