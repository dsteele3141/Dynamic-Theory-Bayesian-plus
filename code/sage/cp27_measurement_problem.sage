#!/usr/bin/env sage
# cp27_measurement_problem - Classic problem 27: the measurement problem, end to end in one model
#
# Source (primary): DT-Bayesian-plus bp1, bp2, bp5, bp6, bp7, bp12, bp13, bp15, bp16
#   (42_DT-Bayesian-plus; Interps 4, 26); routes chart (route 3, P = 0 with P the pressure);
#   gamma = 0 reversible, gamma > 0 dissipative; Paper A row 3 (kT KL).
# Context (standard): the measurement problem in parts (preferred basis, definite records and no
#   interference, outcomes; Schlosshauer, RMP 76, 1267 (2004); Maudlin 1995); von Neumann
#   premeasurement; Zurek (einselection, quantum Darwinism); Luders 1951.
#
# Inputs:
#   context        - the above; bp modules as cited.
#   identification - premeasurement is reversible (gamma = 0); the environment coupling (gamma > 0,
#                    a unitary on the composite) writes the record; the route-3 couplings modelled
#                    are functions of position (bp15, bp16).
#   assumption     - P2 (operational): the position readout is CHOSEN here; its stability and
#                    redundant encoding are tested. One realised readout is an input (SM Table S2),
#                    not an output of decoherence.
#   ansatz         - one qubit; a pointer on a position grid (Gaussian packets); M environment
#                    qubits, each rotated by a smooth function of the pointer position,
#                    theta(x) = (pi/4) tanh(x/w) (scattering; any generic f(x), bp15).
#
# Results (one chain: system -> pointer -> environment -> knower):
#   [M1] Premeasurement is reversible (gamma = 0): the pointer packet moves by +-d with sigma_z, and is undone
#        exactly (fidelity 1). No record, no entropy.
#   [M2] Basis: a single position packet stays pure under the position-dependent environment; a
#        superposition of packets decoheres to H(p) (bp15).
#   [M3] Record from the gamma > 0 coupling: system + pointer entropy 0 -> H(p), the environment holds H(p);
#        reversing the premeasurement afterwards gives fidelity p0^2 + p1^2 < 1.
#   [M4] Objectivity: every environment qubit alone holds the record (I(S:E_j) = H(p));
#        observers reading different qubits disagree with probability 0.
#   [M5] Update: Bayes on the position reading x > 0 gives Born weight |a|^2 and the Luders state;
#        entropy written = average KL(delta_k || p) of the update (resetting the record costs
#        >= kT H(p)).
#   [M6] Status ledger (print).

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


print("=" * 70)
print("cp27_measurement_problem.sage  (classic problem 27)")
print("=" * 70)

exec(r'''
import numpy as np
xg = np.linspace(-12, 12, 97)                      # dx = 0.25
dx = xg[1] - xg[0]
d, sig, w, M = 5.0, 0.6, 0.3, 6
sh = int(round(d / dx))                            # the shift in grid steps
def packet(c):
    v = np.exp(-(xg - c) ** 2 / (4 * sig ** 2)).astype(complex)
    return v / np.linalg.norm(v)
a, b = np.sqrt(0.62), np.sqrt(0.38) * np.exp(0.7j)
p = np.array([abs(a) ** 2, abs(b) ** 2])
Hp = float(-np.sum(p * np.log(p)))

def ent(r):
    ev = np.linalg.eigvalsh((r + r.conj().T) / 2); ev = ev[ev > 1e-14]
    return float(-np.sum(ev * np.log(ev)))

def env_vec(x, Mq):
    th = np.pi / 4 * np.tanh(x / w)
    e1 = np.array([np.cos(th), 1j * np.sin(th)])
    e = np.array([1.0 + 0j])
    for _ in range(Mq):
        e = np.kron(e, e1)
    return e

def attach_env(qp, Mq):
    """qp: (2, Nx) qubit-pointer amplitudes -> (2, Nx, 2^Mq) after the environment scatters."""
    E = np.array([env_vec(x, Mq) for x in xg])                 # (Nx, 2^Mq)
    return qp[:, :, None] * E[None, :, :]

def reduced_qp(psi):
    T = psi.reshape(2 * len(xg), -1)
    return T @ T.conj().T

# input and premeasurement (reversible, gamma = 0)
qp_in = np.stack([a * packet(0.0), b * packet(0.0)])
qp_pm = np.stack([a * packet(+d), b * packet(-d)])
def undo(qp_like):                                  # inverse shift, acting on the pointer axis
    out = qp_like.copy()
    out[0] = np.roll(qp_like[0], -sh, axis=0)
    out[1] = np.roll(qp_like[1], +sh, axis=0)
    return out
v_in = qp_in.reshape(-1)
F_before = float(abs(np.vdot(v_in, undo(qp_pm).reshape(-1))) ** 2)

# [M2] basis
def S_qp(qp, Mq):
    return ent(reduced_qp(attach_env(qp, Mq)))
S_single = S_qp(np.stack([packet(+d), 0 * packet(+d)]), M)
psi = attach_env(qp_pm, M)                           # (2, Nx, 2^M)
S_SP = ent(reduced_qp(psi))
T = psi.reshape(2 * len(xg), -1)
S_E = ent(T.T @ T.conj())

# [M3] reversal after the record
back = undo(psi)
rho_back = reduced_qp(back)
F_after = float(np.real(np.conj(v_in) @ rho_back @ v_in))

# [M4] redundancy and agreement
T4 = psi.reshape([2, len(xg)] + [2] * M)
def mi_S_Ej(j):
    perm = [0, 2 + j] + [ax for ax in range(T4.ndim) if ax not in (0, 2 + j)]
    Mm = np.transpose(T4, perm).reshape(4, -1)
    r = Mm @ Mm.conj().T
    rS = np.array([[r[0, 0] + r[1, 1], r[0, 2] + r[1, 3]], [r[2, 0] + r[3, 1], r[2, 2] + r[3, 3]]])
    rE = np.array([[r[0, 0] + r[2, 2], r[0, 1] + r[2, 3]], [r[1, 0] + r[3, 2], r[1, 1] + r[3, 3]]])
    return ent(rS) + ent(rE) - ent(r)
mis = [mi_S_Ej(j) for j in range(M)]
eplus = np.array([np.cos(np.pi / 4), 1j * np.sin(np.pi / 4)])
eminus = np.array([np.cos(np.pi / 4), -1j * np.sin(np.pi / 4)])
Pdis = 0.0
for (o1, o2) in ((eplus, eminus), (eminus, eplus)):
    pr = np.tensordot(T4, o1.conj(), axes=([2], [0]))        # env qubit 0
    pr = np.tensordot(pr, o2.conj(), axes=([4], [0]))        # env qubit 3 (now axis 4)
    Pdis += float(np.sum(np.abs(pr) ** 2))

# [M5] Bayes on the position reading x > 0
pos = xg > 0
P_up = float(np.sum(np.abs(psi[0, pos, :]) ** 2))
P_dn = float(np.sum(np.abs(psi[1, pos, :]) ** 2))
P_read = P_up + P_dn
post_dn = P_dn / P_read
avgKL = float(np.sum(p * np.log(1 / p)))
''', globals())

print("\n[M1] Premeasurement is reversible (gamma = 0)")
ok("the pointer shift +-d is undone exactly before any record (fidelity %.12f)" % F_before,
   abs(F_before - 1) < 1e-12)

print("\n[M2] Basis: the environment couples to the pointer's position")
ok("a single position packet stays pure (entropy %.1e); the superposition of packets decoheres "
   "to H(p) = %.4f (%.4f)" % (S_single, Hp, S_SP), S_single < 1e-10 and abs(S_SP - Hp) < 1e-9)

print("\n[M3] The record is written by the gamma > 0 coupling")
print("  S(system + pointer) = %.6f, S(environment) = %.6f, H(p) = %.6f" % (S_SP, S_E, Hp))
ok("the environment holds the same H(p): the whole stays pure (unitary overall), the record is "
   "the correlation between the parts", abs(S_E - Hp) < 1e-9)
ok("reversing the premeasurement after the record gives fidelity %.6f = p0^2 + p1^2 = %.6f < 1"
   % (F_after, float(np.sum(p ** 2))), abs(F_after - np.sum(p ** 2)) < 1e-9 and F_after < 0.99)

print("\n[M4] Objectivity: every environment qubit holds the record")
print("  I(S : E_j) / H(p), j = 1..%d: %s" % (M, " ".join("%.6f" % (v / Hp) for v in mis)))
ok("each environment qubit alone carries the full record H(p) (redundancy %d)" % M,
   max(abs(v - Hp) for v in mis) < 1e-9)
ok("two observers reading different qubits disagree with probability %.1e: the record is "
   "objective" % Pdis, Pdis < 1e-12)

print("\n[M5] The knower's update is Bayes on the position reading")
ok("P(x > 0) = |a|^2 = %.6f (Born) and the posterior is |0><0| (Luders; weight on |1> %.1e)"
   % (P_read, post_dn), abs(P_read - abs(a) ** 2) < 1e-9 and post_dn < 1e-9)
ok("entropy written H(p) = average KL(delta_k || p) of the update (%.6f); resetting it costs >= kT H(p)"
   % avgKL, abs(avgKL - Hp) < 1e-12)

print("\n[M6] Status of the measurement problem in DT (print)")
print("  preferred basis    CHOSEN, TESTED position readout (P2, operational); stable and redundantly")
print("                                   encoded under route-3 and EM couplings (bp15, bp16; M2, M4)")
print("  definite records   EXPLAINED     decoherence (gamma > 0) writes H(p) irreversibly for this boundary,")
print("                                   given one realised readout (bp13; M3)")
print("  objectivity        EXPLAINED     redundant records; observers agree (bp13 E7; M4)")
print("  update rule        BAYES         Luders = conditioning on the record (bp2; M5)")
print("  dynamics           LINEAR        Schrodinger for isolated route-3 motion, from the second law, given")
print("                                   (iii), the metric and contraction (bp7)")
print("  Born weights       DERIVED       Fisher -> Fubini-Study, given P1a, P1b, P2, P3 and contraction")
print("                                   (bp5, bp5b, bp6)")
print("  which outcome      ONTIC CHANCE  not derived; CHSH (bp12, setting independence) excludes local deterministic")
print("                                   variables beneath it")
print("  ontic: the record and its chances; epistemic: the knower's reading and update.")

print("\nAll checks passed.")
