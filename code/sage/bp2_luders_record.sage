#!/usr/bin/env sage
# bp2_luders_record - DT-Bayesian-plus stage S2: the Luders rule as Bayesian conditioning on a
#   P != 0 entropy record
#
# Source (primary): routes chart (P = 0 reversible, P != 0 entropy-producing; Interps 2, 4);
#   Interp 26 (two levels: the record is ontic, the update is epistemic); Paper A row 3 (kT KL);
#   cp6_landauer_demon (Landauer, Sagawa-Ueda); bp3_belavkin_kalman (continuous measurement);
#   bp5/bp5b/bp6 (Born rule from geometry).
# Context (standard): von Neumann premeasurement; Luders 1951 (state change P rho P / Tr(P rho),
#   which keeps coherence inside a degenerate eigenspace, unlike von Neumann's rule); decoherence
#   by environmental copying (Zurek); quantum mutual information; weak measurement as a martingale
#   (Jacobs-Steck 2006).
#
# Inputs:
#   context        - the above.
#   identification - P = 0 <=> reversible (unitary) coupling; P != 0 <=> entropy produced in the
#                    system + pointer (the record); Paper A's kT KL.
#   assumption     - the record is read out as a classical outcome (the dephased pointer is a
#                    classical simplex, where ordinary Bayes applies).
#
# Results:
#   [L1] Premeasurement is P = 0: U = P0 (x) I + P1 (x) X is unitary and leaves the entropy of
#        system + pointer unchanged.
#   [L2] The record is P != 0: the environment's copy of the pointer dephases it; the entropy of
#        system + pointer rises from 0 to H(p) (pure input); the environment holds H(p).
#   [L3] Bayes on the record = Luders: conditioning the dephased system + pointer on reading k
#        gives P_k rho P_k / Tr(P_k rho) for random mixed rho, with probability Tr(P_k rho); the
#        coherence inside the degenerate block survives (von Neumann's rule would remove it).
#   [L4] Irreversibility: before the record U^dag restores the input exactly (fidelity 1); after
#        it the fidelity is p0^2 + p1^2 < 1 -- the record cannot be undone at P = 0.
#   [L5] Books balance: entropy written = mutual information I(S:pointer) = H(p) = average KL of
#        the Bayesian update of the record; erasing the record costs >= kT H(p) (Landauer).
#   [L6] Continuous route (bp3): weak Kraus updates make <sigma_z> a martingale, so trajectories
#        end at |0> with probability (1 + z0)/2 = Tr(P0 rho): Luders + Born from filtering.

from sage.all import *
import numpy as np


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    return bool(SR(e).simplify_full() == 0)


print("=" * 70)
print("bp2_luders_record.sage  (DT-Bayesian-plus, stage S2)")
print("=" * 70)

rng = np.random.default_rng(int(2))
I2, I3 = np.eye(2), np.eye(3)
X = np.array([[0, 1], [1, 0]], dtype=complex)
k0 = np.array([[1, 0], [0, 0]], dtype=complex)
k1 = np.array([[0, 0], [0, 1]], dtype=complex)
P0 = np.diag([1, 0, 0]).astype(complex)
P1 = np.diag([0, 1, 1]).astype(complex)              # degenerate outcome


def kron(*ms):
    out = np.array([[1.0 + 0j]])
    for m_ in ms:
        out = np.kron(out, m_)
    return out


def vn(rho):
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    w = w[w > 1e-14]
    return float(-np.sum(w * np.log(w)))


def ptrace(rho, dims, keep):
    n = len(dims)
    r = rho.reshape(dims + dims)
    idx = list(range(n))
    for ax in sorted([i for i in idx if i not in keep], reverse=True):
        r = np.trace(r, axis1=ax, axis2=ax + r.ndim // 2)
    d = int(np.prod([dims[i] for i in keep]))
    return r.reshape(d, d)


def rand_rho(n, pure=False):
    if pure:
        v = rng.normal(size=n) + 1j * rng.normal(size=n)
        v /= np.linalg.norm(v)
        return np.outer(v, v.conj())
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    r = A @ A.conj().T
    return r / np.trace(r)


def H(p):
    p = np.array([x for x in p if x > 1e-15])
    return float(-np.sum(p * np.log(p)))


U_SP = kron(P0, I2) + kron(P1, X)                    # premeasurement (S, pointer)
CN_PE = kron(I3, k0, I2) + kron(I3, k1, X)           # environment copies the pointer

# ---------------------------------------------------------------------------
print("\n[L1] Premeasurement is P = 0 (reversible)")
ok("U = P0 (x) I + P1 (x) X is unitary", np.allclose(U_SP.conj().T @ U_SP, np.eye(6)))
rho = rand_rho(3)
rSP0 = kron(rho, k0)
rSP1 = U_SP @ rSP0 @ U_SP.conj().T
ok("entropy of system + pointer unchanged by the premeasurement (mixed input)",
   abs(vn(rSP1) - vn(rSP0)) < 1e-10)

# ---------------------------------------------------------------------------
print("\n[L2] The record is P != 0: entropy is produced")
psi_rho = rand_rho(3, pure=True)
p = [float(np.trace(P0 @ psi_rho).real), float(np.trace(P1 @ psi_rho).real)]
r1 = U_SP @ kron(psi_rho, k0) @ U_SP.conj().T
r2 = CN_PE @ kron(r1, k0) @ CN_PE.conj().T
rSP = ptrace(r2, [3, 2, 2], [0, 1])
rE = ptrace(r2, [3, 2, 2], [2])
deph = kron(I3, k0) @ r1 @ kron(I3, k0) + kron(I3, k1) @ r1 @ kron(I3, k1)
ok("tracing the environment = dephasing the pointer", np.allclose(rSP, deph))
print("  pure input, p = (%.3f, %.3f): S(S+pointer) %.4f -> %.4f, H(p) = %.4f, S(env) = %.4f"
      % (p[0], p[1], vn(r1), vn(rSP), H(p), vn(rE)))
ok("entropy of system + pointer rises from 0 to H(p): the record is written at P != 0",
   vn(r1) < 1e-10 and abs(vn(rSP) - H(p)) < 1e-10)
ok("the environment holds the same H(p) (whole S + pointer + env stays pure)",
   abs(vn(rE) - H(p)) < 1e-10 and vn(r2) < 1e-9)

# ---------------------------------------------------------------------------
print("\n[L3] Bayes on the record = the Luders rule")
worst, worst_p, coh = 0.0, 0.0, 0.0
for _ in range(int(20)):
    rho = rand_rho(3)
    r1 = U_SP @ kron(rho, k0) @ U_SP.conj().T
    r2 = CN_PE @ kron(r1, k0) @ CN_PE.conj().T
    rSP = ptrace(r2, [3, 2, 2], [0, 1])
    for kk, (Pk, proj) in enumerate(((P0, k0), (P1, k1))):
        joint = kron(I3, proj) @ rSP @ kron(I3, proj)
        pk = float(np.trace(joint).real)                       # likelihood of reading k
        post = ptrace(joint, [3, 2], [0]) / pk                  # Bayes: condition on the reading
        lud = Pk @ rho @ Pk / np.trace(Pk @ rho)
        worst = max(worst, np.max(np.abs(post - lud)))
        worst_p = max(worst_p, abs(pk - np.trace(Pk @ rho).real))
        if kk == 1:
            coh = max(coh, abs(post[1, 2]))
print("  20 random mixed states: max |posterior - Luders| = %.1e, max |p_k - Tr(P_k rho)| = %.1e"
      % (worst, worst_p))
ok("conditioning on the classical record gives P_k rho P_k / Tr(P_k rho) exactly", worst < 1e-12)
ok("with probability Tr(P_k rho) (Born, as derived in bp5/bp5b/bp6)", worst_p < 1e-12)
ok("coherence inside the degenerate outcome survives (|rho_12| up to %.2f): Luders, not von Neumann" % coh,
   coh > 0.05)

# ---------------------------------------------------------------------------
print("\n[L4] The record makes the update irreversible")
psi_rho = rand_rho(3, pure=True)
p = [float(np.trace(P0 @ psi_rho).real), float(np.trace(P1 @ psi_rho).real)]
r1 = U_SP @ kron(psi_rho, k0) @ U_SP.conj().T
back1 = U_SP.conj().T @ r1 @ U_SP
F1 = float(np.trace(ptrace(back1, [3, 2], [0]) @ psi_rho).real)
r2 = CN_PE @ kron(r1, k0) @ CN_PE.conj().T
UdE = kron(U_SP.conj().T, I2)
back2 = UdE @ r2 @ UdE.conj().T
F2 = float(np.trace(ptrace(back2, [3, 2, 2], [0]) @ psi_rho).real)
print("  fidelity after U^dag: before record %.6f, after record %.6f, p0^2 + p1^2 = %.6f"
      % (F1, F2, p[0] ** 2 + p[1] ** 2))
ok("before the record (P = 0 only) the premeasurement is undone exactly", abs(F1 - 1) < 1e-12)
ok("after the record the fidelity is p0^2 + p1^2 < 1: the entropy record cannot be undone at P = 0",
   abs(F2 - (p[0] ** 2 + p[1] ** 2)) < 1e-12 and F2 < 1 - 1e-3)

# ---------------------------------------------------------------------------
print("\n[L5] Books balance: entropy written = information gained = average KL of the update")
rSP = ptrace(r2, [3, 2, 2], [0, 1])
I_SP = vn(ptrace(rSP, [3, 2], [0])) + vn(ptrace(rSP, [3, 2], [1])) - vn(rSP)
avgKL = sum(pk * float(np.log(1 / pk)) for pk in p)     # KL(delta_k || p) averaged over k
print("  H(p) = %.6f, I(S:pointer) = %.6f, average KL(posterior||prior) = %.6f" % (H(p), I_SP, avgKL))
ok("mutual information I(S:pointer) = H(p) = entropy written", abs(I_SP - H(p)) < 1e-10)
ok("= average KL of the Bayesian update of the record (Paper A: price kT KL on average)",
   abs(avgKL - H(p)) < 1e-12)
print("  Landauer: resetting the pointer costs >= kT H(p) = kT x %.4f nats (CP6)" % H(p))

# ---------------------------------------------------------------------------
print("\n[L6] Continuous route: weak measurement is a martingale, giving Luders + Born")
z, eps = var("z eps")
pplus, pminus = (1 + eps * z) / 2, (1 - eps * z) / 2
zplus, zminus = (z + eps) / (1 + eps * z), (z - eps) / (1 - eps * z)
ok("Kraus M_pm = sqrt((I pm eps sigma_z)/2): outcome probabilities (1 pm eps z)/2 sum to 1",
   zero(pplus + pminus - 1))
ok("posterior <sigma_z> is a martingale: p+ z+ + p- z- = z (Bayes conserves the expected belief)",
   zero(pplus * zplus + pminus * zminus - z))
z0, e_, nsteps, ntraj = 0.4, 0.25, 300, 4000
zs = np.full(ntraj, z0)
for _ in range(nsteps):
    up = rng.random(ntraj) < (1 + e_ * zs) / 2
    zs = np.where(up, (zs + e_) / (1 + e_ * zs), (zs - e_) / (1 - e_ * zs))
frac = float(np.mean(zs > 0.999))
done = float(np.mean(np.abs(zs) > 0.999))
print("  %d trajectories, %d weak steps: %.3f collapsed; fraction at |0> = %.4f vs (1 + z0)/2 = %.4f"
      % (ntraj, nsteps, done, frac, (1 + z0) / 2))
ok("weak updates drive every trajectory to an eigenstate (> 99 percent collapsed)", done > 0.99)
ok("and the fraction at |0> matches Born's (1 + z0)/2 = Tr(P0 rho) within 3 sigma",
   abs(frac - (1 + z0) / 2) < 3 * sqrt((1 - z0 ** 2) / 4 / ntraj).n())

print("\nAll checks passed.")
