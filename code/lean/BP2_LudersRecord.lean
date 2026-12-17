/-
  BP2 — The Lüders rule as Bayesian conditioning on a record formed by a γ > 0 coupling (DT-Bayesian-plus, stage S2)

  SOURCE (primary): routes chart (route 3, P = 0 with P the pressure); γ = 0 reversible, γ > 0 dissipative (Interps 2, 4, 26);
  Paper A row 3 (kT KL); CP6 (Landauer); bp3 (continuous measurement).
  Companion Sage script: Layer3/Sage/bp2_luders_record.sage ([L1]–[L6]).
  Context: Lüders 1951; Zurek (environmental copying); weak measurement (Jacobs–Steck 2006).

  Results:
    [L4] record_irreversible (p + q = 1, 0 < p < 1 ⇒ p² + q² < 1: the reversal fidelity after
         the record is below 1).
    [L5] avg_kl_update (the average of KL(δ_k ‖ p) = −log p_k over k is the entropy H(p), two
         outcomes).
    [L6] martingale_step (p₊z₊ + p₋z₋ = z for weak Kraus updates), born_from_martingale
         (a belief ending at ±1 with mean z₀ ends at +1 with probability (1 + z₀)/2).
  Not in Lean: the density-matrix computations (premeasurement, dephasing, conditioning,
  mutual information) and the trajectory simulation (Sage).
-/

import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [L4] The record cannot be undone -/

theorem record_irreversible (p q : ℝ) (h : p + q = 1) (hp0 : 0 < p) (hp1 : p < 1) :
    p ^ 2 + q ^ 2 < 1 := by
  have hq : q = 1 - p := by linarith
  subst hq
  nlinarith

/-! ## [L5] Average KL of the update = entropy written -/

theorem avg_kl_update (p q : ℝ) :
    p * Real.log (1 / p) + q * Real.log (1 / q) = -(p * Real.log p + q * Real.log q) := by
  rw [one_div, one_div, Real.log_inv, Real.log_inv]
  ring

/-! ## [L6] Weak measurement: martingale and Born -/

theorem martingale_step (z ε : ℝ) (h1 : 1 + ε * z ≠ 0) (h2 : 1 - ε * z ≠ 0) :
    (1 + ε * z) / 2 * ((z + ε) / (1 + ε * z)) + (1 - ε * z) / 2 * ((z - ε) / (1 - ε * z)) = z := by
  field_simp
  ring

theorem born_from_martingale (P z0 : ℝ) (h : P * 1 + (1 - P) * (-1) = z0) : P = (1 + z0) / 2 := by
  linarith

end DTWilliams.BayesPlus
