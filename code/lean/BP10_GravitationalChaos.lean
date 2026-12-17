/-
  BP10 — Gravitational chaos: clockwork is the integrable corner (DT-Bayesian-plus, Interp 25)

  SOURCE (primary): Interp 25; bp9 (t* = ln N / (2λ)).
  Companion Sage script: Layer3/Sage/bp10_gravitational_chaos.sage ([G1]–[G5]).
  Context: Kepler problem; Chenciner–Montgomery 2000; Szebehely–Peters 1967; Hénon–Heiles 1964;
  Laskar 1989.

  Results:
    [G1] kepler_shear (ω ∝ a^(−3/2) has dω/da = −(3/2) a^(−5/2): neighbouring Kepler orbits differ
         only in period, so their phases separate linearly in time).
    [G3] exp_beats_linear (for λ > 0, ε e^{λt} exceeds any linear growth c·t·ε once
         t > 2c/λ²: chaotic separation always overtakes integrable shear).
  Not in Lean: the N-body and Hénon–Heiles integrations (Sage).
-/

import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [G1] Kepler: period shear, not stretching -/

theorem kepler_shear (a : ℝ) (ha : 0 < a) :
    HasDerivAt (fun x : ℝ => x ^ (-(3 / 2 : ℝ))) (-(3 / 2) * a ^ (-(5 / 2 : ℝ))) a := by
  have h := Real.hasDerivAt_rpow_const (x := a) (p := -(3 / 2 : ℝ)) (Or.inl ha.ne')
  convert h using 2
  norm_num

/-! ## [G3] Exponential separation overtakes linear shear -/

theorem exp_beats_linear (lam c t : ℝ) (hl : 0 < lam) (hc : 0 < c) (ht : 2 * c / lam ^ 2 < t) :
    c * t < Real.exp (lam * t) := by
  have hl2 : 0 < lam ^ 2 := by positivity
  have ht' : 2 * c < lam ^ 2 * t := by
    rw [div_lt_iff₀ hl2] at ht; linarith
  have htpos : 0 < t := by
    have : 0 < 2 * c / lam ^ 2 := by positivity
    linarith
  have hq := Real.quadratic_le_exp_of_nonneg (x := lam * t) (by positivity)
  nlinarith [mul_pos htpos hl]

end DTWilliams.BayesPlus
