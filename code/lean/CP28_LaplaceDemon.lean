/-
  CP28 — Classic problem 28: Laplace's demon (DT-Bayesian-plus capstone)

  SOURCE (primary): bp3, bp8, bp9, bp12, bp14, bp17 (42_DT-Bayesian-plus); CP6 (Landauer).
  Companion Sage script: Layer3/Sage/cp28_laplace_demon.sage ([D1]–[D4]).
  Context: Laplace 1814; Landauer 1961; Bekenstein 1981; Kalman–Bucy; Duncan 1970.

  Results:
    [D1] noise_horizon_finite (ε > 0 ⇒ ∃ t, δ < ε 2^t: under doubling, any ontic noise
         reaches any tolerance in finite time, whatever the demon's initial knowledge).
    [D3] kalman_bucy_steady (P = √(q r) solves q − P²/r = 0), error_times_rate
         (P · P/(2r) = q/2 when P² = q r), rate_unbounded (the information rate q/(2P)
         exceeds any bound as P → 0⁺, for q > 0).
  Not in Lean: the noisy doubling-map runs, the wrapped-Gaussian information and the discrete
  Kalman runs (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace DTWilliams.LaplaceDemon

/-! ## [D1] Any ontic noise caps the horizon -/

theorem noise_horizon_finite (ε δ : ℝ) (hε : 0 < ε) : ∃ t : ℕ, δ < ε * 2 ^ t := by
  obtain ⟨t, ht⟩ := pow_unbounded_of_one_lt (δ / ε) (by norm_num : (1 : ℝ) < 2)
  refine ⟨t, ?_⟩
  have := (div_lt_iff₀ hε).mp ht
  linarith [mul_comm ε ((2 : ℝ) ^ t)]

/-! ## [D3] Tracking: error × information rate = q/2 -/

theorem kalman_bucy_steady (q r : ℝ) (hq : 0 ≤ q) (hr : 0 < r) :
    q - Real.sqrt (q * r) ^ 2 / r = 0 := by
  rw [Real.sq_sqrt (mul_nonneg hq hr.le)]
  field_simp
  ring

theorem error_times_rate (q r P : ℝ) (hr : r ≠ 0) (hP : P ^ 2 = q * r) :
    P * (P / (2 * r)) = q / 2 := by
  field_simp
  nlinarith [hP]

theorem rate_unbounded (q B : ℝ) (hq : 0 < q) :
    ∃ P : ℝ, 0 < P ∧ B < q / (2 * P) := by
  refine ⟨q / (2 * (|B| + 1)), by positivity, ?_⟩
  have hB : 0 < |B| + 1 := by positivity
  rw [show q / (2 * (q / (2 * (|B| + 1)))) = |B| + 1 by field_simp]
  linarith [le_abs_self B]

end DTWilliams.LaplaceDemon
