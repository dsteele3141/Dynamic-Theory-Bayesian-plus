/-
  CP27 — Classic problem 27: the measurement problem (DT-Bayesian-plus capstone)

  SOURCE (primary): bp1, bp2, bp5, bp6, bp7, bp12, bp13, bp15, bp16 (42_DT-Bayesian-plus).
  Companion Sage script: Layer3/Sage/cp27_measurement_problem.sage ([M1]–[M6]).
  Context: von Neumann premeasurement; Zurek (einselection, quantum Darwinism); Lüders 1951;
  Schlosshauer 2004.

  Results:
    [M3] records_accumulate (|c| < 1 ⇒ |c|^M → 0: each scattering that only partly resolves
         the pointer still drives the branch overlap to zero).
    [M4] observers_agree (the record states e(±d) = (cos π/4, ±i sin π/4) are orthogonal:
         cos² − sin² = 0, so readings of different fragments cannot disagree).
    [M5] born_posterior (Bayes on the reading: P(up | x > 0) = 1 when the down branch puts no
         weight on x > 0).
  Not in Lean: the state-vector computations (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecificLimits.Basic

namespace DTWilliams.MeasurementProblem

/-! ## [M3] Partial records accumulate into a complete one -/

theorem records_accumulate (c : ℝ) (hc : |c| < 1) :
    Filter.Tendsto (fun M : ℕ => |c| ^ M) Filter.atTop (nhds 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one (abs_nonneg c) hc

/-! ## [M4] Observers reading different fragments agree -/

/-- The two record states e(±d) = (cos θ, ±i sin θ) with θ = π/4 are orthogonal:
    ⟨e₋|e₊⟩ = cos²θ − sin²θ = 0, so readings of different fragments cannot disagree. -/
theorem observers_agree :
    Real.cos (Real.pi / 4) ^ 2 - Real.sin (Real.pi / 4) ^ 2 = 0 := by
  rw [Real.cos_pi_div_four, Real.sin_pi_div_four]
  ring

/-! ## [M5] Bayes on the position reading -/

theorem born_posterior (pu pd lu : ℝ) (hpu : 0 < pu) (hlu : 0 < lu) :
    pu * lu / (pu * lu + pd * 0) = 1 := by
  have h : pu * lu ≠ 0 := by positivity
  rw [mul_zero, add_zero, div_self h]

end DTWilliams.MeasurementProblem
