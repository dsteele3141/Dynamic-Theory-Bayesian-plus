/-
  BP20 — Special relativity constrains the noise; Newtonian mechanics is its low-velocity limit
  (DT-Bayesian-plus)

  SOURCE (primary): SR-EM (special relativity and its Newtonian limit), bp9, bp8 F1, bp19.
  Companion Sage script: Layer3/Sage/bp20_relativistic_noise.sage ([R1]–[R6]).
  Context: Jüttner 1911; Debbasch–Mallick–Rivet 1997; Dunkel–Hänggi 2009.

  Results:
    [R1] speed_below_c (v² = p²c⁴/(p²c² + m²c⁴) < c² for m, c > 0).
    [R4] boost_preserves_minkowski (γ²(1 − V²) = 1 ⇒ the boosted Minkowski product of u and p
         equals the unboosted one: the thermal weight β_μ p^μ is invariant).
    [R5] newtonian_speed_limit (p/√(p² + m²) ≤ p/m for p ≥ 0, units c = 1: the relativistic
         speed lies below the Newtonian p/m, which it approaches as p/m → 0).
  Not in Lean: the Bessel-function moments, the Langevin and path runs, the heat-kernel tail
  (Sage).
-/

import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [R1] Every speed is below c -/

theorem speed_below_c (p m c : ℝ) (hm : 0 < m) (hc : 0 < c) :
    p ^ 2 * c ^ 4 / (p ^ 2 * c ^ 2 + m ^ 2 * c ^ 4) < c ^ 2 := by
  have hden : 0 < p ^ 2 * c ^ 2 + m ^ 2 * c ^ 4 := by positivity
  rw [div_lt_iff₀ hden]
  have : 0 < m ^ 2 * c ^ 6 := by positivity
  nlinarith

/-! ## [R4] The thermal weight is Lorentz invariant -/

theorem boost_preserves_minkowski (γ V u₀ u₁ E p : ℝ) (h : γ ^ 2 * (1 - V ^ 2) = 1) :
    (γ * u₀ - γ * V * u₁) * (γ * E - γ * V * p) - (γ * u₁ - γ * V * u₀) * (γ * p - γ * V * E)
      = u₀ * E - u₁ * p := by
  linear_combination (u₀ * E - u₁ * p) * h

/-! ## [R5] Relativistic speeds lie below the Newtonian p/m -/

theorem newtonian_speed_limit (p m : ℝ) (hp : 0 ≤ p) (hm : 0 < m) :
    p / Real.sqrt (p ^ 2 + m ^ 2) ≤ p / m := by
  have hs : m ≤ Real.sqrt (p ^ 2 + m ^ 2) :=
    Real.le_sqrt_of_sq_le (by nlinarith [sq_nonneg p])
  exact div_le_div_of_nonneg_left hp hm hs

end DTWilliams.BayesPlus
