/-
  BP12 — Finite information: why the randomness is irreducible (DT-Bayesian-plus, Interps 25–26)

  SOURCE (primary): Interps 25, 26; bp8 [F1]; bp9–bp11; DT-BHE.
  Companion Sage script: Layer3/Sage/bp12_finite_information.sage ([I1]–[I4]).
  Context: Nernst 1912; Callen–Welton 1951; Bekenstein 1981; Bell 1964, CHSH 1969, Tsirelson 1980;
  Del Santo & Gisin 2019.

  Results:
    [I1] demag_never_zero (T₀ rⁿ > 0 for 0 < r: no finite cooling cycle reaches T = 0),
         zero_point_floor (ħω(½ + n̄) ≥ ħω/2 for n̄ ≥ 0: the quantum noise floor).
    [I2] doubling_window (an offset 2^−(I+1) doubled I times is exactly ½: I bits last I steps).
    [I3] bekenstein_bh (2π(2GM/c²)(Mc²)/(ħc) = 4πGM²/(ħc): the bound is saturated by S_BH).
    [I4] chsh_local_bound (a₀,a₁,b₀,b₁ ∈ {±1} ⇒ |a₀b₀ + a₀b₁ + a₁b₀ − a₁b₁| ≤ 2),
         tsirelson_exceeds (2 < 2√2).
  Not in Lean: the entropy and coth limits, exact orbits and float64 runs (Sage).
-/

import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [I1] T > 0 always -/

theorem demag_never_zero (T0 r : ℝ) (hT : 0 < T0) (hr : 0 < r) (n : ℕ) : 0 < T0 * r ^ n := by
  positivity

theorem zero_point_floor (hw nbar : ℝ) (hw0 : 0 < hw) (hn : 0 ≤ nbar) :
    hw / 2 ≤ hw * (1 / 2 + nbar) := by
  nlinarith

/-! ## [I2] One bit per step -/

theorem doubling_window (I : ℕ) : (2 : ℝ) ^ I * (1 / 2 ^ (I + 1)) = 1 / 2 := by
  rw [pow_succ]
  field_simp

/-! ## [I3] Bekenstein bound saturated by a black hole -/

theorem bekenstein_bh (G M c hb : ℝ) (hc : 0 < c) (hh : 0 < hb) :
    2 * Real.pi * (2 * G * M / c ^ 2) * (M * c ^ 2) / (hb * c)
      = 4 * Real.pi * G * M ^ 2 / (hb * c) := by
  field_simp
  ring

/-! ## [I4] Bell / CHSH -/

theorem chsh_local_bound (a0 a1 b0 b1 : ℝ)
    (ha0 : a0 = 1 ∨ a0 = -1) (ha1 : a1 = 1 ∨ a1 = -1)
    (hb0 : b0 = 1 ∨ b0 = -1) (hb1 : b1 = 1 ∨ b1 = -1) :
    |a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1| ≤ 2 := by
  rcases ha0 with rfl | rfl <;> rcases ha1 with rfl | rfl <;>
    rcases hb0 with rfl | rfl <;> rcases hb1 with rfl | rfl <;> norm_num

theorem tsirelson_exceeds : (2 : ℝ) < 2 * Real.sqrt 2 := by
  have h : (1 : ℝ) < Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]
    exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  linarith

end DTWilliams.BayesPlus
