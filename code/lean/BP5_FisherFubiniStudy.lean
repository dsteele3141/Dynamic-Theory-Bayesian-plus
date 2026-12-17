/-
  BP5 — From DT's stability metric to the Bloch sphere and the Born rule
  (DT-Bayesian-plus, stage S5)

  SOURCE (primary): LA-8370-MS Eqs 14-19 (stability form as metric); stability_fluctuations
  [A] (entropy Hessian, Einstein covariance); Paper A row 3; bp1 (reversibility, complex
  amplitudes); identification (iii) (compact U(1) phase).
  Companion Sage script: Layer3/Sage/bp5_fisher_fubini_study.sage ([F1]–[F6]).
  Context: Chentsov; Wootters 1981; Facchi et al. 2010; surfaces of revolution.

  Results:
    [F1] fisher_bit (d/dθ of the bit's mean e^θ/(1+e^θ) is p(1 − p): the Fisher information is
         the Hessian of log Z).
    [F2] sqrt_map ((2a da)²/a² = 4 da²: a quarter of the Fisher metric is the flat ambient metric in
         amplitudes, inducing the round metric on the sphere Σ a² = 1).
    [F3] fs_split_bit (⟨dψ|dψ⟩ − |⟨ψ|dψ⟩|² = Σ da² + a₀²a₁²(dφ₀ − dφ₁)² under normalisation).
    [F4] meridian_deriv, meridian_deriv2 (f = sin(2s)/2 has f' = cos 2s, f'' = −4f),
         meridian_ends (f 0 = 0, f'(0) = 1, f(π/2) = 0), closure_K (√K·π/2 = π ⇒ K = 4),
         hyperbolic_open (sinh(c s)/c > 0).
    [F5] born_half_angle (cos²(α/2) = (1 + cos α)/2).
    [F6] reversible_isometry (a map whose inverse is also distance-non-increasing preserves the
         distance: reversible maps are isometries of a Chentsov-monotone metric).
  Not in Lean: the 3-state Legendre/KL checks, the n = 3 FS split, the ODE solutions and the
  random-pair Born check (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

namespace DTWilliams.BayesPlus

open Real

/-! ## [F1] Fisher information of a bit = Hessian of log Z -/

theorem fisher_bit (θ : ℝ) :
    HasDerivAt (fun t => exp t / (1 + exp t))
      (exp θ / (1 + exp θ) * (1 - exp θ / (1 + exp θ))) θ := by
  have hpos : (1 + exp θ) ≠ 0 := by positivity
  have h := (hasDerivAt_exp θ).div ((hasDerivAt_exp θ).const_add 1) hpos
  convert h using 1
  field_simp

/-! ## [F2] Fisher metric is flat in the amplitudes a = √p -/

theorem sqrt_map (a da : ℝ) (ha : a ≠ 0) : (2 * a * da) ^ 2 / a ^ 2 = 4 * da ^ 2 := by
  field_simp
  ring

/-! ## [F3] Fubini–Study = Fisher/4 + phase variance (bit) -/

theorem fs_split_bit (a0 a1 da0 da1 df0 df1 : ℝ) (h : a0 ^ 2 + a1 ^ 2 = 1)
    (hd : a0 * da0 + a1 * da1 = 0) :
    (da0 ^ 2 + da1 ^ 2 + a0 ^ 2 * df0 ^ 2 + a1 ^ 2 * df1 ^ 2)
        - ((a0 * da0 + a1 * da1) ^ 2 + (a0 ^ 2 * df0 + a1 ^ 2 * df1) ^ 2)
      = da0 ^ 2 + da1 ^ 2 + a0 ^ 2 * a1 ^ 2 * (df0 - df1) ^ 2 := by
  linear_combination (-(a0 ^ 2 * df0 ^ 2 + a1 ^ 2 * df1 ^ 2)) * h
    + (-(a0 * da0 + a1 * da1)) * hd

/-! ## [F4] The meridian closes with K = 4 -/

theorem meridian_deriv (s : ℝ) :
    HasDerivAt (fun x => sin (2 * x) / 2) (cos (2 * s)) s := by
  have h := ((hasDerivAt_id' s).const_mul 2).sin.div_const 2
  convert h using 1
  ring

theorem meridian_deriv2 (s : ℝ) :
    HasDerivAt (fun x => cos (2 * x)) (-4 * (sin (2 * s) / 2)) s := by
  have h := ((hasDerivAt_id' s).const_mul 2).cos
  convert h using 1
  ring

theorem meridian_ends : sin (2 * 0) / 2 = 0 ∧ cos (2 * 0) = 1 ∧ sin (2 * (π / 2)) / 2 = 0 := by
  refine ⟨by simp, by simp, ?_⟩
  rw [show 2 * (π / 2) = π by ring, sin_pi]
  simp

theorem closure_K (K : ℝ) (hK : 0 < K) (h : √K * (π / 2) = π) : K = 4 := by
  have hs : √K = 2 := by
    have hp : 0 < π := pi_pos
    field_simp at h
    nlinarith
  have := Real.sq_sqrt hK.le
  rw [hs] at this
  linarith

theorem hyperbolic_open (c s : ℝ) (hc : 0 < c) (hs : 0 < s) : 0 < sinh (c * s) / c :=
  div_pos (Real.sinh_pos_iff.mpr (mul_pos hc hs)) hc

/-! ## [F5] Born rule identity -/

theorem born_half_angle (α : ℝ) : cos (α / 2) ^ 2 = (1 + cos α) / 2 := by
  rw [Real.cos_sq, show 2 * (α / 2) = α by ring]
  ring

/-! ## [F6] Reversible maps are isometries of a monotone metric -/

theorem reversible_isometry {X : Type*} (d : X → X → ℝ) (M N : X → X)
    (hNM : ∀ x, N (M x) = x)
    (hM : ∀ x y, d (M x) (M y) ≤ d x y) (hN : ∀ x y, d (N x) (N y) ≤ d x y) (x y : X) :
    d (M x) (M y) = d x y := by
  apply le_antisymm (hM x y)
  have := hN (M x) (M y)
  rwa [hNM, hNM] at this

end DTWilliams.BayesPlus
