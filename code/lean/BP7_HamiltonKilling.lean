/-
  BP7 — Linearity of the Schrödinger equation from reversible route-3 mechanics + the second law
  (DT-Bayesian-plus, stage S6b; via Caticha's Hamilton–Killing theorem)

  SOURCE (primary): route 3 (P = 0, P the pressure; Hamilton–Jacobi ensemble: ρ and S conjugate);
  identification (iii) (phase = S/ħ); bp6 [C1] + bp5 [F6] (the second law makes reversible maps
  isometries of the Fubini–Study metric).
  Companion Sage script: Layer3/Sage/bp7_hamilton_killing.sage ([S1]–[S5]).
  Context: Caticha 2021 (arXiv:2107.08502); Kibble 1979; Weinberg 1989; Peres 1989.

  Results:
    [S1] two_site_conjugate (∂H/∂φ₁ of the two-site energy equals the Schrödinger ρ̇₁ =
         2t√(ρ₁ρ₂) sin(φ₂ − φ₁): ρ and φ are canonically conjugate).
    [S3] rigid_iff_linear (a Hamiltonian f(z) = a + bz + cz² on the Bloch sphere rotates every
         latitude at angular velocity f'(z); a rigid (Killing) rotation forces c = 0, so the
         generator is an expectation value, linear in the Bloch vector).
    [S5] phase_kick_lowers_overlap (a state-dependent relative phase θ, cos θ < 1, lowers the
         overlap a² + b² + 2ab cos θ < (a + b)²: a nonlinear flow changes distinguishability).
  Not in Lean: the Killing Lie-derivative system on the sphere, the exact QQ rank computation
  in C², C³ and the RK4 nonlinear flow (Sage).
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [S1] (ρ, φ) are canonically conjugate -/

theorem two_site_conjugate (E1 E2 r1 r2 t f1 f2 : ℝ) :
    HasDerivAt (fun f => E1 * r1 + E2 * r2 + 2 * t * Real.sqrt (r1 * r2) * Real.cos (f - f2))
      (2 * t * Real.sqrt (r1 * r2) * Real.sin (f2 - f1)) f1 := by
  have h := (((hasDerivAt_id' f1).sub_const f2).cos).const_mul (2 * t * Real.sqrt (r1 * r2))
  have h2 := h.const_add (E1 * r1 + E2 * r2)
  convert h2 using 1
  rw [show f2 - f1 = -(f1 - f2) by ring, Real.sin_neg]
  ring

/-! ## [S3] Killing (rigid rotation) ⇒ linear generator -/

theorem rigid_iff_linear (b c : ℝ) (hrigid : b + 2 * c * 1 = b + 2 * c * (-1)) : c = 0 := by
  linarith

/-! ## [S5] A nonlinear phase kick changes the overlap -/

theorem phase_kick_lowers_overlap (a b θ : ℝ) (ha : 0 < a) (hb : 0 < b) (hθ : Real.cos θ < 1) :
    a ^ 2 + b ^ 2 + 2 * a * b * Real.cos θ < (a + b) ^ 2 := by
  have hab : 0 < a * b := mul_pos ha hb
  nlinarith

end DTWilliams.BayesPlus
