/-
  BP6 — Covariance and homogeneity from DT premises (DT-Bayesian-plus)

  SOURCE (primary): route 3 (P = 0, P the pressure: kinetic + potential energy, P1a); identification (iii)
  (potential phase = per-outcome Weyl phase); Paper A row 3 (second law as monotonicity);
  bp5 reversible_isometry; bp5b (invariant metric unique).
  Companion Sage script: Layer3/Sage/bp6_covariance_homogeneity.sage ([H1]–[C4]).
  Context: quantum controllability (Lie-algebra rank condition); data processing.

  Results:
    [H1] kinetic_potential_commutator (for a two-level system, the potential diag(1, −1) and the
         hopping σₓ have commutator 2·[[0, 1], [−1, 0]]: the third direction of su(2) appears, so
         kinetic + potential energy reach rotations that neither reaches alone),
         potential_freezes (a potential phase e^{iθ} leaves |z|² unchanged: phases alone cannot
         move outcome probabilities).
    [C3] phase_terms_lengthen (√g₁ ≤ √(g₁ + G) for G ≥ 0: phase excursions never shorten a path).
    [C4] covariance_from_isometry (if p = f ∘ d and U preserves d, then U preserves p).
  Not in Lean: u(N) closure for N = 3..6, the data-processing samples, the max-over-measurements
  metric and the numerical geodesics (Sage).
-/

import Mathlib.Tactic

namespace DTWilliams.BayesPlus

open Complex

/-! ## [H1] Kinetic + potential energy generate rotations -/

theorem kinetic_potential_commutator :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
    let B : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
    A * B - B * A = !![0, 2; -2, 0] := by
  intro A B
  ext i j
  fin_cases i <;> fin_cases j <;> simp [A, B] <;> norm_num

theorem potential_freezes (θ : ℝ) (z : ℂ) : normSq (exp (θ * I) * z) = normSq z := by
  rw [map_mul, Complex.normSq_eq_norm_sq (exp _), Complex.norm_exp_ofReal_mul_I]
  ring

/-! ## [C3] Phase excursions never shorten a path -/

theorem phase_terms_lengthen (g1 G : ℝ) (hG : 0 ≤ G) : Real.sqrt g1 ≤ Real.sqrt (g1 + G) :=
  Real.sqrt_le_sqrt (by linarith)

/-! ## [C4] Covariance from isometry -/

theorem covariance_from_isometry {X : Type*} (d : X → X → ℝ) (f : ℝ → ℝ) (U : X → X)
    (hU : ∀ x y, d (U x) (U y) = d x y) (x y : X) :
    f (d (U x) (U y)) = f (d x y) := by
  rw [hU]

end DTWilliams.BayesPlus
