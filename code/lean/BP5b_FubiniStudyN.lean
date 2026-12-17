/-
  BP5b — Fubini–Study for N outcomes (DT-Bayesian-plus, stage S5b)

  SOURCE (primary): bp5 (stability metric / k = Fisher; Bloch sphere and Born rule for a bit);
  identification (iii) (a compact U(1) phase per outcome; their independence is an assumption).
  Companion Sage script: Layer3/Sage/bp5b_fubini_study_n.sage ([N1]–[N6]).
  Context: Fubini–Study metric; Givens rotations generate U(N); Schur (invariant forms).

  Results:
    [N1] conj_kills_cross (a dp·dφ coefficient invariant under φ → −φ vanishes).
    [N2] var_pairs_3 (Var_p(dφ) = Σ_{i<j} pᵢpⱼ(dφᵢ − dφⱼ)² for N = 3, Σp = 1),
         (the face-compatible rival G_alt is in Sage).
    [N4] isotropy_u1 (a symmetric 2×2 form invariant under the rotation generator is a multiple
         of the identity: the N = 2 case of the uniqueness).
    [N6] born_from_length (cos²(arccos x) = x² for 0 ≤ x ≤ 1: geodesic length d = arccos|⟨χ|ψ⟩|
         gives p = |⟨χ|ψ⟩|²).
  Not in Lean: the u(N) Lie closure, the invariant-form dimension for N = 3..5, the Givens
  invariance check and the numerical geodesics (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

namespace DTWilliams.BayesPlus

open Real

/-! ## [N1] Conjugation removes dp·dφ cross terms -/

theorem conj_kills_cross (gx : ℝ) (h : ∀ dp dφ : ℝ, gx * dp * dφ = gx * dp * (-dφ)) : gx = 0 := by
  have := h 1 1
  linarith

/-! ## [N2] Phase variance as a sum over sub-bits; faces do not fix it -/

theorem var_pairs_3 (p1 p2 p3 f1 f2 f3 : ℝ) (h : p1 + p2 + p3 = 1) :
    (p1 * f1 ^ 2 + p2 * f2 ^ 2 + p3 * f3 ^ 2) - (p1 * f1 + p2 * f2 + p3 * f3) ^ 2
      = p1 * p2 * (f1 - f2) ^ 2 + p1 * p3 * (f1 - f3) ^ 2 + p2 * p3 * (f2 - f3) ^ 2 := by
  linear_combination (-(p1 * f1 ^ 2 + p2 * f2 ^ 2 + p3 * f3 ^ 2)) * h

/-! ## [N4] Uniqueness of the invariant form (N = 2 case) -/

/-- S symmetric with S J + Jᵀ S = 0 for J = [[0, −1], [1, 0]] forces S = a·I. -/
theorem isotropy_u1 (a b c : ℝ)
    (h11 : a * 0 + b * 1 + (0 * a + 1 * b) = 0)
    (h12 : a * (-1) + b * 0 + (0 * b + 1 * c) = 0) :
    b = 0 ∧ c = a := by
  constructor <;> linarith

/-! ## [N6] Born rule from geodesic length -/

theorem born_from_length (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) : cos (arccos x) ^ 2 = x ^ 2 := by
  rw [cos_arccos (by linarith) h1]

end DTWilliams.BayesPlus
