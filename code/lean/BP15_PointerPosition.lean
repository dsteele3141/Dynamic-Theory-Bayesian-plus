/-
  BP15 — Premise P2 (operational) illustrated: the pointer is position for the couplings modelled (DT-Bayesian-plus)

  SOURCE (primary): routes chart (route 3: forces from position-dependent potentials);
  bp6 (premise P2), bp13 (decoherence model), bp2 (Bayes on the record = Lüders).
  Companion Sage script: Layer3/Sage/bp15_pointer_position.sage ([Q1]–[Q5]).
  Context: einselection and the predictability sieve (Zurek; Zurek–Habib–Paz 1993);
  Joos–Zeh 1985; Stern–Gerlach as a position measurement (Bell; Caticha's ED).

  Results:
    [Q1] commutes_diagonal_offdiag_zero (an operator commuting with a diagonal coupling with
         distinct entries has zero off-diagonal entries: the commutant of f(x) is the
         functions of x).
    [Q2] squeeze_ge_two (s² + s⁻² ≥ 2 for s > 0), squeeze_eq_two_iff (equality iff s = 1:
         the coherent state is the most predictable).
    [Q5] stern_gerlach_separation (z₊ − z₋ = F t²/m for the two spin branches).
  Not in Lean: the exact commutant computation over ℚ, the master-equation and Gaussian
  evolution, the scattering average, the lattice simulation and the wave packets (Sage).
-/

import Mathlib.Tactic
import Mathlib.Data.Matrix.Basic

namespace DTWilliams.BayesPlus

/-! ## [Q1] Position couplings select position -/

theorem commutes_diagonal_offdiag_zero {n : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (d : n → ℝ) (hd : Function.Injective d)
    (hc : A * Matrix.diagonal d = Matrix.diagonal d * A) (i j : n) (hij : i ≠ j) :
    A i j = 0 := by
  have h := congrFun (congrFun hc i) j
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul] at h
  have hne : d j - d i ≠ 0 := sub_ne_zero.mpr (fun h' => hij (hd h').symm)
  have : A i j * (d j - d i) = 0 := by linarith
  rcases mul_eq_zero.mp this with h0 | h0
  · exact h0
  · exact absurd h0 hne

/-! ## [Q2] The coherent state is the most predictable -/

theorem squeeze_ge_two (s : ℝ) (hs : 0 < s) : 2 ≤ s ^ 2 + 1 / s ^ 2 := by
  have hs2 : 0 < s ^ 2 := by positivity
  have key : s ^ 2 + 1 / s ^ 2 - 2 = (s - 1 / s) ^ 2 := by
    field_simp
    ring
  nlinarith [sq_nonneg (s - 1 / s)]

theorem squeeze_eq_two_iff (s : ℝ) (hs : 0 < s) : s ^ 2 + 1 / s ^ 2 = 2 ↔ s = 1 := by
  constructor
  · intro h
    have key : (s - 1 / s) ^ 2 = 0 := by
      have : s ^ 2 + 1 / s ^ 2 - 2 = (s - 1 / s) ^ 2 := by
        field_simp
        ring
      linarith
    have h1 : s - 1 / s = 0 := by simpa using key
    have h2 : s * s = 1 := by
      field_simp at h1
      nlinarith
    nlinarith
  · rintro rfl
    norm_num

/-! ## [Q5] Stern–Gerlach: spin is read as position -/

theorem stern_gerlach_separation (z0 p0 F t m : ℝ) (hm : m ≠ 0) :
    (z0 + p0 * t / m + F * t ^ 2 / (2 * m)) - (z0 + p0 * t / m - F * t ^ 2 / (2 * m))
      = F * t ^ 2 / m := by
  field_simp
  ring

end DTWilliams.BayesPlus
