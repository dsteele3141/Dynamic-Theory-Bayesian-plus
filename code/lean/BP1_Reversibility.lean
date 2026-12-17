/-
  BP1 — Why reversible route-3 motion (γ = 0) is quantum, not classical (DT-Bayesian-plus, stage S1)

  SOURCE (primary): routes chart (route 3, P = 0 with P the pressure; reversible when uncoupled, γ = 0); gateway 5 quantum
  condition (discrete outcomes); identification (iii), imaginary Weyl gauge coupling;
  interpretations register Interps 2, 4, 24, 26.
  Companion Sage script: Layer3/Sage/bp1_reversibility.sage ([R1]–[R7]).
  Context: Hardy 2001 (continuity axiom); Dakić–Brukner 2009/11; Masanes–Müller 2011;
  Wootters 1990, Araki 1980 (local tomography and the number field).

  Results:
    [R1] monomial_col (a nonnegative matrix with a nonnegative two-sided inverse has at most one
         nonzero entry per column), unit_col (stochastic columns: each column is a vertex, so the
         reversible classical maps permute the vertices).
    [R2] one_param_trivial (every homomorphism (ℝ, +) → G with G finite is trivial: reversible
         classical dynamics on a finite simplex is frozen).
    [R3] classical_path_mixes (a continuous path of the first probability from 1 to 0 passes 1/2:
         a classical pure state cannot move without passing the uniform mixture).
    [R6] complex_tomographic (N²M² = (NM)²), real_not_tomographic, quaternionic_not_tomographic.
  Not in Lean: the qubit rotation, dephasing entropies and the gauge-phase checks (Sage).
-/

import Mathlib.Tactic
import Mathlib.Topology.Order.IntermediateValue

namespace DTWilliams.BayesPlus

open Finset

/-! ## [R1] Classical reversible maps permute the vertices -/

/-- A nonnegative matrix with a nonnegative two-sided inverse has at most one nonzero entry in
    each column. -/
theorem monomial_col {n : ℕ} (M N : Matrix (Fin n) (Fin n) ℝ)
    (hM : ∀ i j, 0 ≤ M i j) (hN : ∀ i j, 0 ≤ N i j)
    (hMN : M * N = 1) (hNM : N * M = 1) (k : Fin n) :
    ∃ l, ∀ i, i ≠ l → M i k = 0 := by
  have h1 : ∑ l, N k l * M l k = 1 := by
    have := congrFun (congrFun hNM k) k
    simpa [Matrix.mul_apply] using this
  obtain ⟨l, -, hl⟩ : ∃ l ∈ (univ : Finset (Fin n)), 0 < N k l * M l k := by
    by_contra h
    push Not at h
    have : ∑ l, N k l * M l k ≤ 0 := Finset.sum_nonpos (fun l hl => h l hl)
    linarith
  refine ⟨l, fun i hi => ?_⟩
  have h2 : ∑ j, M i j * N j l = 0 := by
    have := congrFun (congrFun hMN i) l
    simpa [Matrix.mul_apply, Matrix.one_apply, hi] using this
  have h3 : M i k * N k l = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_nonneg (hM i j) (hN j l))).mp h2 k
      (Finset.mem_univ k)
  have hNkl : 0 < N k l := by
    rcases (hN k l).lt_or_eq with h | h
    · exact h
    · rw [← h] at hl
      simp at hl
  rcases mul_eq_zero.mp h3 with h | h
  · exact h
  · linarith

/-- With stochastic columns, every column of a reversible map is a vertex e_l. -/
theorem unit_col {n : ℕ} (M N : Matrix (Fin n) (Fin n) ℝ)
    (hM : ∀ i j, 0 ≤ M i j) (hN : ∀ i j, 0 ≤ N i j)
    (hMN : M * N = 1) (hNM : N * M = 1) (hcol : ∀ k, ∑ i, M i k = 1) (k : Fin n) :
    ∃ l, M l k = 1 ∧ ∀ i, i ≠ l → M i k = 0 := by
  obtain ⟨l, hl⟩ := monomial_col M N hM hN hMN hNM k
  refine ⟨l, ?_, hl⟩
  rw [← hcol k, Finset.sum_eq_single l (fun i _ hi => hl i hi) (by simp)]

/-! ## [R2] A finite group has no nontrivial one-parameter subgroup -/

/-- Every homomorphism from (ℝ, +) to a finite group is trivial: φ(t) = φ(t/|G|)^|G| = 1. -/
theorem one_param_trivial {G : Type*} [Group G] [Fintype G]
    (φ : Multiplicative ℝ →* G) (t : ℝ) : φ (Multiplicative.ofAdd t) = 1 := by
  have hk : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have e : Multiplicative.ofAdd t
      = (Multiplicative.ofAdd (t / Fintype.card G)) ^ (Fintype.card G) := by
    rw [← ofAdd_nsmul, nsmul_eq_mul]
    congr 1
    field_simp
  rw [e, map_pow, pow_card_eq_one]

/-! ## [R3] Classical motion passes the uniform mixture -/

/-- A continuous path of the first probability from 1 (vertex e₁) to 0 (vertex e₂) passes 1/2. -/
theorem classical_path_mixes (p : ℝ → ℝ) (hp : ContinuousOn p (Set.Icc 0 1))
    (h0 : p 0 = 1) (h1 : p 1 = 0) : ∃ t ∈ Set.Icc (0 : ℝ) 1, p t = 1 / 2 := by
  have hmem : (1 / 2 : ℝ) ∈ Set.Icc (p 1) (p 0) := by
    rw [h0, h1]
    constructor <;> norm_num
  exact intermediate_value_Icc' (by norm_num) hp hmem

/-! ## [R6] Local tomography selects the complex numbers -/

/-- Complex: K(N) = N², and K(N)K(M) = K(NM). -/
theorem complex_tomographic (N M : ℝ) : N ^ 2 * M ^ 2 = (N * M) ^ 2 := by ring

/-- Real: K(N) = N(N+1)/2 and K(N)K(M) < K(NM) for N, M ≥ 2 (global parameters). -/
theorem real_not_tomographic (N M : ℝ) (hN : 2 ≤ N) (hM : 2 ≤ M) :
    (N * (N + 1) / 2) * (M * (M + 1) / 2) < (N * M) * (N * M + 1) / 2 := by
  have h1 : 0 < (N - 1) * (M - 1) := mul_pos (by linarith) (by linarith)
  have h2 : 0 < N * M := mul_pos (by linarith) (by linarith)
  nlinarith [mul_pos h2 h1]

/-- Quaternionic: K(N) = N(2N−1) and K(N)K(M) > K(NM) for N, M ≥ 2. -/
theorem quaternionic_not_tomographic (N M : ℝ) (hN : 2 ≤ N) (hM : 2 ≤ M) :
    (N * M) * (2 * (N * M) - 1) < (N * (2 * N - 1)) * (M * (2 * M - 1)) := by
  have h1 : 0 < (N - 1) * (M - 1) := mul_pos (by linarith) (by linarith)
  have h2 : 0 < N * M := mul_pos (by linarith) (by linarith)
  nlinarith [mul_pos h2 h1]

end DTWilliams.BayesPlus
