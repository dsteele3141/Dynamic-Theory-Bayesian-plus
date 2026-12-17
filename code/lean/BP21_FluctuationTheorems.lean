/-
  BP21 — The second law as the high-probability limit of fluctuation theorems (DT-Bayesian-plus)

  SOURCE (primary): DT's second law; Paper A row 3; bp9 M4; bp17. Companion Sage script:
  Layer3/Sage/bp21_fluctuation_theorems.sage ([T1]–[T4]).
  Context: Jarzynski 1997; Crooks 1999; Seifert 2012.

  Results:
    [T1] jarzynski_implies_second_law (if Σ pᵢ exp(−aᵢ) = 1 for a probability vector p, then
         Σ pᵢ aᵢ ≥ 0: Jarzynski's equality gives ⟨W⟩ ≥ ΔF, with aᵢ = (Wᵢ − ΔF)/kT),
         gaussian_jarzynski (σ² = 2μ/b ⇒ −bμ + b²σ²/2 = 0), stiffness_free_energy.
    [T2] crooks_crossing (exp((W − ΔF)/kT) = 1 iff W = ΔF: forward and reverse densities cross
         at the free-energy difference).
  Not in Lean: the Langevin runs, the work histograms and the Gaussian tail table (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace DTWilliams.BayesPlus

open Finset

/-! ## [T1] Jarzynski's equality implies the second law on average -/

theorem jarzynski_implies_second_law {ι : Type*} (s : Finset ι) (p a : ι → ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i) (h1 : ∑ i ∈ s, p i = 1)
    (hJ : ∑ i ∈ s, p i * Real.exp (-a i) = 1) : 0 ≤ ∑ i ∈ s, p i * a i := by
  have hle : ∑ i ∈ s, p i * (1 - a i) ≤ ∑ i ∈ s, p i * Real.exp (-a i) := by
    apply sum_le_sum
    intro i hi
    apply mul_le_mul_of_nonneg_left _ (hp i hi)
    linarith [Real.add_one_le_exp (-a i)]
  have hsplit : ∑ i ∈ s, p i * (1 - a i) = ∑ i ∈ s, p i - ∑ i ∈ s, p i * a i := by
    rw [← sum_sub_distrib]
    exact sum_congr rfl (fun i _ => by ring)
  linarith

theorem gaussian_jarzynski (b μ σ2 : ℝ) (h : σ2 = 2 * μ / b) :
    -b * μ + b ^ 2 * σ2 / 2 = 0 := by
  subst h
  field_simp
  ring

theorem stiffness_free_energy (k₀ k₁ kT : ℝ) (h₀ : 0 < k₀) (h₁ : 0 < k₁) :
    kT / 2 * Real.log (k₁ / k₀) = kT / 2 * (Real.log k₁ - Real.log k₀) := by
  rw [Real.log_div h₁.ne' h₀.ne']

/-! ## [T2] Crooks: the work densities cross at ΔF -/

theorem crooks_crossing (W ΔF kT : ℝ) (hT : 0 < kT) :
    Real.exp ((W - ΔF) / kT) = 1 ↔ W = ΔF := by
  rw [Real.exp_eq_one_iff, div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · linarith
    · exact absurd h hT.ne'
  · intro h
    left
    linarith

end DTWilliams.BayesPlus
