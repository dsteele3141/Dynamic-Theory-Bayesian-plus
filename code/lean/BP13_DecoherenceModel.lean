/-
  BP13 — An explicit decoherence model with environment entropy production (DT-Bayesian-plus)

  SOURCE (primary): routes chart (route 3, P = 0 with P the pressure); γ = 0 reversible, γ > 0 dissipative (Interps 2, 4, 26);
  bp2 (the record), bp8 (FDT noise), bp9 (deterministic window), bp12 (zero-point floor).
  Companion Sage script: Layer3/Sage/bp13_decoherence_model.sage ([E1]–[E7]).
  Context: pure-dephasing spin and boson baths (Zurek; Breuer–Petruccione); Esposito,
  Lindenberg & Van den Broeck 2010; Caldeira–Leggett 1983; quantum Darwinism (Zurek 2009).

  Results:
    [E1] coherence_factor_le_one (|∏ cos(2 g_k t)| ≤ 1: coherence never grows past its start).
    [E2] perfect_copy (cos(2 · π/4) = 0: one environment spin writes a perfect record).
    [E3] elb_identity (ΔS_S + β ΔE_E = I(S:E) + D(ρ_E ‖ ρ_E^eq), from a constant total entropy
         and a Gibbs initial environment), entropy_production_ge_record (Σ ≥ I when D ≥ 0).
    [E4] dephasing_nonneg (each mode's contribution c (1 − cos ωt)/ω² ≥ 0 for c ≥ 0).
    [E5] caldeira_leggett_equipartition (−4γv + 2D = 0, D = 2mγkT ⇒ v = m kT),
         decoherence_over_relaxation (2mkT Δx²/ħ² = Δx²/λ² with λ² = ħ²/(2mkT): decoherence
         outruns relaxation by (Δx/λ_th)²).
    [E6] recoherence_vanishes ((1/2)^N → 0 as N → ∞; the 2^−N average holds for non-resonant couplings).
  Not in Lean: the density-matrix and Fock-space computations, the integrals and the
  time averages (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecificLimits.Basic

namespace DTWilliams.BayesPlus

open Finset

/-! ## [E1] The coherence factor never exceeds one -/

theorem coherence_factor_le_one {ι : Type*} (s : Finset ι) (g : ι → ℝ) (t : ℝ) :
    |∏ k ∈ s, Real.cos (2 * g k * t)| ≤ 1 := by
  rw [Finset.abs_prod]
  exact Finset.prod_le_one₀ (fun k _ => abs_nonneg _) (fun k _ => Real.abs_cos_le_one _)

/-! ## [E2] A perfect copy -/

theorem perfect_copy : Real.cos (2 * (Real.pi / 4)) = 0 := by
  have h : 2 * (Real.pi / 4) = Real.pi / 2 := by ring
  rw [h, Real.cos_pi_div_two]

/-! ## [E3] Entropy production = record + departure from equilibrium -/

/-- Esposito–Lindenberg–Van den Broeck: with the total entropy constant (unitary on system + environment),
    `SSE = SS0 + SE0`, and a Gibbs initial environment, `SE0 = β E0 + lnZ`, the entropy
    production `ΔS_S + β ΔE_E` equals the mutual information plus the relative entropy
    `D = −SEt + β Et + lnZ`. -/
theorem elb_identity (SS0 SSt SE0 SEt SSE β E0 Et lnZ : ℝ)
    (hU : SSE = SS0 + SE0) (hG : SE0 = β * E0 + lnZ) :
    (SSt - SS0) + β * (Et - E0) = (SSt + SEt - SSE) + (-SEt + β * Et + lnZ) := by
  rw [hU, hG]; ring

theorem entropy_production_ge_record (Sigma I D : ℝ) (h : Sigma = I + D) (hD : 0 ≤ D) :
    I ≤ Sigma := by linarith

/-! ## [E4] Every mode dephases -/

theorem dephasing_nonneg (c ω t : ℝ) (hc : 0 ≤ c) :
    0 ≤ c * (1 - Real.cos (ω * t)) / ω ^ 2 := by
  have h1 : 0 ≤ 1 - Real.cos (ω * t) := by linarith [Real.cos_le_one (ω * t)]
  exact div_nonneg (mul_nonneg hc h1) (sq_nonneg ω)

/-! ## [E5] Caldeira–Leggett: one D for equipartition and decoherence -/

theorem caldeira_leggett_equipartition (γ D v m kT : ℝ) (hγ : γ ≠ 0)
    (hs : -4 * γ * v + 2 * D = 0) (hD : D = 2 * m * γ * kT) : v = m * kT := by
  subst hD
  have h : γ * (4 * (m * kT - v)) = 0 := by linarith
  rcases mul_eq_zero.mp h with h0 | h0
  · exact absurd h0 hγ
  · linarith

theorem decoherence_over_relaxation (m kT dx hb : ℝ) (hb0 : hb ≠ 0) :
    2 * m * kT * dx ^ 2 / hb ^ 2 = dx ^ 2 / (hb ^ 2 / (2 * m * kT)) := by
  field_simp

/-! ## [E6] Recoherence is exponentially rare (non-resonant couplings) -/

theorem recoherence_vanishes :
    Filter.Tendsto (fun N : ℕ => (1 / 2 : ℝ) ^ N) Filter.atTop (nhds 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)

end DTWilliams.BayesPlus
