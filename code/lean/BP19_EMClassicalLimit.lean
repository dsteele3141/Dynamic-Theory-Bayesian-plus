/-
  BP19 — Classical electrodynamics as the high-probability limit (DT-Bayesian-plus)

  SOURCE (primary): SR-EM (Maxwell and the Lorentz force on route 3, P = 0; imported), bp16 (coherent
  states are the field's pointer), bp11 E1, bp9, bp8 F1, bp12 I1. Companion Sage script:
  Layer3/Sage/bp19_em_classical_limit.sage ([M1]–[M5]).
  Context: Larmor; Abraham–Lorentz; Planck 1900; Einstein–Hopf 1910; Ford–O'Connell 1991;
  Glauber 1963.

  Results:
    [M1] thermal_modes_relative (M thermal modes of occupation n: relative variance
         (1 + 1/n)/M), coherent_relative (Poisson: relative variance 1/n).
    [M2] larmor_damping_rate (cycle-mean Larmor power over oscillator energy = τ ω²).
    [M3] planck_balance (absorption = radiation damping at U = π² c³ u / ω², charge and mass
         cancel), oscillator_holds_mode_energy (with the mode density, U = the mode energy).
    [M4] magnetic_no_work (v · (v × B) = 0).
  Not in Lean: the Fock-space quadrature, the exact Abraham–Lorentz roots, the Rayleigh–Jeans
  and Stefan–Boltzmann integrals, the Langevin runs and the path-cost runs (Sage).
-/

import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [M1] The classical field is the large-photon-number limit -/

theorem coherent_relative (n : ℝ) (hn : 0 < n) : n / n ^ 2 = 1 / n := by
  field_simp

theorem thermal_modes_relative (n M : ℝ) (hn : 0 < n) (hM : 0 < M) :
    M * (n + n ^ 2) / (M * n) ^ 2 = (1 + 1 / n) / M := by
  field_simp
  ring

/-! ## [M2] Radiation reaction is the dissipative coupling -/

theorem larmor_damping_rate (m τ ω A : ℝ) (hm : 0 < m) (hω : 0 < ω) (hA : 0 < A) :
    (m * τ * (ω ^ 4 * A ^ 2 / 2)) / (m * ω ^ 2 * A ^ 2 / 2) = τ * ω ^ 2 := by
  field_simp

/-! ## [M3] The coupling that dissipates also fluctuates -/

theorem planck_balance (q m ε c ω u : ℝ) (hq : 0 < q) (hm : 0 < m) (hε : 0 < ε) (hc : 0 < c)
    (hω : 0 < ω) :
    (Real.pi * (q ^ 2 * u / (3 * ε)) / (2 * m)) /
        (q ^ 2 / (6 * Real.pi * ε * m * c ^ 3) * ω ^ 2) = Real.pi ^ 2 * c ^ 3 * u / ω ^ 2 := by
  have hπ : 0 < Real.pi := Real.pi_pos
  field_simp
  ring

theorem oscillator_holds_mode_energy (c ω e : ℝ) (hc : 0 < c) (hω : 0 < ω) :
    Real.pi ^ 2 * c ^ 3 * (ω ^ 2 * e / (Real.pi ^ 2 * c ^ 3)) / ω ^ 2 = e := by
  have hπ : 0 < Real.pi := Real.pi_pos
  field_simp

/-! ## [M4] The magnetic force does no work -/

theorem magnetic_no_work (v₁ v₂ v₃ B₁ B₂ B₃ : ℝ) :
    v₁ * (v₂ * B₃ - v₃ * B₂) + v₂ * (v₃ * B₁ - v₁ * B₃) + v₃ * (v₁ * B₂ - v₂ * B₁) = 0 := by
  ring

end DTWilliams.BayesPlus
