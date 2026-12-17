/-
  BP8 — The falling leaf: clockwork as the low-chaos limit of a noisy γ > 0 process
  (DT-Bayesian-plus, classical sector; Interp 25)

  SOURCE (primary): Interp 25 (classical determinism as the high-probability limit); routes chart
  (route 3, P = 0 with P the pressure); γ = 0 conservative, γ > 0 dissipative; Paper A row 3 (kT KL).
  Companion Sage script: Layer3/Sage/bp8_falling_leaf.sage ([F1]–[F5]).
  Context: Andersen, Pesavento & Wang 2005 (quasi-steady plate model); Callen–Welton, Kubo
  (fluctuation–dissipation); Lorenz 1969 (finite predictability).

  Results:
    [F1] fdt_equipartition (D = 2γkT/M² gives ⟨v²⟩ = D M/(2γ) = kT/M), noise_iff_dissipation
         (at fixed T > 0, 2γkT/M² = 0 ↔ γ = 0: γ > 0 motion carries noise, γ = 0 motion need not).
    [F2] gyroscopic_no_work, lift_no_work (the Kirchhoff and circulation terms do no work: the
         conservative skeleton conserves energy), drag_dissipates (drag power ≥ 0).
    [F4] horizon_log (an error ε growing as ε e^{λt} reaches Δ at t = log(Δ/ε)/λ; cutting ε by a
         factor k > 1 adds only log k / λ: precision buys logarithmic time in the chaotic regime).
  Not in Lean: the plate simulations, Lyapunov exponents, noise ensembles and Kalman tracking (Sage).
-/

import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [F1] Fluctuation–dissipation -/

theorem fdt_equipartition (γ M kT : ℝ) (hγ : 0 < γ) (hM : 0 < M) :
    (2 * γ * kT / M ^ 2) * M / (2 * γ) = kT / M := by
  field_simp

theorem noise_iff_dissipation (γ M kT : ℝ) (hM : 0 < M) (hkT : 0 < kT) :
    2 * γ * kT / M ^ 2 = 0 ↔ γ = 0 := by
  constructor
  · intro h
    have hM2 : M ^ 2 ≠ 0 := by positivity
    rw [div_eq_zero_iff] at h
    rcases h with h | h
    · have hk : kT ≠ 0 := ne_of_gt hkT
      have : 2 * γ = 0 := by
        rcases mul_eq_zero.mp h with h1 | h1
        · exact h1
        · exact absurd h1 hk
      linarith
    · exact absurd h hM2
  · intro h
    simp [h]

/-! ## [F2] Energy budget: what does and does not do work -/

theorem gyroscopic_no_work (m m11 m22 u v w : ℝ) :
    u * ((m + m22) * v * w) + v * (-(m + m11) * u * w) + w * ((m11 - m22) * u * v) = 0 := by
  ring

theorem lift_no_work (G u v : ℝ) : u * (-(G * v)) + v * (G * u) = 0 := by
  ring

theorem drag_dissipates (CD0 CD90 u v V : ℝ) (h0 : 0 ≤ CD0) (h90 : 0 ≤ CD90) (hV : 0 ≤ V) :
    0 ≤ (CD0 * u ^ 2 + CD90 * v ^ 2) * V / 2 := by
  positivity

/-! ## [F4] Finite predictability: precision buys only logarithmic time -/

theorem horizon_log (Δ ε k lam : ℝ) (hΔ : 0 < Δ) (hε : 0 < ε) (hk : 1 < k) :
    Real.log (Δ / (ε / k)) / lam - Real.log (Δ / ε) / lam = Real.log k / lam := by
  have hk0 : 0 < k := by linarith
  rw [div_div_eq_mul_div, Real.log_div (by positivity) (by positivity),
    Real.log_div (by positivity) (by positivity), Real.log_mul (by positivity) (by positivity)]
  ring

end DTWilliams.BayesPlus
