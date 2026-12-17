/-
  BP9 — The damped path is most probable; least action its weak-friction limit (DT-Bayesian-plus,
  classical sector; Interp 25)

  SOURCE (primary): Interp 25 (classical determinism as the high-probability limit); Paper A row 3
  (F − F_eq = kT·KL); bp8 [F1] (fluctuation–dissipation).
  Companion Sage script: Layer3/Sage/bp9_most_probable_path.sage ([M1]–[M5]).
  Context: Onsager & Machlup 1953; Freidlin & Wentzell 1984; Sanov 1957; Lorenz 1969.

  Results:
    [M2] om_cost_nonneg, om_cost_zero_iff (the Onsager–Machlup cost r²/(4γkT) of a path segment is
         ≥ 0 and vanishes iff the Euler–Lagrange residual r vanishes: the most probable path is
         the stationary-action path).
    [M4] kl_two_nonneg (Gibbs: KL(a‖q) ≥ 0 for two outcomes), free_energy_kl (F[a] − F_eq =
         kT·KL(a‖Boltzmann), two levels).
    [M5] horizon_sqrtN (noise N^(−1/2) grown as e^{λt} reaches Δ at t = log N/(2λ) + log Δ/λ).
  Not in Lean: the stochastic discretisation, Fokker–Planck check, exact binomials and the
  Lorenz ensembles (Sage).
-/

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [M2] Path cost vanishes exactly on the stationary-action path -/

theorem om_cost_nonneg (r γ kT : ℝ) (hγ : 0 < γ) (hT : 0 < kT) : 0 ≤ r ^ 2 / (4 * γ * kT) := by
  positivity

theorem om_cost_zero_iff (r γ kT : ℝ) (hγ : 0 < γ) (hT : 0 < kT) :
    r ^ 2 / (4 * γ * kT) = 0 ↔ r = 0 := by
  have h : 4 * γ * kT ≠ 0 := by positivity
  rw [div_eq_zero_iff, or_iff_left h]
  exact pow_eq_zero_iff (by norm_num)

/-! ## [M4] Sanov rate = KL = free energy / kT -/

theorem kl_two_nonneg (a q : ℝ) (ha0 : 0 < a) (ha1 : a < 1) (hq0 : 0 < q) (hq1 : q < 1) :
    0 ≤ a * Real.log (a / q) + (1 - a) * Real.log ((1 - a) / (1 - q)) := by
  have h1 : Real.log (q / a) ≤ q / a - 1 := Real.log_le_sub_one_of_pos (by positivity)
  have h2 : Real.log ((1 - q) / (1 - a)) ≤ (1 - q) / (1 - a) - 1 :=
    Real.log_le_sub_one_of_pos (div_pos (by linarith) (by linarith))
  have e1 : Real.log (a / q) = -Real.log (q / a) := by
    rw [← Real.log_inv, inv_div]
  have e2 : Real.log ((1 - a) / (1 - q)) = -Real.log ((1 - q) / (1 - a)) := by
    rw [← Real.log_inv, inv_div]
  have hb : 0 < 1 - a := by linarith
  have k1 : a * (q / a - 1) = q - a := by field_simp
  have k2 : (1 - a) * ((1 - q) / (1 - a) - 1) = a - q := by field_simp; ring
  rw [e1, e2]
  nlinarith [mul_le_mul_of_nonneg_left h1 ha0.le, mul_le_mul_of_nonneg_left h2 hb.le]

theorem free_energy_kl (E0 E1 a kT : ℝ) (ha0 : 0 < a) (ha1 : a < 1) (hT : 0 < kT) :
    let Z := Real.exp (-E0 / kT) + Real.exp (-E1 / kT)
    let q0 := Real.exp (-E0 / kT) / Z
    let q1 := Real.exp (-E1 / kT) / Z
    ((1 - a) * E0 + a * E1 + kT * ((1 - a) * Real.log (1 - a) + a * Real.log a))
        - (-kT * Real.log Z)
      = kT * ((1 - a) * Real.log ((1 - a) / q0) + a * Real.log (a / q1)) := by
  intro Z q0 q1
  have hZ : 0 < Z := by positivity
  have hb : 0 < 1 - a := by linarith
  have l0 : Real.log ((1 - a) / q0) = Real.log (1 - a) + E0 / kT + Real.log Z := by
    simp only [q0]
    rw [Real.log_div hb.ne' (by positivity), Real.log_div (by positivity) hZ.ne', Real.log_exp]
    ring
  have l1 : Real.log (a / q1) = Real.log a + E1 / kT + Real.log Z := by
    simp only [q1]
    rw [Real.log_div ha0.ne' (by positivity), Real.log_div (by positivity) hZ.ne', Real.log_exp]
    ring
  rw [l0, l1]
  field_simp
  ring

/-! ## [M5] The deterministic window grows only as log N -/

theorem horizon_sqrtN (N Δ lam : ℝ) (hN : 0 < N) (hΔ : 0 < Δ) (hl : 0 < lam) :
    Real.log (Δ / (1 / Real.sqrt N)) / lam = Real.log N / (2 * lam) + Real.log Δ / lam := by
  have hs : 0 < Real.sqrt N := Real.sqrt_pos.mpr hN
  rw [div_div_eq_mul_div, div_one, Real.log_mul hΔ.ne' hs.ne', Real.log_sqrt hN.le]
  field_simp
  ring

end DTWilliams.BayesPlus
