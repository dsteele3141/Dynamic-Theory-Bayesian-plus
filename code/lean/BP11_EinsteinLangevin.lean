/-
  BP11 — Field equations as a mean-field law, fluctuations ~ 1/√N (DT-Bayesian-plus, Interp 25)

  SOURCE (primary): Interp 25; GR-SM (u⁴ = 0 Einstein equations); DT-BHE (Hawking emission).
  Companion Sage script: Layer3/Sage/bp11_einstein_langevin.sage ([E1]–[E4]).
  Context: Einstein 1909; Hu & Verdaguer 2008 (stochastic gravity); BKL 1970, Barrow 1982; Hawking 1975.

  Results:
    [E1] planck_mode_variance (geometric occupation with ratio x: variance x/(1−x)² = n̄ + n̄²).
    [E2] ball_potential_variance (⟨1/r²⟩ − ⟨1/r⟩² = 3/R² − (3/(2R))² = 3/(4R²)),
         relative_sd_sqrtN (√(Nσ²)/(Nμ) = σ/(μ√N): N independent sources scatter as 1/√N).
    [E4] bh_first_law (d/dM [4πGkM²/(ħc)] = c²k / (ħc³/(8πGM)): dS_BH = c² dM / T_H).
  Not in Lean: the symbolic integrals, Monte Carlo and Gauss-map orbit (Sage).
-/

import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [E1] Einstein's particle + wave fluctuation terms -/

theorem planck_mode_variance (x : ℝ) (hx1 : x < 1) :
    x / (1 - x) ^ 2 = x / (1 - x) + (x / (1 - x)) ^ 2 := by
  have h : (1 - x) ≠ 0 := by linarith
  field_simp
  ring

/-! ## [E2] Granular source: mean-field potential with 1/√N scatter -/

theorem ball_potential_variance (R : ℝ) (hR : 0 < R) :
    3 / R ^ 2 - (3 / (2 * R)) ^ 2 = 3 / (4 * R ^ 2) := by
  field_simp
  ring

theorem relative_sd_sqrtN (N σ μ : ℝ) (hN : 0 < N) (hσ : 0 < σ) (hμ : 0 < μ) :
    Real.sqrt (N * σ ^ 2) / (N * μ) = σ / (μ * Real.sqrt N) := by
  have hs : 0 < Real.sqrt N := Real.sqrt_pos.mpr hN
  rw [Real.sqrt_mul hN.le, Real.sqrt_sq hσ.le]
  have hNs : N = Real.sqrt N * Real.sqrt N := (Real.mul_self_sqrt hN.le).symm
  rw [div_eq_div_iff (by positivity) (by positivity)]
  nth_rewrite 3 [hNs]
  ring

/-! ## [E4] First law for the black hole: dS = c² dM / T_H -/

theorem bh_first_law (G k hb c M : ℝ) (hG : 0 < G) (hk : 0 < k) (hh : 0 < hb) (hc : 0 < c) :
    HasDerivAt (fun m => 4 * Real.pi * G * k * m ^ 2 / (hb * c))
      (c ^ 2 * k / (hb * c ^ 3 / (8 * Real.pi * G * M))) M := by
  have h0 : HasDerivAt (fun m : ℝ => m ^ 2) ((2 : ℕ) * M ^ (2 - 1)) M := hasDerivAt_pow 2 M
  have h := HasDerivAt.div_const (HasDerivAt.const_mul (4 * Real.pi * G * k) h0) (hb * c)
  convert h using 1
  have hpi : 0 < Real.pi := Real.pi_pos
  field_simp
  ring

end DTWilliams.BayesPlus
