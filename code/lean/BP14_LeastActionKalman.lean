/-
  BP14 — Classical Bayesian-plus: prior mode = damped path (least action at weak friction); MAP path =
  Kalman smoother mean (DT-Bayesian-plus)

  SOURCE (primary): bp9 (damped path most probable, least action its weak-friction limit), bp8 (FDT noise), bp10 (Kepler),
  bp3 (Belavkin = Kalman), bp12 (zero-point floor); Interps 25, 26, 28.
  Companion Sage script: Layer3/Sage/bp14_least_action_kalman.sage ([K1]–[K5]).
  Context: Rauch–Tung–Striebel 1965; Mortensen 1968; Gauss 1809; Feynman 1948; Kac 1949;
  Nelson 1966.

  Results:
    [K3] kalman_complete_square (Gaussian prior × likelihood: the cost completes to
         (x − x*)²/P' + (y − m)²/(P + R), x* = m + K(y − m), K = P/(P + R), P' = PR/(P + R)),
         kalman_map_le (x* minimises the cost: MAP = posterior mean),
         precisions_add (1/P' = 1/P + 1/R).
    [K4] posterior_variance_vanishes (σ²/N → 0: the knower's uncertainty about an orbit
         shrinks without limit as readings accumulate, while the orbit itself is unchanged).
    [K5] free_action (½ m v² t = m (x − x₀)²/(2t) on the straight path),
         wick_exponent (i · m d²/(2ħ(−iτ)) = −m d²/(2ħτ): the Feynman phase becomes a
         diffusion weight).
  Not in Lean: the path MAP = RTS smoother computation, the kT → 0 limit, the Kepler fits
  and EKF, the propagators' PDEs and the transfer matrix (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Complex.Basic

namespace DTWilliams.BayesPlus

/-! ## [K3] One update: Bayes = completing the square = Kalman -/

theorem kalman_complete_square (x m y P R : ℝ) (hP : 0 < P) (hR : 0 < R) :
    (x - m) ^ 2 / P + (y - x) ^ 2 / R
      = (x - (m + P / (P + R) * (y - m))) ^ 2 / (P * R / (P + R)) + (y - m) ^ 2 / (P + R) := by
  have hPR : 0 < P + R := by linarith
  field_simp
  ring

theorem kalman_map_le (x m y P R : ℝ) (hP : 0 < P) (hR : 0 < R) :
    (m + P / (P + R) * (y - m) - m) ^ 2 / P + (y - (m + P / (P + R) * (y - m))) ^ 2 / R
      ≤ (x - m) ^ 2 / P + (y - x) ^ 2 / R := by
  rw [kalman_complete_square x m y P R hP hR,
      kalman_complete_square (m + P / (P + R) * (y - m)) m y P R hP hR]
  have hPR : 0 < P + R := by linarith
  have hpos : 0 < P * R / (P + R) := div_pos (mul_pos hP hR) hPR
  have h1 : 0 ≤ (x - (m + P / (P + R) * (y - m))) ^ 2 / (P * R / (P + R)) :=
    div_nonneg (sq_nonneg _) hpos.le
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div,
    zero_add]
  linarith

theorem precisions_add (P R : ℝ) (hP : 0 < P) (hR : 0 < R) :
    1 / (P * R / (P + R)) = 1 / P + 1 / R := by
  have hPR : 0 < P + R := by linarith
  field_simp
  ring

/-! ## [K4] The knower's uncertainty shrinks; the orbit does not change -/

theorem posterior_variance_vanishes (s2 : ℝ) :
    Filter.Tendsto (fun N : ℕ => s2 / (N : ℝ)) Filter.atTop (nhds 0) :=
  tendsto_const_div_atTop_nhds_zero_nat s2

/-! ## [K5] Feynman: the classical action and the Wick rotation -/

theorem free_action (m x x0 t : ℝ) (ht : t ≠ 0) :
    (1 / 2) * m * ((x - x0) / t) ^ 2 * t = m * (x - x0) ^ 2 / (2 * t) := by
  field_simp

theorem wick_exponent (m d hb τ : ℂ) (hhb : hb ≠ 0) (hτ : τ ≠ 0) :
    Complex.I * (m * d ^ 2 / (2 * hb * (-Complex.I * τ))) = -(m * d ^ 2 / (2 * hb * τ)) := by
  have hI : Complex.I ≠ 0 := Complex.I_ne_zero
  field_simp

end DTWilliams.BayesPlus
