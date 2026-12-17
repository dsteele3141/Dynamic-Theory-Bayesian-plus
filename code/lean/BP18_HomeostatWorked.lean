/-
  BP18 — DT-Bayesian-plus: worked example linking bp3 to Paper B's homeostat

  SOURCE (primary): bp3 (K5: P = √(q r), gain √(q/r)); cp28 (P × rate = q/2); Paper B App. A
  (Riccati Eq. Aric, gains Eq. Agains, integral gain Eq. Aki) and SM S4.5 (Topp β cells).
  Companion Sage script: Layer3/Sage/bp18_homeostat_worked.sage ([H1]–[H6]).

  Results:
    [H1] load_riccati_entry (P12 = √(q_d r) solves q_d − P12²/r = 0 and gives k2 = √(q_d/r)).
    [H3] exact_rejection (k2 ≠ 0: the steady state has x = 0 and d̂ = d);
         offset_without_integral (k2 = 0, d̂ = 0: x (a(a+l+k1) + l k1) = d (a+l+k1), so a
         nonzero load leaves a nonzero offset).
    [H5] load_error_times_rate (P22 · k1/2 = q_d + P12 q_x/(2r) − a k1 P12/2 from the Riccati
         entries; = q_d when a = q_x = 0).
    [H6] topp_set_points (β > 0 at a steady state forces G = 100 or 250, whatever S_I).
  Not in Lean: the matrix Riccati solve, κ (Lyapunov), the Monte Carlo and the Topp ODE runs.
-/

import Mathlib.Tactic

namespace DTWilliams.BayesPlus

/-! ## [H1] The load entry of the Riccati equation is bp3's random-walk equation -/

theorem load_riccati_entry (qd r : ℝ) (hq : 0 ≤ qd) (hr : 0 < r) :
    qd - Real.sqrt (qd * r) ^ 2 / r = 0 ∧ Real.sqrt (qd * r) / r = Real.sqrt (qd / r) := by
  have hqr : 0 ≤ qd * r := mul_nonneg hq hr.le
  refine ⟨?_, ?_⟩
  · rw [Real.sq_sqrt hqr]; field_simp; ring
  · rw [show qd / r = qd * r / r ^ 2 by field_simp, Real.sqrt_div' _ (by positivity),
      Real.sqrt_sq hr.le]

/-! ## [H3] Integral action rejects a sustained load; a deterministic belief does not -/

/-- Noise-free steady state of plant + estimator + action u = −l x̂ − d̂ under a constant load d:
    plant 0 = −a x + u + d, estimator 0 = −a x̂ + u + d̂ + k1 (x − x̂), 0 = k2 (x − x̂). -/
theorem exact_rejection (a l k1 k2 d x xh dh : ℝ) (hal : a + l ≠ 0) (hk2 : k2 ≠ 0)
    (hplant : -a * x + (-l * xh - dh) + d = 0)
    (hest : -a * xh + (-l * xh - dh) + dh + k1 * (x - xh) = 0)
    (hint : k2 * (x - xh) = 0) :
    x = 0 ∧ dh = d := by
  have hx : x = xh := by
    have := (mul_eq_zero.mp hint).resolve_left hk2
    linarith
  subst hx
  have h0 : (a + l) * x = 0 := by linarith
  have hx0 : x = 0 := (mul_eq_zero.mp h0).resolve_left hal
  subst hx0
  constructor
  · rfl
  · linarith

theorem offset_without_integral (a l k1 d x xh : ℝ) (ha : 0 < a) (hl : 0 < l) (hk : 0 < k1)
    (hplant : -a * x - l * xh + d = 0)
    (hest : -(a + l) * xh + k1 * (x - xh) = 0) :
    x * (a * (a + l + k1) + l * k1) = d * (a + l + k1) ∧ (d ≠ 0 → x ≠ 0) := by
  have hxh : xh * (a + l + k1) = k1 * x := by linarith
  have key : x * (a * (a + l + k1) + l * k1) = d * (a + l + k1) := by
    have : l * (xh * (a + l + k1)) = l * (k1 * x) := by rw [hxh]
    nlinarith [this]
  refine ⟨key, fun hd hx => ?_⟩
  rw [hx, zero_mul] at key
  have : a + l + k1 ≠ 0 := by positivity
  exact hd ((mul_eq_zero.mp key.symm).resolve_right this)

/-! ## [H5] Load error × information rate -/

/-- From the (1,1) and (2,2) Riccati entries, k1² + 2 a k1 = 2 k2 + q_x/r and r k2² = q_d, with
    P12 = r k2 and P22 = P12 (a + k1): the load error times Duncan's rate k1/2. -/
theorem load_error_times_rate (a r k1 k2 qx qd : ℝ) (hr : r ≠ 0)
    (h11 : k1 ^ 2 + 2 * a * k1 = 2 * k2 + qx / r) (h22 : r * k2 ^ 2 = qd) :
    (r * k2) * (a + k1) * (k1 / 2) = qd + (r * k2) * qx / (2 * r) - a * k1 * (r * k2) / 2 := by
  have e : (r * k2) * qx / (2 * r) = k2 * qx / 2 := by field_simp
  rw [e, ← h22]
  have h11' : k1 ^ 2 + 2 * a * k1 - 2 * k2 = qx / r := by linarith
  have hq : qx = r * (k1 ^ 2 + 2 * a * k1 - 2 * k2) := by rw [h11']; field_simp
  rw [hq]; ring

theorem load_error_times_rate_free (r k1 k2 qd : ℝ)
    (h11 : k1 ^ 2 = 2 * k2) (h22 : r * k2 ^ 2 = qd) :
    (r * k2) * k1 * (k1 / 2) = qd := by
  rw [← h22]
  have : (r * k2) * k1 * (k1 / 2) = r * k2 * (k1 ^ 2 / 2) := by ring
  rw [this, h11]; ring

/-! ## [H6] Topp's β cells: the set point does not depend on insulin sensitivity -/

theorem topp_set_points (G β : ℝ) (hβ : 0 < β)
    (hss : (-(6 / 100) + 84 / 100000 * G - 24 / 10 ^ 7 * G ^ 2) * β = 0) :
    G = 100 ∨ G = 250 := by
  have h := (mul_eq_zero.mp hss).resolve_right hβ.ne'
  have hf : (G - 100) * (G - 250) = 0 := by nlinarith [h]
  rcases mul_eq_zero.mp hf with h1 | h1
  · left; linarith
  · right; linarith

end DTWilliams.BayesPlus
