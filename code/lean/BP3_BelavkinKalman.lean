/-
  BP3 — The knower as a quantum filter (DT-Bayesian-plus, stage S3)

  SOURCE (primary): gateway 5 (Schrödinger QM on the P = 0 route); interpretations register
  Interps 26 and 28; Paper A row 3 (F − F_eq = kT KL); CP6 (Landauer); Paper B (k₂ = √(q_d/r)).
  Companion Sage script: Layer3/Sage/bp3_belavkin_kalman.sage ([K1]–[K6]).
  Context: Belavkin 1980/1992; Jacobs–Steck 2006; Doherty–Jacobs 1999; Kalman–Bucy 1961;
  Duncan 1970.

  Setting: the Gaussian quantum filter for continuous position measurement is a Kalman–Bucy
  filter (Sage [K1]–[K3]) with covariance P = [[Vx, C], [C, Vp]], drift matrix
  A = [[a11, a12], [a21, −a11]] (any quadratic Hamiltonian: tr A = 0), process noise
  Q = diag(0, D), D = 2κħ² + q, and measurement noise r = 1/(8κη).

  Results:
    [K4] det_rate (d det P/dt = Vx (D − det P / r) for any quadratic H), floor_value
         (r D = ħ²/(4η) + q/(8κη)), floor_ge (r D ≥ ħ²/4 for 0 < η ≤ 1, q ≥ 0),
         floor_attracting (det P rises below r D and falls above it), classical_decay
         (ħ = q = 0: det P only falls).
    [K5] rw_fixed_unique (q − P²/r = 0, P > 0 ⇒ P = √(q r)), rw_fixed_stable, rw_gain
         (√(q r)/r = √(q/r), Paper B's k₂), imprecision_backaction (r · 2κħ² = ħ²/(4η)),
         sql_bound (free-mass added noise ≥ ħ/(m Ω² √η)), sql_attained (equality at
         κ* = m Ω²/(4 ħ √η)).
    [K6] entropy_rate (½ d ln det P/dt = Vx D/(2 det P) − Vx/(2r)), books_balance (at
         det P = r D the two terms are equal), landauer_power (kT · Vx/(2r) = 4κη kT Vx).
  Not in Lean: the Moyal/Wigner map [K1], the Gaussian moment closure [K2] and the
  density-matrix simulation [K3] (Sage).
-/

import Mathlib.Tactic

namespace DTWilliams.BayesPlus

open Real

/-! ## [K4] The knowledge floor -/

/-- Riccati components for P = [[Vx, C], [C, Vp]], A = [[a11, a12], [a21, −a11]],
    Q = diag(0, D), H = [1, 0], noise r. -/
noncomputable def R11 (a11 a12 Vx C r : ℝ) : ℝ := 2 * (a11 * Vx + a12 * C) - Vx ^ 2 / r
noncomputable def R12 (a12 a21 Vx Vp C r : ℝ) : ℝ := a12 * Vp + a21 * Vx - Vx * C / r
noncomputable def R22 (a11 a21 Vp C D r : ℝ) : ℝ := 2 * (a21 * C - a11 * Vp) + D - C ^ 2 / r

/-- d(det P)/dt = Vx (D − det P / r), whatever the quadratic Hamiltonian (tr A = 0). -/
theorem det_rate (a11 a12 a21 Vx Vp C D r : ℝ) :
    R11 a11 a12 Vx C r * Vp + Vx * R22 a11 a21 Vp C D r - 2 * C * R12 a12 a21 Vx Vp C r
      = Vx * (D - (Vx * Vp - C ^ 2) / r) := by
  unfold R11 R12 R22
  ring

/-- The fixed point r D with r = 1/(8κη), D = 2κħ² + q. -/
theorem floor_value (κ η ħ q : ℝ) (hκ : 0 < κ) (hη : 0 < η) :
    1 / (8 * κ * η) * (2 * κ * ħ ^ 2 + q) = ħ ^ 2 / (4 * η) + q / (8 * κ * η) := by
  field_simp
  ring

/-- The floor is never below the uncertainty bound ħ²/4. -/
theorem floor_ge (κ η ħ q : ℝ) (hκ : 0 < κ) (hη : 0 < η) (hη1 : η ≤ 1) (hq : 0 ≤ q) :
    ħ ^ 2 / 4 ≤ 1 / (8 * κ * η) * (2 * κ * ħ ^ 2 + q) := by
  rw [floor_value κ η ħ q hκ hη]
  have h1 : ħ ^ 2 / 4 ≤ ħ ^ 2 / (4 * η) := by
    apply div_le_div_of_nonneg_left (sq_nonneg ħ) (by positivity)
    linarith
  have h2 : 0 ≤ q / (8 * κ * η) := by positivity
  linarith

/-- The floor attracts: det P rises when below r D and falls when above it (Vx > 0). -/
theorem floor_attracting (Vx D r det : ℝ) (hV : 0 < Vx) (hr : 0 < r) :
    (det < r * D → 0 < Vx * (D - det / r)) ∧ (r * D < det → Vx * (D - det / r) < 0) := by
  constructor
  · intro h
    apply mul_pos hV
    rw [sub_pos, div_lt_iff₀ hr]
    linarith
  · intro h
    apply mul_neg_of_pos_of_neg hV
    rw [sub_neg, lt_div_iff₀ hr]
    linarith

/-- Classical Bayes (ħ = 0, q = 0, so D = 0): det P can only fall; perfect knowledge allowed. -/
theorem classical_decay (Vx det r : ℝ) (hV : 0 < Vx) (hr : 0 < r) (hd : 0 < det) :
    Vx * (0 - det / r) < 0 := by
  have : 0 < det / r := div_pos hd hr
  nlinarith

/-! ## [K5] Classical limit (Paper B) and the standard quantum limit -/

/-- Random walk: the positive fixed point of P' = q − P²/r is √(q r). -/
theorem rw_fixed_unique (q r P : ℝ) (hr : 0 < r) (hP : 0 < P) (h : q - P ^ 2 / r = 0) :
    P = √(q * r) := by
  have h2 : P ^ 2 = q * r := by
    field_simp at h
    linarith
  rw [← h2, Real.sqrt_sq hP.le]

/-- It is stable: d(q − P²/r)/dP = −2P/r < 0. -/
theorem rw_fixed_stable (r P : ℝ) (hr : 0 < r) (hP : 0 < P) : -2 * P / r < 0 := by
  have h1 : 0 < 2 * P / r := by positivity
  have h2 : -2 * P / r = -(2 * P / r) := by ring
  linarith

/-- Steady gain √(q r)/r = √(q/r): Paper B's k₂ = √(q_d/r). -/
theorem rw_gain (q r : ℝ) (hq : 0 ≤ q) (hr : 0 < r) : √(q * r) / r = √(q / r) := by
  have hs : √r * √r = r := Real.mul_self_sqrt hr.le
  have hs0 : 0 < √r := Real.sqrt_pos.mpr hr
  rw [Real.sqrt_mul hq, Real.sqrt_div hq]
  field_simp
  rw [Real.sq_sqrt hr.le]

/-- Imprecision × back-action = ħ²/(4η). -/
theorem imprecision_backaction (κ η ħ : ℝ) (hκ : 0 < κ) (hη : 0 < η) :
    1 / (8 * κ * η) * (2 * κ * ħ ^ 2) = ħ ^ 2 / (4 * η) := by
  field_simp
  ring

/-- SQL: free-mass added noise r + D_ba/(m²Ω⁴) ≥ ħ/(m Ω² √η); written with A = m Ω² and
    s = √η (η = s²). -/
theorem sql_bound (κ s ħ A : ℝ) (hκ : 0 < κ) (hs : 0 < s) (hA : 0 < A) :
    ħ / (A * s) ≤ 1 / (8 * κ * s ^ 2) + 2 * κ * ħ ^ 2 / A ^ 2 := by
  rw [div_add_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_nonneg (mul_nonneg hs.le hA.le) (sq_nonneg (A - 4 * κ * ħ * s))]

/-- … attained at κ* = A/(4ħs). -/
theorem sql_attained (s ħ A : ℝ) (hs : 0 < s) (hħ : 0 < ħ) (hA : 0 < A) :
    1 / (8 * (A / (4 * ħ * s)) * s ^ 2) + 2 * (A / (4 * ħ * s)) * ħ ^ 2 / A ^ 2 = ħ / (A * s) := by
  field_simp
  norm_num

/-! ## [K6] Information books balance; the price of the update -/

/-- Belief entropy rate ½ d ln det P/dt = (noise in) − (data out, Duncan's rate). -/
theorem entropy_rate (Vx D r det : ℝ) (hr : r ≠ 0) (hd : det ≠ 0) :
    Vx * (D - det / r) / (2 * det) = Vx * D / (2 * det) - Vx / (2 * r) := by
  field_simp

/-- At the floor det P = r D the two rates are equal. -/
theorem books_balance (Vx D r : ℝ) (hr : r ≠ 0) (hD : D ≠ 0) :
    Vx * D / (2 * (r * D)) = Vx / (2 * r) := by
  field_simp

/-- Landauer power for erasing the record at Duncan's rate, r = 1/(8κη). -/
theorem landauer_power (kT Vx κ η : ℝ) (hκ : 0 < κ) (hη : 0 < η) :
    kT * (Vx / (2 * (1 / (8 * κ * η)))) = 4 * κ * η * kT * Vx := by
  field_simp
  ring

end DTWilliams.BayesPlus
