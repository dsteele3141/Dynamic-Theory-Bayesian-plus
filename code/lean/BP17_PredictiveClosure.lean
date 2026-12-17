/-
  BP17 — Interp 27 made precise: predictive closure of the macro level (DT-Bayesian-plus)

  SOURCE (primary): Interp 27; bp9, bp12 (deterministic window, finite information); CP3.
  Companion Sage script: Layer3/Sage/bp17_predictive_closure.sage ([F1]–[F5]).
  Context: Kemeny–Snell lumpability; Ehrenfest urn; Kac ring; Loschmidt; causal emergence
  (Hoel–Albantakis–Tononi 2013; Rosas et al. 2024).

  Results:
    [F1] ehrenfest_rates (n/N + (N − n)/N = 1: the lumped chain's rates depend on n alone).
    [F3] kac_macro_law (δ(t+1) = (1 − 2μ) δ(t) for all t ⇒ δ(t) = (1 − 2μ)^t δ(0)),
         kac_recurrence (((−1)^M)^2 = 1: after 2N steps every ball has passed every marker
         twice and returns to its colour).
    [F5] middle_macrostate_max (C(N, k) ≤ C(N, N/2): the equilibrium macrostate holds the most
         micro states, so a typical state does not run back to low entropy).
  Not in Lean: the exact lumpability and conditional-information computations, the Kac ring
  simulations and the Loschmidt sampling (Sage).
-/

import Mathlib.Tactic
import Mathlib.Data.Nat.Choose.Basic

namespace DTWilliams.BayesPlus

/-! ## [F1] The Ehrenfest count is a closed (lumpable) chain -/

theorem ehrenfest_rates (n N : ℝ) (hN : N ≠ 0) : n / N + (N - n) / N = 1 := by
  field_simp
  ring

/-! ## [F3] The Kac ring: macro law, recurrence -/

theorem kac_macro_law (μ : ℝ) (δ : ℕ → ℝ) (h : ∀ t, δ (t + 1) = (1 - 2 * μ) * δ t) :
    ∀ t, δ t = (1 - 2 * μ) ^ t * δ 0 := by
  intro t
  induction t with
  | zero => simp
  | succ k ih => rw [h k, ih, pow_succ]; ring

theorem kac_recurrence (M : ℕ) : ((-1 : ℤ) ^ M) ^ 2 = 1 := by
  rw [← pow_mul, mul_comm, pow_mul]
  norm_num

/-! ## [F5] The equilibrium macrostate is the largest -/

theorem middle_macrostate_max (N k : ℕ) : N.choose k ≤ N.choose (N / 2) :=
  Nat.choose_le_middle k N

end DTWilliams.BayesPlus
