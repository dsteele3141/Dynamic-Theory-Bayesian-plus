/-
  BP16 — Electromagnetism keeps the pointer at position (DT-Bayesian-plus; P2 illustrated for dipole couplings)

  SOURCE (primary): bp15 (P2 for potential couplings), route 3 / SR-EM (minimal coupling),
  bp13 (decoherence). Companion Sage script: Layer3/Sage/bp16_em_pointer.sage ([G1]–[G4]).
  Context: Göppert-Mayer 1931; Power–Zienau–Woolley; Aharonov–Bohm 1959; Glauber 1963;
  Zurek–Habib–Paz 1993.

  Results:
    [G1] gauge_phase_density (|e^{iθ} z|² = |z|²: a position-dependent phase leaves the
         position density unchanged), length_gauge_coupling
         (−q x E = q x A' when E = −A': the dipole coupling is a function of position).
  Not in Lean: the symbolic Schrödinger-equation equivalence, the canonical/kinetic
  momentum shift, the split-step runs and the Lindblad evolution (Sage).
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle

namespace DTWilliams.BayesPlus

/-! ## [G1] Gauge maps are position-dependent phases -/

theorem gauge_phase_density (θ : ℝ) (z : ℂ) :
    Complex.normSq (Complex.exp (θ * Complex.I) * z) = Complex.normSq z := by
  rw [Complex.normSq_mul, Complex.normSq_eq_norm_sq (Complex.exp _),
    Complex.norm_exp_ofReal_mul_I]
  ring

theorem length_gauge_coupling (q x E dA : ℝ) (hE : E = -dA) : -q * x * E = q * x * dA := by
  subst hE; ring

end DTWilliams.BayesPlus
