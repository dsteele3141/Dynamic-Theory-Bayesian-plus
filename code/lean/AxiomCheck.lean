import BP1_Reversibility
import BP2_LudersRecord
import BP3_BelavkinKalman
import BP5_FisherFubiniStudy
import BP5b_FubiniStudyN
import BP6_CovarianceHomogeneity
import BP7_HamiltonKilling
import BP8_FallingLeaf
import BP9_MostProbablePath
import BP10_GravitationalChaos
import BP11_EinsteinLangevin
import BP12_FiniteInformation
import BP13_DecoherenceModel
import BP14_LeastActionKalman
import BP15_PointerPosition
import BP16_EMPointer
import BP17_PredictiveClosure
import BP18_HomeostatWorked
import BP19_EMClassicalLimit
import BP20_RelativisticNoise
import BP21_FluctuationTheorems
import CP27_MeasurementProblem
import CP28_LaplaceDemon

/-
  Axiom-footprint audit for this repository's Lean modules.
  Runs `collectAxioms` (the engine behind `#print axioms`) over every theorem and def
  under the `DTWilliams` namespace, reports the union of axioms used, and flags any
  `sorryAx` or any axiom outside Lean's three standard axioms
  {propext, Classical.choice, Quot.sound}.
  Run from the repository root after `lake build`:
      lake env lean code/lean/AxiomCheck.lean
-/

open Lean Elab Command

run_cmd do
  let env ← getEnv
  let pfx : Name := `DTWilliams
  let standard : List Name := [`propext, `Classical.choice, `Quot.sound]
  let names := env.constants.fold (init := (#[] : Array Name)) (fun acc n ci =>
    let keep := match ci with
      | .thmInfo _  => true
      | .defnInfo _ => true
      | _           => false
    if keep && pfx.isPrefixOf n && !n.isInternal then acc.push n else acc)
  let mut allAx : Array Name := #[]
  let mut sorryNames : Array Name := #[]
  for n in names do
    let ax ← liftCoreM (Lean.collectAxioms n)
    for a in ax do
      if !allAx.contains a then allAx := allAx.push a
    if ax.contains `sorryAx then
      sorryNames := sorryNames.push n
  let nonStd := allAx.filter (fun a => !standard.contains a)
  IO.println "================================================================"
  IO.println "AXIOM FOOTPRINT  (collectAxioms over all theorems/defs)"
  IO.println "================================================================"
  IO.println s!"Theorems + defs scanned under `DTWilliams`: {names.size}"
  IO.println s!"Axioms used (union): {allAx.toList}"
  IO.println s!"Declarations depending on sorryAx: {sorryNames.size}"
  for n in sorryNames do
    IO.println s!"  sorryAx -> {n}"
  if nonStd.isEmpty && sorryNames.isEmpty then
    IO.println "RESULT: PASS -- every theorem rests only on Lean's standard axioms;"
    IO.println "        no sorryAx anywhere in the footprint."
  else
    IO.println s!"Axioms beyond the standard three: {nonStd.toList}"
    IO.println "RESULT: REVIEW -- see above."
  IO.println "================================================================"
