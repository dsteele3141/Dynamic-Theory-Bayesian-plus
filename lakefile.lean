import Lake
open Lake DSL

package «Dynamic_Theory_Bayesian_plus» where

-- The companion paper's code, pinned to a tagged release; it brings Mathlib (v4.34.1).
require «Dynamic_Theory» from git "https://github.com/dsteele3141/Dynamic-Theory-GR-SM" @ "v1.1-cpc"

@[default_target]
lean_lib BayesPlus where
  srcDir := "code/lean"
  globs := #[
    .one `BP1_Reversibility,
    .one `BP2_LudersRecord,
    .one `BP3_BelavkinKalman,
    .one `BP5_FisherFubiniStudy,
    .one `BP5b_FubiniStudyN,
    .one `BP6_CovarianceHomogeneity,
    .one `BP7_HamiltonKilling,
    .one `BP8_FallingLeaf,
    .one `BP9_MostProbablePath,
    .one `BP10_GravitationalChaos,
    .one `BP11_EinsteinLangevin,
    .one `BP12_FiniteInformation,
    .one `BP13_DecoherenceModel,
    .one `BP14_LeastActionKalman,
    .one `BP15_PointerPosition,
    .one `BP16_EMPointer,
    .one `BP17_PredictiveClosure,
    .one `BP18_HomeostatWorked,
    .one `BP19_EMClassicalLimit,
    .one `BP20_RelativisticNoise,
    .one `BP21_FluctuationTheorems,
    .one `CP27_MeasurementProblem,
    .one `CP28_LaplaceDemon
  ]
