# Dynamic-Theory-Bayesian-plus

Code for the paper **"A probabilistic world and its Bayesian observers: determinism as a limit in
Dynamic Theory"** (D. Steele, 2026; preprint on Preprints.org, DOI to follow). Every result in the
paper and its Supplementary Materials is checked by a SageMath script in this repository, and its
algebraic core by a Lean 4 module. The Supplementary Materials' code index (table "Modules, checks
and Lean theorems") maps each result, by tag such as `[bp3 K4]`, to the files here.

**Status: pre-publication.** The code is public for review. The release cited by the published paper
will be tagged at publication, and the dependency pin below will be fixed then.

## Contents

| folder | contents |
|---|---|
| `code/sage/` | 23 SageMath scripts: `bp1`–`bp21` (the paper's modules) and `cp27`, `cp28` (the measurement problem and Laplace's demon) |
| `code/lean/` | 23 Lean 4 modules, one per script (namespace `DTWilliams.BayesPlus`), and `AxiomCheck.lean` |
| `results/` | the output of each run, `<name>.out.txt` |
| `MANIFEST.txt` | every file with its SHA-256 and the number of checks its last run passed |

## Two levels

Every result is labelled **ontic** (a statement about the world's chances: noise, path measures,
quantum weights, records) or **epistemic** (a statement about an observer's beliefs: filters,
posteriors and their costs). The Supplementary Materials give the label of each result.

## Dependency

This repository builds on the code of the companion paper,
[Dynamic-Theory-GR-SM](https://github.com/dsteele3141/Dynamic-Theory-GR-SM) (*Recovery of the
gravitational and particle sectors in Dynamic Theory*, Preprints.org,
doi:[10.20944/preprints202611.0932.v2](https://doi.org/10.20944/preprints202611.0932.v2)), and declares
it as a dependency (Lean: `require` in `lakefile.lean`, pinned to tag `v1.1-cpc`). It copies none of
its files. The free-energy price $kT\,\mathrm{KL}$ used throughout is the subject of
[Dynamic-Theory-FEP](https://github.com/dsteele3141/Dynamic-Theory-FEP) (*Recovery of the free energy
principle from physics*, doi:[10.20944/preprints202612.1696.v1](https://doi.org/10.20944/preprints202612.1696.v1)).

## Running the checks

SageMath 10 (with its NumPy and SciPy):

```bash
bash run_all.sh                 # every Sage script; JOBS=4 bash run_all.sh runs four at a time
sage code/sage/bp3_belavkin_kalman.sage    # a single script
```

Each script prints `[PASS] ...` for each check and ends with `All checks passed.`; a failed check
stops it with an assertion error. Estimates are printed, not counted as checks.

Lean 4 (`v4.34.1`, Mathlib through the dependency):

```bash
lake update && lake exe cache get && lake build
bash run_all.sh --lean          # also compiles each module and runs the axiom audit
```

`AxiomCheck.lean` runs `collectAxioms` over every theorem and definition and reports only Lean's
three standard axioms (`propext`, `Classical.choice`, `Quot.sound`) and no `sorry`.

## Last full run

17 December 2026, Linux (WSL2, 12 cores), SageMath 10 and Lean `v4.34.1`: a complete run of the
first 21 modules (bp1–bp19, cp27, cp28) passed 43 of 43 (21 Sage scripts with 329 checks, 21 Lean
modules with no diagnostics, and the axiom audit: 115 theorems and definitions resting only on the
three standard axioms, with no `sorry`). Numerical outputs agree with the development run to
floating-point rounding (differences below $10^{-11}$, from multithreaded linear algebra). bp20
(special relativity) and bp21 (fluctuation theorems) were added the same day; their scripts pass,
their Lean modules compile with no diagnostics, and the audit then covers 122 theorems and
definitions. After a second external review, bp17, bp19 and bp21 were revised and rerun
(all pass). The current total, 356 Sage checks, is counted in `MANIFEST.txt`.

## What a passing check establishes

A passing script shows that the stated identity, bound or limit holds for the cases it tests;
numerical checks are evidence, not proofs. The Supplementary Materials state, for each result,
which inputs it uses (context, identification, ansatz or assumption) and which kind of support it
has.

## Citation and licence

See `CITATION.cff`. MIT licence (`LICENSE`).
