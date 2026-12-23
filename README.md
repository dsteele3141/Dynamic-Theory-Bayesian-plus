# Dynamic-Theory-Bayesian-plus

Code for the paper **"A probabilistic world and its Bayesian observers: determinism as a limit in
Dynamic Theory"** (D. Steele, Preprints.org (2026), https://doi.org/10.20944/preprints202612.2466.v1). Each result in the
paper and its Supplementary Materials is tied to model checks in a SageMath script in this
repository, and selected algebraic cores to Lean 4 theorems. The Supplementary Materials' code index
(table "Modules, checks and Lean theorems") maps each result, by tag such as `[bp3 K4]`, to the
files here.

**Status.** Tag `v1` is the version cited by the paper. The code in it is the same as at the reviewed
commit `cfc3a53`; the later commits add the web pages and the DOI. `webpages/checks/three_body_quad.cpp`
repeats the three-body calculation of the Supplementary Materials in quadruple precision. It was
written for the web pages and is not one of the listed checks.

**Web pages** (`webpages/`, served at
<https://dsteele3141.github.io/Dynamic-Theory-Bayesian-plus/webpages/>): the paper and the
Supplementary Materials as web pages, every tagged step linked to its code here; a code map; and an
Explainer that ties each step of the paper to the Supplementary Materials and the code, at three
reading levels. Technical terms link to Wikipedia or to a short note. Generated; text CC BY 4.0.

## Contents

| folder | contents |
|---|---|
| `code/sage/` | 23 SageMath scripts: `bp1`–`bp21` (the paper's modules) and `cp27`, `cp28` (the measurement problem and Laplace's demon) |
| `code/lean/` | 23 Lean 4 modules, one per script (namespace `DTWilliams.BayesPlus`), and `AxiomCheck.lean` |
| `results/` | the output of each run, `<name>.out.txt` |
| `MANIFEST.txt` | every Sage and Lean source file in `code/` with its SHA-256 and the number of checks its last run passed |

## Two levels

Every result is labelled **ontic** (a statement about the world's chances: noise, path measures,
quantum weights, records) or **epistemic** (a statement about an observer's beliefs: filters,
posteriors and their costs). The Supplementary Materials give the label of each subsection's result.

## Dependency

This repository builds on the code of the companion paper,
[Dynamic-Theory-GR-SM](https://github.com/dsteele3141/Dynamic-Theory-GR-SM) (*Recovery of the
gravitational and particle sectors in Dynamic Theory*, Preprints.org,
doi:[10.20944/preprints202611.0932.v2](https://doi.org/10.20944/preprints202611.0932.v2)), and declares
it as a dependency (Lean: `require` in `lakefile.lean`, pinned to tag `v1.1-cpc`). It copies none of
its files. The free-energy content $kT\,\mathrm{KL}$ used throughout is the subject of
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

17 December 2026, Linux (WSL2, 12 cores), SageMath 10 and Lean `v4.34.1`, after a third external
review (consistency of wording; no check logic changed): a complete run of all 23 modules
(bp1–bp21, cp27, cp28) with `JOBS=4 bash run_all.sh --lean` passed 47 of 47: 23 Sage scripts with
356 checks, 23 Lean modules with no diagnostics, and the axiom audit, 122 theorems and definitions
resting only on the three standard axioms, with no `sorry`. After the fourth and fifth reviews,
bp3 (the filter floor approached from below; innovation noise of the conditional centre and its
integrated deviation) and bp13 (decoherence without a record; shared and lasting records) gained
four checks each and were rerun (both pass); after a sixth, bp13 gained one more (recoherence for
resonant couplings); after a seventh, bp17 gained one (the urn's parity bit; the lazy urn),
bringing the total to 366 Sage checks. The outputs in `results/` are from these runs, and `MANIFEST.txt` records the hash of
each source file and its check count.

## What a passing check establishes

A passing script shows that the stated identity, bound or limit holds for the cases it tests;
numerical checks are evidence, not proofs. The Supplementary Materials state, for each result,
which inputs it uses (context, identification, ansatz or assumption) and which kind of support it
has.

## Citation and licence

See `CITATION.cff`. MIT licence (`LICENSE`).
