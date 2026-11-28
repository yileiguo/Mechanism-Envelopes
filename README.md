# Learning Robust Decisions from Mechanism Envelopes

This repository accompanies the manuscript *Learning Robust Decisions from Mechanism Envelopes*. A learning problem may offer a labeled reference sample, paired measurements under changes in acquisition, and a small sample for the downstream task. A mechanism envelope uses the pairs to bound the changes relevant to that task. The bound defines a predictor class over which we minimize the largest measured environment risk.

The analysis characterizes this class exactly as an ellipsoid and gives a regularization matrix of rank at most one for each attainable predictor. It also gives a minimum envelope scale for retaining a particular population decision and identifies when the near-threshold approximation cost is first or second order. A conditional finite-sample analysis relates the choice of predictor class to estimation and approximation.

## Verify the archived results

Use Python 3.11 for this CPU workflow. The commands run on Windows or Linux. Activate a new virtual environment, then run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python scripts/verify_roles.py
python scripts/replay_archived_risk.py
python scripts/verify_results.py
python scripts/rebuild_sensitivity_tables.py
python scripts/rebuild_figures.py
python scripts/verify_theory.py
```

The risk replay recomputes 200 reported rows and their paired 95% pointwise intervals from object-level losses. It first averages loss over objects, then takes the environment maximum for each predictor and averages across seeds and budgets. The reference-only-limit predictor is shared across calibration budgets. SmallNORB risk is converted to squared degrees. The output includes the bootstrap indexing comparison used to verify the archived interleaved random stream.

The table check validates the displayed values against the archive and exports the frozen table fragments. The sensitivity script additionally regenerates both sensitivity tables. The figure script replots all four figures from their archived numbers or analytic parameters. The original vector figures are in `results/figures/`. Generated plots may differ in typography and layout.

The theory script re-executes the existing P1/P2 arithmetic and optimization diagnostics on their original inputs. It reports the finite-dimensional checks independently of the paper's analytic proofs.

## CPU smoke test

```sh
python scripts/smoke_test.py
```

This entry point uses the recovered unit-test fixtures for the solver, geometry, calibration, classical comparators, and data protocol. It needs neither image data nor a GPU. Generated output from the scripts goes to `generated/` by default.

## Regenerate the fits

The historical training and feature-extraction paths use Linux and the environment in [the formal run lock](configs/formal_runtime.json). Start with the [data manifest](data/EXTERNAL_ASSETS.csv), then follow the [experiment commands](docs/EXPERIMENTS.md). The commands cover both image tasks, the reference-only-limit control, direction and sensitivity studies, 640 finite-environment Gaussian cases, the 80-seed Gaussian moment study, and the 40-seed adapted Loss-Aware DRO comparator.

The original image fits use frozen ViT-B/16 or ResNet-18 features with reference-only PCA. Role assignments and sampled C/D/V blocks are recorded for each image condition. Full regeneration requires the public datasets and weights or the corresponding historical feature cache. Sensitivity refitting additionally takes the author's frozen input archive. Exact feature bytes can depend on the hardware and software used for extraction. [Data preparation and access](data/README.md).

The independent checks cover CPU fixtures, role and sampling IDs, analytic diagnostics, and archived numerical results. The full historical image, Gaussian, sensitivity, and Loss-Aware DRO fitting jobs were recovered and documented for regeneration.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/formal` | Mechanism envelope, conic solver and realizer, sampling, image and Gaussian drivers, and baselines |
| `src/attribution`, `src/sensitivity` | Reference-only limit and frozen sensitivity drivers |
| `src/preprocessing`, `src/moments` | ViT-B/16 preparation and the Gaussian quadratic-score diagnostic |
| `src/modern_parallel` | Independent-seed launcher used for the Loss-Aware DRO adaptation |
| `configs`, `data` | Scientific settings, exact IDs, and external resource manifest |
| `results`, `scripts` | Archived evidence and CPU verification, table, and figure entry points |

The [figure and table index](docs/PAPER_RESULTS.csv) connects each artifact to its data and code. See [CITATION.cff](CITATION.cff) for software citation metadata and [third-party notices](docs/THIRD_PARTY.md) for dataset, model, and software terms.
