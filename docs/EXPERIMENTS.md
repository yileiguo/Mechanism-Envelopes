# Experiment commands

## Historical environment

Use Linux with Python 3.12.3. The formal run recorded NumPy 2.3.2, SciPy 1.18.1, CVXPY 1.9.3, Clarabel 0.11.1, Matplotlib 3.10.5 and POT 0.9.7.post1. Feature extraction used PyTorch 2.8.0+cu128 and Torchvision 0.23.0+cu128 on an RTX 4090 D. Pillow handles image decoding. Clarabel performs the primary CPU solve. SCS is the fallback. The original lock records package versions and a Linux platform string. It contains no complete transitive environment lock.

```sh
python -m pip install -r requirements-formal.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

The formal paths are relative to `src/formal`. Generated results and cache files go under `generated/`. Preserve one environment per output directory, because stage and attribution locks include the recorded code and package versions. A full run can use the exact historical caches to skip feature extraction. Allow tens of GB of storage if the MPI3D image member must be streamed to disk and sufficient CPU RAM for projected features. The convex fits operate with one BLAS thread per worker. The original optimizer adaptation ran independent CPU seed jobs.

## Feature caches and image fits

Follow [data preparation](../data/README.md) before launching the image stages. From the repository root, run:

```sh
python src/formal/run.py doctor --full-integrity
python src/formal/run.py features --device cuda
python src/formal/run.py run --profile formal --stages mpi3d smallnorb
```

The supervised reference sample R defines the affine reference rule and the fixed PCA whitening projection. C supplies paired blocks for the bound. D supplies task risk, V supplies baseline selection, and T supplies held-out object-level evaluation. The original protocol fixes per-fold objects and uses 10 seeds (92000–92009), two paired calibration budgets (4 and 8), and task prefixes of 16, 32, 64 and 128 blocks. V uses 128 blocks. MPI3D uses the nine camera-height/background combinations, SmallNORB uses six lights, and both use environment 0 as nominal.

The fitting code provides reference ERM, task ERM, GroupDRO, and fixed- and free-intercept L2-GroupDRO. The free-intercept comparisons also include feature-transport Wasserstein DRO, anchor regression, and paired augmentation. The envelope comparisons use the finite envelope, an equal-trace isotropic envelope, and five spectrum-preserving rotations. Hyperparameter grids and tie rules are defined in the [scientific configuration](../src/formal/config/scientific_protocol.json) and the associated solver code.

## Reference-only limit and sensitivity

```sh
python src/attribution/run.py doctor
python src/attribution/run.py run
python scripts/prepare_sensitivity.py /path/to/MechanismDecision_Sensitivity_CPU_v1.zip
python src/sensitivity/run.py doctor
python src/sensitivity/run.py run
```

Attribution reads the 480 formal image cases, pairs their exact D blocks, and fits 240 unique reference-only-limit heads. The public driver binds to a formal run generated with the same source tree, paths, and environment. Historical run locks retain their original source and platform fingerprints. The bundled loss replay can be used immediately with the historical estimates.

The sensitivity input archive contains the 40 historical fitting snapshots and their original frozen evaluation references. Obtain it from the authors under its applicable access terms. For the full sensitivity run provide the feature cache with the original hashes listed in the asset manifest. The driver reuses 40 original heads and evaluates 160 further fits from the archived design. The current package reproduces the published sensitivity table from summary CSV without those inputs.

## Gaussian and Loss-Aware DRO studies

```sh
python src/formal/run.py run --profile formal --stages gaussian
python scripts/run_gaussian_moments.py
git clone https://github.com/JonasOhn/trainable-ot-dro.git generated/trainable-ot-dro
git -C generated/trainable-ot-dro checkout --detach 6e8d18f023f4f2e920af22dc1ef32b292dbb9631
python -m pip install --no-deps ./generated/trainable-ot-dro
python src/modern_parallel/parallel_modern.py --project src/formal --profile formal --workers 1
python src/formal/run.py report --profile formal
```

The finite-environment Gaussian experiment has 40 seeds (91000–91039), two spectra, two calibration budgets (16 and 32), four task budgets and 25 population environments. The separate Gaussian moment diagnostic has seeds 91000–91079 and varies prediction and mechanism budgets over 32, 64, 128 and 256. These two experiments use different risk objects and sampling streams.

The Loss-Aware DRO adaptation uses 40 seeds (93000–93039), a 1,000,000 iteration cap, a 100-iteration checkpoint interval, and the upstream native stopping rule. It uses R for the inner reference distribution, D for bootstrap coverage, and V for the checkpoint choice. The mechanism comparator instead uses paired C data for the envelope. Set the parallel launcher worker count within the host resource limit. The exact study configuration and historical execution fields are included in the repository.

## Source provenance

The formal and attribution fingerprints and the archival entry hashes are recorded in [upstream hashes](upstream_hashes.json). The experiment code preserves the core numerical routines and uses release-relative paths, an external pin for the upstream optimizer, and dedicated entry points for the historical preprocessing and Gaussian moment routines. The historical legacy import and unrelated comparisons are outside the release. P1/P2 replay and figure rendering are separate entry points over fixed inputs.
