# Data and weights

Use [the external asset manifest](EXTERNAL_ASSETS.csv) for sources, bytes, observed SHA-256 and access terms. Dataset and model files are obtained directly from their providers.

```sh
python scripts/get_data.py mpi3d
python scripts/get_data.py smallnorb
python scripts/get_data.py weights
```

Add `--verify` to check files obtained separately. MPI3D-real is the 12.74 GB 64 × 64 release with factor dimensions 6 × 6 × 2 × 3 × 3 × 40 × 40. The authors' current download is listed in the manifest. Verify its bytes against the historical plan before extracting. SmallNORB uses all six official v1.0 gzipped matrix files. The original loader checks the compressed bytes and decodes the official matrix format.

## Frozen image representations

MPI3D-real uses only nominal R images to define the fixed whitening projection. The checked row plan describes all nine environment indices for each pair block and includes matching object and label identifiers. With the historical features already present, place the cached arrays and their manifest in the locations shown in the asset manifest. For a fresh extraction use the original inference routine via:

```sh
python scripts/prepare_mpi3d.py --data data/mpi3d/mpi3d_real.npz --weights data/weights/vit_b_16-c867db91.pth --device cuda
```

The script prints whether the resulting feature manifest matches the archive. It uses the archived row order and keeps the archived R-only projection. The fit driver verifies the available cache against its manifest, including the feature-array and row-map hashes. The projection retains 64 of the 768 ViT features.

SmallNORB uses camera 0, grayscale-to-RGB, the official ResNet-18 IMAGENET1K_V1 inference transform, a nominal-light PCA fitted separately on R for each split, and 64 of its 512 features. From the repository root, run:

```sh
python src/formal/run.py features --device cuda
```

The loader interprets each pair block as one category, instance, elevation and azimuth observed at all six lights. The official test objects form T. See the [third-party terms](../docs/THIRD_PARTY.md) and [experiment commands](../docs/EXPERIMENTS.md) for use and regeneration conditions.
