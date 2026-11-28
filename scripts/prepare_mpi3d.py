"""Build the original ViT-B/16 cache from an authenticated MPI3D-real archive."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/preprocessing"))
from confirm import io, mpi3d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0:
        parser.error("--batch must be positive and --workers must be nonnegative")
    root = ROOT / "data/mpi3d"
    plan = root / "outputs/mpi3d_plan"
    expected = json.loads((root / "expected_features.json").read_text())
    if io.digest(args.weights) != expected["spec"]["weights_sha256"]:
        parser.error("ViT-B/16 weight SHA-256 mismatch")
    output = root / "outputs/mpi3d_features_vit_b16"
    mpi3d.extract(SimpleNamespace(
        data=args.data, plan=plan, out=output, backbone="vit_b16",
        weights=args.weights, batch=args.batch, device=args.device, workers=args.workers))
    actual = json.loads((output / "manifest.json").read_text())
    print("Feature manifest matches the historical cache:", actual == expected)


if __name__ == "__main__":
    main()
