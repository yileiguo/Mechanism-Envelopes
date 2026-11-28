"""Stage verified sensitivity inputs from an author-provided historical ZIP."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "src/sensitivity"
LAYOUTS = {
    "fa34979ef2404b74a47f5883725b6a12f15275714ce42cc5d8502f97df06a0a4":
        "MechanismDecision_Sensitivity_CPU_v1/",
    "073d7cbbe00fa12a2e4c8243f32460544fba5f0867dc35acb04a6dc3c99b9bf8":
        "study_code/",
}
CONTROL = {"original_versions.json", "source_provenance.json"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(path):
    with path.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    if fingerprint not in LAYOUTS:
        raise ValueError("Input ZIP digest does not match the historical sensitivity archives")
    prefix = LAYOUTS[fingerprint]
    files = {}
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read(prefix + "MANIFEST.json"))
        for entry in archive.namelist():
            if not entry.startswith(prefix) or entry.endswith("/"):
                continue
            name = PurePosixPath(entry[len(prefix):])
            if str(name) not in CONTROL and name.parts[0] not in {"snapshots", "original_evaluation"}:
                continue
            if name.is_absolute() or ".." in name.parts or "\\" in str(name):
                raise ValueError(f"Unexpected archive path: {entry}")
            raw = archive.read(entry)
            if str(name) in manifest and sha(raw) != manifest[str(name)]:
                raise ValueError(f"Input checksum differs: {name}")
            files[name] = raw
    assert sum(name.parts[0] == "snapshots" for name in files) == 83
    assert sum(name.parts[0] == "original_evaluation" for name in files) == 40
    assert CONTROL.issubset({str(name) for name in files})
    for relative, contents in files.items():
        target = STUDY.joinpath(*relative.parts)
        if target.exists() and target.read_bytes() != contents:
            raise FileExistsError(f"Existing file has different bytes: {target}")
    for relative, contents in files.items():
        target = STUDY.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    staged = {str(name): sha(raw) for name, raw in files.items()}
    for source in sorted(STUDY.rglob("*.py")):
        staged[source.relative_to(STUDY).as_posix()] = sha(source.read_bytes())
    (STUDY / "MANIFEST.json").write_text(json.dumps(staged, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and staged {len(files)} sensitivity inputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
