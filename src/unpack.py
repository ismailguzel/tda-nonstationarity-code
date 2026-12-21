"""Install the data archives using the paths in DATA.tsv. Never overwrite a file."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def install(folder):
    with (ROOT / "DATA.tsv").open() as f:
        expected = {r["path"]: int(r["bytes"]) for r in csv.DictReader(f, delimiter="\t")}
    checksums = (ROOT / "configs/archives.sha256").read_text().splitlines()
    seen = set()
    for line in checksums:
        checksum, name = line.split()
        archive = folder / name
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {archive}")
        with tarfile.open(archive, "r:") as ar:
            for member in ar:
                # Map archived paths to the current working directory layout.
                key = member.name.replace("results/r1/", "results/").replace(
                    "data/external/r1transfer/", "data/external/transfer/"
                )
                dest = ROOT / key
                if (not member.isfile() or expected.get(key) != member.size or key in seen
                        or not dest.resolve().is_relative_to(ROOT)):
                    raise ValueError(f"Unexpected archive member {member.name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with ar.extractfile(member) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)
                seen.add(key)
        print(f"{name} verified and installed")
    if seen != set(expected):
        raise ValueError("Incomplete installation")
    print(f"Installed {len(seen)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the eight .tar files")
    install(parser.parse_args().folder)
