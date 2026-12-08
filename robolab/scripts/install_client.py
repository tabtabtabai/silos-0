"""Install the client into an existing, pinned upstream RoboLab checkout."""
import argparse
from pathlib import Path
import shutil
import subprocess

ROBOLAB_SHA = "ad45d4f974725d020f82c2b0d77d78533aeba2b3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robolab", type=Path)
    args = parser.parse_args()
    checkout = args.robolab.resolve()
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if sha != ROBOLAB_SHA:
        parser.error(f"Expected RoboLab {ROBOLAB_SHA}; found {sha}")
    root = Path(__file__).resolve().parents[1]
    copies = []
    for source, dest in [(root / "client/matrix", checkout / "policies/matrix"),
                         (root / "sims", checkout / "sims")]:
        for file in sorted(source.rglob("*.py")):
            target = dest / file.relative_to(source)
            if target.exists() and target.read_bytes() != file.read_bytes():
                parser.error(f"Refusing to overwrite a different file: {target}")
            copies.append((file, target))
    for file, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
    print("Client installed; upstream tracked files were not modified.")


if __name__ == "__main__":
    main()
