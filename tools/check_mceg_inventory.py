"""Find new public investigation records without scanning private deliveries."""

import subprocess
from pathlib import Path

from mceg.coverage import Inventory
from mceg.validator import read_document


def main():
    root = Path(__file__).resolve().parents[1]
    inventory = Inventory.model_validate(read_document(root / "mceg/models.yaml"))
    # Include work in progress locally and tracked files in a clean CI checkout.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "mceg/investigations/"],
        cwd=root,
    ).decode().split("\0")
    public = set(filter(None, paths))
    listed = {path for path in inventory.files if path.startswith("mceg/investigations/")}
    if public != listed:
        for path in sorted(public - listed):
            print(f"Review and register {path} in mceg/models.yaml")
        for path in sorted(listed - public):
            print(f"Inventory entry has no public investigation file: {path}")
        return 1
    print(f"All {len(public)} public investigation files are listed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
