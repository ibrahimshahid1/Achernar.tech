"""Allocate a unique Achernar experiment directory on the node01 SSD."""

import argparse
import os
import re
import shutil
import socket
from pathlib import Path

ROOT = Path("/scratch/achernar_ml_runs")


def storage_root():
    override = os.environ.get("ACHERNAR_ML_RUNS")
    if override:
        return Path(override)
    if socket.gethostname().split(".", 1)[0] != "node01":
        raise ValueError("Run on node01, or set ACHERNAR_ML_RUNS to its verified mount")
    return ROOT


def allocate(root: Path, family: str, name: str, *, minimum_gib: int = 0) -> Path:
    """Reserve a new container. A second writer with the same name fails."""
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", family):
        raise ValueError("Expected a short lower-case experiment family")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,119}", name):
        raise ValueError("Expected one run name, without path separators")
    if not root.is_absolute() or not root.is_dir() or root != root.resolve():
        raise ValueError("Expected an existing absolute storage directory without symlinks")
    if minimum_gib < 0 or shutil.disk_usage(root).free < minimum_gib * 2**30:
        raise ValueError("Invalid or unavailable minimum free space")
    parent = root / f"achernar-{family}-runs"
    parent.mkdir(mode=0o700, exist_ok=True)
    if parent.is_symlink() or parent.stat().st_dev != root.stat().st_dev:
        raise ValueError("Run family must stay on the storage filesystem")
    target = parent / name
    target.mkdir(mode=0o700)
    return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", help="bge, fqe, coc or another short family")
    cli.add_argument("name", help="A unique directory name, usually prefixed with the issue ID")
    cli.add_argument("--minimum-gib", type=int, default=0, help="Check free space without reserving blocks")
    args = cli.parse_args()
    try:
        print(allocate(storage_root(), args.family, args.name, minimum_gib=args.minimum_gib))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
