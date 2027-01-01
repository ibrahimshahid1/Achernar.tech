"""Shared destination checks for public-data intake CLIs, before any writes."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT_ENV = "ACHERNAR_PUBLIC_DATA_ROOT"
DATA_MOUNT = Path.home() / ".local/share/achernar/datasets"
CIPHER_DIR = Path("/mnt/data/achernar_datasets")
DATA_UUID = "F2B83628B835EBAB"


def _identity(path: Path, fields: str) -> list[str]:
    try:
        return subprocess.check_output(
            ["findmnt", "-n", "-T", str(path), "-o", fields], text=True,
        ).split()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise argparse.ArgumentTypeError("Cannot verify the node01 Data mount") from exc


def _check_node(target: Path) -> None:
    mount = _mount(target)
    if target.is_relative_to(DATA_MOUNT):
        incoming = DATA_MOUNT / "incoming"
        if (mount != DATA_MOUNT or incoming not in target.parents
                or _identity(mount, "SOURCE,FSTYPE") != [str(CIPHER_DIR), "fuse.gocryptfs"]
                or _identity(CIPHER_DIR, "TARGET,UUID") != ["/mnt/data", DATA_UUID]):
            raise argparse.ArgumentTypeError(
                "Use a fresh incoming subdirectory on the verified encrypted Data mount"
            )
    elif target.is_relative_to(CIPHER_DIR.parent) or mount == Path("/"):
        raise argparse.ArgumentTypeError("Use encrypted Data intake or a verified node01 scratch mount")


def _mount(path: Path) -> Path:
    """Find the containing filesystem after resolving links."""
    while not path.is_mount() and path != path.parent:
        path = path.parent
    return path


def intake_root(value: str) -> Path:
    if not value:
        raise argparse.ArgumentTypeError(
            f"Run intake on node01 with --root or {ROOT_ENV} set to the verified dataset directory"
        )
    candidate = Path(value).expanduser()
    try:
        # Never create the target of a dangling compatibility link or missing mount.
        target = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise argparse.ArgumentTypeError(
            f"Dataset destination {candidate} is unavailable. Verify the external volume or node01 storage."
        ) from exc
    if not target.is_dir():
        raise argparse.ArgumentTypeError(f"{candidate} is not a dataset directory")
    if sys.platform == "darwin":
        mount = _mount(target)
        if (mount.parent != Path("/Volumes") or mount.stat().st_dev == Path.home().stat().st_dev):
            raise argparse.ArgumentTypeError("Keep dataset payloads off the Mac. Run intake on node01.")
    elif socket.gethostname().split(".", 1)[0] == "node01":
        _check_node(target)
    return target


def add_intake_root(parser: argparse.ArgumentParser) -> None:
    # A string default goes through the same argparse type check as --root.
    parser.add_argument(
        "--root", type=intake_root, default=os.environ.get(ROOT_ENV, ""),
        help=f"Existing dataset directory on the data host (default: ${ROOT_ENV}).",
    )
