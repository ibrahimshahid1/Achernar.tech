"""Shared destination checks for public-data intake CLIs, before any writes."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys

ROOT_ENV = "ACHERNAR_PUBLIC_DATA_ROOT"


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
        if _mount(target) == Path("/"):
            raise argparse.ArgumentTypeError("Use a verified data or scratch mount on node01, outside the OS disk")
    return target


def add_intake_root(parser: argparse.ArgumentParser) -> None:
    # A string default goes through the same argparse type check as --root.
    parser.add_argument(
        "--root", type=intake_root, default=os.environ.get(ROOT_ENV, ""),
        help=f"Existing dataset directory on the data host (default: ${ROOT_ENV}).",
    )
