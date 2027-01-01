"""Exercise the shared public CLI preflight without downloading any data."""
import argparse
from pathlib import Path

import pytest

from ml.data_pipeline import storage


def parser():
    cli = argparse.ArgumentParser()
    storage.add_intake_root(cli)
    return cli


def test_unconfigured_or_unmounted_intake_never_creates_local_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(storage.ROOT_ENV, raising=False)
    with pytest.raises(SystemExit):
        parser().parse_args([])
    assert not (tmp_path / "ml").exists()
    missing = tmp_path / "absent" / "public"
    link = tmp_path / "link"
    link.symlink_to(missing, target_is_directory=True)
    for target in (link, missing):
        with pytest.raises(SystemExit):
            parser().parse_args(["--root", str(target)])
    assert link.is_symlink() and not missing.parent.exists()


def test_mount_checks_use_resolved_path_for_both_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(storage.sys, "platform", "linux")
    monkeypatch.setattr(storage.socket, "gethostname", lambda: "node01.cluster")
    data = tmp_path.resolve() / "storage"
    data.mkdir()
    working = data / "public"
    working.mkdir()
    redirected = data / "other"
    redirected.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(storage, "_mount", lambda p: data if p.is_relative_to(data) else Path("/"))
    monkeypatch.setenv(storage.ROOT_ENV, str(working))
    assert parser().parse_args([]).root == working
    with pytest.raises(SystemExit):
        parser().parse_args(["--root", str(redirected)])
    monkeypatch.setenv(storage.ROOT_ENV, str(tmp_path))
    with pytest.raises(SystemExit):
        parser().parse_args([])
    assert parser().parse_args(["--root", str(working)]).root == working


def test_mac_rejects_local_override_even_with_compatibility_link(tmp_path, monkeypatch):
    monkeypatch.setattr(storage.sys, "platform", "darwin")
    parent = tmp_path / "repo"
    parent.mkdir()
    link = parent / "public"
    link.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv(storage.ROOT_ENV, str(link))
    with pytest.raises(SystemExit):
        parser().parse_args([])
    with pytest.raises(SystemExit):
        parser().parse_args(["--root", str(tmp_path)])
    assert list(parent.iterdir()) == [link]


def test_never_accept_an_existing_file(tmp_path, monkeypatch):
    file = tmp_path / "placeholder"
    file.write_text("keep")
    monkeypatch.setenv(storage.ROOT_ENV, str(file))
    with pytest.raises(SystemExit):
        parser().parse_args([])
    assert file.read_text() == "keep"


def test_data_intake_requires_private_new_destination_and_correct_drive(tmp_path, monkeypatch):
    vault = tmp_path.resolve() / "view"
    cipher = tmp_path.resolve() / "shared" / "encrypted"
    job = vault / "incoming" / "run"
    for path in (job, vault / "originals", cipher, cipher.parent / "other"):
        path.mkdir(parents=True)
    monkeypatch.setattr(storage.sys, "platform", "linux")
    monkeypatch.setattr(storage.socket, "gethostname", lambda: "node01")
    monkeypatch.setattr(storage, "DATA_MOUNT", vault)
    monkeypatch.setattr(storage, "CIPHER_DIR", cipher)
    monkeypatch.setattr(storage, "_mount", lambda p: vault if p.is_relative_to(vault) else cipher.parent)
    identities = {vault: [str(cipher), "fuse.gocryptfs"], cipher: ["/mnt/data", storage.DATA_UUID]}
    monkeypatch.setattr(storage, "_identity", lambda p, fields: identities[p])
    assert storage.intake_root(str(job)) == job
    for path in (vault, vault / "originals", job.parent, cipher, cipher.parent / "other"):
        with pytest.raises(argparse.ArgumentTypeError):
            storage.intake_root(str(path))
    for path in (vault, cipher):
        with monkeypatch.context() as ctx:
            ctx.setitem(identities, path, ["wrong"])
            with pytest.raises(argparse.ArgumentTypeError):
                storage.intake_root(str(job))
    monkeypatch.setattr(storage, "_mount", lambda p: Path("/home"))
    with pytest.raises(argparse.ArgumentTypeError):
        storage.intake_root(str(job))
