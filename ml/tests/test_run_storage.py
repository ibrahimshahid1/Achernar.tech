from pathlib import Path

import pytest

from ml import run_storage as store


def test_host_and_explicit_mount(monkeypatch, tmp_path):
    monkeypatch.delenv("ACHERNAR_ML_RUNS", raising=False)
    monkeypatch.setattr(store.socket, "gethostname", lambda: "node01.cluster")
    assert store.storage_root() == Path("/scratch/achernar_ml_runs")
    monkeypatch.setattr(store.socket, "gethostname", lambda: "node04")
    with pytest.raises(ValueError):
        store.storage_root()
    monkeypatch.setenv("ACHERNAR_ML_RUNS", str(tmp_path.resolve()))
    assert store.storage_root() == tmp_path.resolve()


def test_allocate_once(tmp_path):
    base = tmp_path.resolve()
    result = store.allocate(base, "fqe", "ibr78-check.1")
    assert result == base / "achernar-fqe-runs" / "ibr78-check.1"
    assert result.is_dir() and not list(result.iterdir())
    with pytest.raises(FileExistsError):
        store.allocate(base, "fqe", result.name)
    with pytest.raises(ValueError):
        store.allocate(base, "bge", "large", minimum_gib=10**12)
    assert not (base / "achernar-bge-runs").exists()


@pytest.mark.parametrize("family,name", [("coc", "../a"), ("a/b", "t"), ("..", "t"), ("bge", ".")])
def test_reject_escape(family, name, tmp_path):
    with pytest.raises(ValueError):
        store.allocate(tmp_path.resolve(), family, name)


def test_missing_mount_and_redirect(tmp_path):
    base = tmp_path.resolve()
    with pytest.raises(ValueError):
        store.allocate(base / "missing", "coc", "a")
    (base / "achernar-coc-runs").symlink_to(base, target_is_directory=True)
    with pytest.raises(ValueError):
        store.allocate(base, "coc", "a")
    assert not (base / "a").exists()
