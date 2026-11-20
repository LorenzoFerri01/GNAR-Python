import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gnar.datasets as ds
from gnar import KappaGNAR

REPO_RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _fake_raw() -> bytes:
    # 5 pages: 0-1-2 triangle, 2-3 link, page 4 isolated; 3 days
    raw = {
        "edges": [[0, 1], [0, 2], [1, 2], [2, 3]],
        "weights": [1, 4, 2, 1],
        "node_ids": {"Alpha": 0, "Beta": 1, "Gamma": 2, "Delta": 3, "Epsilon": 4},
        "time_periods": 3,
    }
    for t, (day, y) in enumerate([(30, [1, 2, 3, 4, 5]), (31, [0, 2, 4, 6, 8]), (1, [7, 7, 7, 7, 7])]):
        raw[str(t)] = {"index": t, "year": 2020, "month": 12 if day > 1 else 1, "day": day, "y": y}
    raw["2"]["year"] = 2021
    return json.dumps(raw).encode()


@pytest.fixture
def fake(monkeypatch, tmp_path):
    content = _fake_raw()
    monkeypatch.setattr(ds, "WIKIMATHS_SHA256", hashlib.sha256(content).hexdigest())
    return tmp_path, content


def _write(folder: Path, content: bytes) -> None:
    (folder / "wikimaths").mkdir(parents=True, exist_ok=True)
    (folder / "wikimaths" / ds.WIKIMATHS_FILE).write_bytes(content)


class TestLoad:

    def test_parse(self, fake):
        folder, content = fake
        _write(folder, content)
        wm = ds.load_wikimaths(folder, download=False)
        assert list(wm.names) == ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
        assert list(wm.visits.index) == list(pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-01"]))
        np.testing.assert_array_equal(wm.visits.iloc[1], [0, 2, 4, 6, 8])
        assert list(wm.edges.columns) == ["source", "target", "weight"]
        assert wm.edges.iloc[1].tolist() == ["Alpha", "Gamma", 4]
        assert (folder / "wikimaths" / "SOURCE.json").exists()
        assert json.loads((folder / "wikimaths" / "SOURCE.json").read_text())["upstream_commit"] == ds.WIKIMATHS_COMMIT

    def test_adjacency(self, fake):
        folder, content = fake
        _write(folder, content)
        wm = ds.load_wikimaths(folder, download=False)
        A, names = wm.adjacency()
        assert list(names) == ["Alpha", "Beta", "Gamma", "Delta"]          # isolated page dropped
        dense = A.toarray()
        np.testing.assert_array_equal(dense, dense.T)
        assert set(np.unique(dense)) == {0.0, 1.0} and np.all(np.diag(dense) == 0)
        np.testing.assert_array_equal(dense.sum(axis=1), [2, 2, 3, 1])
        K = KappaGNAR(A, alpha=0.3, b=0.4, kappa=0.5)                        # valid input for the models
        assert K.is_stationary()
        A_all, names_all = wm.adjacency(largest_component=False)
        assert list(names_all) == list(names)                                  # isolated pages are always removed

    def test_checksum_mismatch_raises(self, fake):
        folder, content = fake
        _write(folder, content + b" ")
        with pytest.raises(ValueError, match="checksum"):
            ds.load_wikimaths(folder, download=False)

    def test_missing_without_download(self, fake):
        folder, _ = fake
        with pytest.raises(FileNotFoundError):
            ds.load_wikimaths(folder, download=False)

    def test_download(self, fake, monkeypatch):
        folder, content = fake
        calls = []

        def fake_urlopen(url, timeout):
            calls.append(url)
            return io.BytesIO(content)

        monkeypatch.setattr(ds.urllib.request, "urlopen", fake_urlopen)
        wm = ds.load_wikimaths(folder)
        assert calls == [ds.WIKIMATHS_URL] and ds.WIKIMATHS_COMMIT in calls[0]
        assert wm.visits.shape == (3, 5)
        ds.load_wikimaths(folder)                                              # cached: no second download
        assert len(calls) == 1

    def test_download_with_bad_checksum_is_not_saved(self, fake, monkeypatch):
        folder, content = fake
        monkeypatch.setattr(ds.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(content + b"tampered"))
        with pytest.raises(ValueError, match="Checksum mismatch"):
            ds.load_wikimaths(folder)
        assert list((folder / "wikimaths").glob("*")) == []

    def test_default_data_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GNAR_DATA_DIR", str(tmp_path))
        assert ds.default_data_dir() == tmp_path


@pytest.mark.skipif(not (REPO_RAW / "wikimaths" / ds.WIKIMATHS_FILE).exists(), reason="raw WikiMaths file not cached")
def test_real_cached_file():
    wm = ds.load_wikimaths(REPO_RAW, download=False)
    assert wm.visits.shape == (731, 1068)
    assert wm.visits.index[0] == pd.Timestamp("2019-03-16") and wm.visits.index[-1] == pd.Timestamp("2021-03-15")
    assert len(wm.edges) == 27079
    A, names = wm.adjacency()
    assert A.shape == (1068, 1068) and A.nnz == 2 * 27079
