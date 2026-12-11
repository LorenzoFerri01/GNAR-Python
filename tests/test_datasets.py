import hashlib
import io
import gzip
import json
import tarfile
import zipfile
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


# ----------------------------------------------------------------------------------------------------------------------
# BTS flights
# ----------------------------------------------------------------------------------------------------------------------

def _fake_bts_zip(year: int, month: int) -> bytes:
    """One month with 2 days: AAA-BBB flown 8 times (4 each way), BBB-CCC twice, DDD-EEE once; one cancelled flight."""
    header = ",".join(f'"{c}"' for c in ["Year", "FlightDate", "Reporting_Airline", "Tail_Number", "Origin",
                                          "OriginCityName", "OriginState", "Dest", "DestCityName", "DestState",
                                          "CRSDepTime", "DepDelay", "ArrDelay", "Cancelled", "Diverted",
                                          "Distance", ""])
    city = {"AAA": ("Aville, AA", "AA"), "BBB": ("Bville, BB", "BB"), "CCC": ("Cville, CC", "CC"),
            "DDD": ("Dville, DD", "DD"), "EEE": ("Eville, EE", "EE")}
    rows = []

    def add(day, o, d, dep, cancelled=0):
        dd = "" if cancelled else f"{dep:.2f}"
        rows.append(f'{year},{year}-{month:02d}-{day:02d},"XX","N1","{o}","{city[o][0]}","{city[o][1]}","{d}",'
                    f'"{city[d][0]}","{city[d][1]}","0800",{dd},{dd},{cancelled:.2f},0.00,100.00,')

    for day in (1, 2):
        add(day, "AAA", "BBB", 10.0)
        add(day, "AAA", "BBB", 20.0)
        add(day, "BBB", "AAA", -5.0)
        add(day, "BBB", "AAA", 0.0, cancelled=1 if day == 2 else 0)
    add(1, "BBB", "CCC", 30.0)
    add(2, "CCC", "BBB", 1.0)
    add(1, "DDD", "EEE", 2.0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_{year}_{month}.csv",
                   header + "\n" + "\n".join(rows) + "\n")
        z.writestr("readme.html", "<html></html>")
    return buf.getvalue()


@pytest.fixture
def fake_bts(monkeypatch, tmp_path):
    content = _fake_bts_zip(2023, 1)
    monkeypatch.setattr(ds, "BTS_SHA256", {(2023, 1): hashlib.sha256(content).hexdigest()})
    folder = tmp_path / "bts_ontime"
    folder.mkdir()
    (folder / ds.BTS_FILE_TEMPLATE.format(year=2023, month=1)).write_bytes(content)
    return tmp_path, content


class TestFlights:

    def test_parse(self, fake_bts):
        folder, _ = fake_bts
        fl = ds.load_flights([(2023, 1)], folder, download=False)
        assert len(fl.flights) == 11
        assert list(fl.dates) == list(pd.to_datetime(["2023-01-01", "2023-01-02"]))
        assert fl.flights["cancelled"].sum() == 1 and fl.flights["dep_delay"].isna().sum() == 1
        assert fl.airports.loc["CCC", "city"] == "Cville, CC"
        assert list(fl.airports.index) == ["AAA", "BBB", "CCC", "DDD", "EEE"]
        src = json.loads((folder / "bts_ontime" / "SOURCE.json").read_text())
        assert src["files"][ds.BTS_FILE_TEMPLATE.format(year=2023, month=1)]["pinned"]

    def test_daily_delay(self, fake_bts):
        fl = ds.load_flights([(2023, 1)], fake_bts[0], download=False)
        delay, count = fl.daily_delay(["AAA", "BBB", "CCC"])
        np.testing.assert_allclose(delay["AAA"], [15.0, 15.0])
        np.testing.assert_allclose(delay["BBB"], [(-5.0 + 0.0 + 30.0) / 3, -5.0])     # cancelled flight excluded
        assert np.isnan(delay.loc["2023-01-01", "CCC"]) and delay.loc["2023-01-02", "CCC"] == 1.0
        assert count["BBB"].tolist() == [3, 1] and count["CCC"].tolist() == [0, 1]
        dep = fl.daily_departures()
        assert dep.loc[(pd.Timestamp("2023-01-02"), "BBB")].tolist() == [2, 1]

    def test_routes_and_adjacency(self, fake_bts):
        fl = ds.load_flights([(2023, 1)], fake_bts[0], download=False)
        r = fl.routes()
        assert r.iloc[0].tolist() == ["AAA", "BBB", 8]
        assert set(map(tuple, r[["a", "b"]].to_numpy())) == {("AAA", "BBB"), ("BBB", "CCC"), ("DDD", "EEE")}
        weeks = 2 / 7
        A, names = fl.adjacency(min_flights_per_week=2 / weeks)                       # routes with >= 2 flights
        assert list(names) == ["AAA", "BBB", "CCC"]                                   # DDD-EEE is a smaller component
        np.testing.assert_array_equal(A.toarray(), [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        A, names = fl.adjacency(min_flights_per_week=3 / weeks)
        assert list(names) == ["AAA", "BBB"]
        A, names = fl.adjacency(min_flights_per_week=1 / weeks, largest_component=False)
        assert list(names) == ["AAA", "BBB", "CCC", "DDD", "EEE"]
        A, names = fl.adjacency(min_flights_per_week=1 / weeks, airports=["AAA", "CCC", "DDD"])
        assert A.shape == (0, 0) or list(names) == []                                  # no route among them

    def test_checksum_mismatch_raises(self, fake_bts):
        folder, content = fake_bts
        (folder / "bts_ontime" / ds.BTS_FILE_TEMPLATE.format(year=2023, month=1)).write_bytes(content + b" ")
        with pytest.raises(ValueError, match="checksum"):
            ds.load_flights([(2023, 1)], folder, download=False)

    def test_missing_without_download(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ds.load_flights([(2023, 1)], tmp_path, download=False)

    def test_download_and_unpinned_month(self, monkeypatch, tmp_path):
        pinned, unpinned = _fake_bts_zip(2023, 1), _fake_bts_zip(2022, 12)
        monkeypatch.setattr(ds, "BTS_SHA256", {(2023, 1): hashlib.sha256(pinned).hexdigest()})
        calls = []

        def fake_urlopen(url, timeout):
            calls.append(url)
            return io.BytesIO(pinned if "2023_1." in url else unpinned)

        monkeypatch.setattr(ds.urllib.request, "urlopen", fake_urlopen)
        with pytest.warns(UserWarning, match="No pinned checksum"):
            fl = ds.load_flights([(2022, 12), (2023, 1)], tmp_path)
        assert len(calls) == 2 and len(fl.flights) == 22
        files = json.loads((tmp_path / "bts_ontime" / "SOURCE.json").read_text())["files"]
        name = ds.BTS_FILE_TEMPLATE.format(year=2022, month=12)
        assert not files[name]["pinned"] and files[name]["sha256"] == hashlib.sha256(unpinned).hexdigest()
        (tmp_path / "bts_ontime" / name).write_bytes(unpinned + b" ")                 # recorded checksum is enforced
        with pytest.raises(ValueError, match="recorded"):
            ds.load_flights([(2022, 12)], tmp_path, download=False)

    def test_download_with_bad_pinned_checksum_is_not_saved(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ds, "BTS_SHA256", {(2023, 1): "0" * 64})
        monkeypatch.setattr(ds.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(_fake_bts_zip(2023, 1)))
        with pytest.raises(ValueError, match="Checksum mismatch"):
            ds.load_flights([(2023, 1)], tmp_path)
        assert list((tmp_path / "bts_ontime").glob("*.zip")) == []


# ----------------------------------------------------------------------------------------------------------------------
# Bluesky
# ----------------------------------------------------------------------------------------------------------------------

def _post(uid, date, reply=False, repost=False):
    return {"post_id": 1, "user_id": uid, "instance": "x", "date": date, "text": "t", "langs": None,
            "reply_to": 7 if reply else None, "repost_from": 9 if repost else None, "quotes": None}


def _fake_bluesky(folder: Path) -> None:
    """Users 0-4. User 1: 2 originals + 1 reply on 2024-01-01, 1 repost on 2024-01-03. User 2: one original on
    2024-01-02 and a malformed line. User 4: one reply on 2024-01-03. Follows: 0->1, 1->0, 1->2, 2->3, 3->3 (self)."""
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        1: [_post(1, 202401010930), _post(1, 202401012359), _post(1, 202401011200, reply=True),
            _post(1, 202401030000, repost=True)],
        2: [_post(2, 202401021000)],
        4: [_post(4, 202401030800, reply=True)],
    }
    with tarfile.open(folder / "user_posts.tar.gz", "w:gz") as tar:
        d = tarfile.TarInfo("user_posts"); d.type = tarfile.DIRTYPE; tar.addfile(d)
        for uid, posts in files.items():
            lines = "\n".join(json.dumps(p) for p in posts) + "\n"
            if uid == 2:
                lines += "{not json\n"
            data = lines.encode()
            info = tarfile.TarInfo(f"user_posts/{uid}.jsonl"); info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with gzip.open(folder / "followers.csv.gz", "wt") as fh:
        fh.write("0,1\n1,0\n1,2\n2,3\n3,3\n")


@pytest.fixture
def fake_bluesky(monkeypatch, tmp_path):
    folder = tmp_path / "bluesky"
    _fake_bluesky(folder)
    monkeypatch.setattr(ds, "BLUESKY_SHA256", {n: ds._sha256(folder / n) for n in ds.BLUESKY_FILES})
    return tmp_path


class TestBluesky:

    def test_counts(self, fake_bluesky):
        bs = ds.load_bluesky(fake_bluesky, download=False, progress=False)
        assert list(bs.dates) == list(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
        assert bs.n_users == 5
        np.testing.assert_array_equal(bs.counts["original"].toarray()[1:3], [[2, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(bs.counts["reply"].toarray()[[1, 4]], [[1, 0, 0], [0, 0, 1]])
        np.testing.assert_array_equal(bs.counts["repost"].toarray()[1], [0, 0, 1])
        np.testing.assert_array_equal(bs.activity().toarray()[1], [3, 0, 0])            # reposts excluded by default
        assert bs.build["posts"] == 6 and bs.build["unparseable_lines"] == 1
        assert bs.build["posts_with_another_user_id"] == 0 and bs.build["self_follows_dropped"] == 1
        assert bs.follows.nnz == 4 and bs.follows[0, 1] == 1 and bs.follows[1, 0] == 1 and bs.follows[2, 1] == 0
        assert (fake_bluesky / "bluesky" / "SOURCE.json").exists()

    def test_adjacency(self, fake_bluesky):
        bs = ds.load_bluesky(fake_bluesky, download=False, progress=False)
        A, ids, info = bs.adjacency([0, 1, 2, 4])
        assert list(ids) == [0, 1, 2]                                                    # user 4 is isolated
        np.testing.assert_array_equal(A.toarray(), [[0, 1, 0], [1, 0, 1], [0, 1, 0]])   # mutual follow -> one edge
        assert info == {"users": 4, "directed_edges": 3, "undirected_edges": 2, "isolated": 1, "largest_component": 3}

    def test_derived_files_are_reused(self, fake_bluesky, monkeypatch):
        ds.load_bluesky(fake_bluesky, download=False, progress=False)
        monkeypatch.setattr(ds, "build_bluesky_counts", lambda *a, **k: pytest.fail("rebuilt"))
        bs = ds.load_bluesky(fake_bluesky, download=False, progress=False)
        assert bs.counts["original"].sum() == 3

    def test_rebuilt_when_raw_checksum_changes(self, fake_bluesky, monkeypatch):
        ds.load_bluesky(fake_bluesky, download=False, progress=False)
        monkeypatch.setitem(ds.BLUESKY_SHA256, "followers.csv.gz", "0" * 64)
        with pytest.raises(ValueError, match="pinned checksum"):
            ds.load_bluesky(fake_bluesky, download=False, progress=False)

    def test_missing_without_download(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ds.load_bluesky(tmp_path, download=False, progress=False)


# ----------------------------------------------------------------------------------------------------------------------
# Gowalla
# ----------------------------------------------------------------------------------------------------------------------

def _gz(text: str) -> bytes:
    return gzip.compress(text.encode())


@pytest.fixture
def fake_gowalla(monkeypatch, tmp_path):
    # users 0-1-2 triangle, 2-3 link, 4-5 link (a second component); every friendship listed both ways, plus a self-loop
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3), (4, 5)]
    edges = "".join(f"{a}\t{b}\n{b}\t{a}\n" for a, b in pairs) + "3\t3\n"
    checkins = ("0\t2010-01-04T00:00:00Z\t1.0\t2.0\t10\n"         # Monday of week 0
                "0\t2010-01-10T23:59:59Z\t1.0\t2.0\t10\n"         # Sunday of week 0
                "1\t2010-01-11T00:00:00Z\t1.0\t2.0\t11\n"         # week 1
                "3\t2010-01-20T12:00:00Z\t1.0\t2.0\t12\n"         # week 2
                "5\t2010-01-03T23:59:59Z\t1.0\t2.0\t13\n")        # before the window
    files = dict(zip(ds.GOWALLA_FILES, (_gz(edges), _gz(checkins))))
    monkeypatch.setattr(ds, "GOWALLA_SHA256", {n: hashlib.sha256(b).hexdigest() for n, b in files.items()})
    (tmp_path / "gowalla").mkdir()
    for n, b in files.items():
        (tmp_path / "gowalla" / n).write_bytes(b)
    return tmp_path


class TestGowalla:

    def test_parse(self, fake_gowalla):
        g = ds.load_gowalla(fake_gowalla, download=False)
        assert g.n_users == 6
        np.testing.assert_array_equal(g.edges, [[0, 1], [0, 2], [1, 2], [2, 3], [4, 5]])
        assert len(g.checkin_user) == 5 and g.checkin_time.dtype == np.dtype("datetime64[s]")
        assert (fake_gowalla / "gowalla" / "SOURCE.json").exists()
        assert (fake_gowalla / "gowalla" / "derived" / "checkins.npz").exists()
        g2 = ds.load_gowalla(fake_gowalla, download=False)                   # from the derived file
        np.testing.assert_array_equal(g2.checkin_time, g.checkin_time)

    def test_adjacency(self, fake_gowalla):
        g = ds.load_gowalla(fake_gowalla, download=False)
        A, ids = g.adjacency()
        assert list(ids) == [0, 1, 2, 3]
        dense = A.toarray()
        np.testing.assert_array_equal(dense, dense.T)
        np.testing.assert_array_equal(dense.sum(axis=1), [2, 2, 3, 1])
        A_all, ids_all = g.adjacency(largest_component=False)
        assert list(ids_all) == [0, 1, 2, 3, 4, 5]
        A_sub, ids_sub = g.adjacency(users=[3, 1, 0], largest_component=False)   # 3 is isolated among these
        assert list(ids_sub) == [0, 1] and A_sub.nnz == 2

    def test_weekly_counts(self, fake_gowalla):
        g = ds.load_gowalla(fake_gowalla, download=False)
        C, weeks = g.weekly_counts("2010-01-04", 3)
        assert C.shape == (3, 6)
        np.testing.assert_array_equal(C.toarray()[:, [0, 1, 3, 5]], [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
        assert list(weeks) == list(pd.to_datetime(["2010-01-04", "2010-01-11", "2010-01-18"]))
        with pytest.raises(ValueError, match="Monday"):
            g.weekly_counts("2010-01-05", 3)

    def test_checksum_mismatch_raises(self, fake_gowalla):
        p = fake_gowalla / "gowalla" / ds.GOWALLA_FILES[0]
        p.write_bytes(p.read_bytes() + b" ")
        with pytest.raises(ValueError, match="checksum"):
            ds.load_gowalla(fake_gowalla, download=False)

    def test_missing_without_download(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ds.load_gowalla(tmp_path, download=False)


@pytest.mark.skipif(not all((REPO_RAW / "gowalla" / n).exists() for n in ds.GOWALLA_FILES),
                    reason="raw Gowalla files not cached")
def test_real_gowalla():
    g = ds.load_gowalla(REPO_RAW, download=False)
    assert g.n_users == 196_591 and len(g.edges) == 950_327
    A, ids = g.adjacency()
    assert A.shape == (196_591, 196_591) and A.nnz == 2 * 950_327
    assert int(A.sum(axis=1).max()) == 14_730
