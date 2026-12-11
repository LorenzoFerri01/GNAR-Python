"""
Real-world network time series datasets.

Raw files are downloaded once from a pinned upstream version, verified against a SHA-256 checksum, and cached unmodified
(together with a SOURCE.json provenance file), so that any preprocessing can always restart from the original data.
"""
from __future__ import annotations

import hashlib
import json
import os
import collections
import tarfile
import time
import tempfile
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

WIKIMATHS_COMMIT = "d409d6fb290f3a4f856304d0d6eed95d256ac2f2"
WIKIMATHS_FILE = "wikivital_mathematics.json"
WIKIMATHS_URL = ("https://raw.githubusercontent.com/benedekrozemberczki/pytorch_geometric_temporal/"
                 f"{WIKIMATHS_COMMIT}/dataset/{WIKIMATHS_FILE}")
WIKIMATHS_SHA256 = "eb2196bd8ff033bc0518bc070301f249438025a60bd4db2463052d63ce323d0a"


def default_data_dir() -> Path:
    """Directory where raw datasets are cached: $GNAR_DATA_DIR if set, otherwise ~/.cache/gnar."""
    return Path(os.environ.get("GNAR_DATA_DIR", Path.home() / ".cache" / "gnar"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, target: Path, sha256: str) -> None:
    """Download url to target atomically, verifying the checksum before the file is put in place."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1 << 20):
                tmp.write(chunk)
    if _sha256(tmp_path) != sha256:
        tmp_path.unlink()
        raise ValueError(f"Checksum mismatch for the file downloaded from {url}; it was not saved.")
    tmp_path.replace(target)


@dataclass
class WikiMaths:
    """
    The WikiMaths dataset, unprocessed.

    Attributes:
        visits (pd.DataFrame): Raw daily visit counts, shape (731, 1068), indexed by date (2019-03-16 to 2021-03-15),
            one column per Wikipedia page (page names as column labels, in the original node order).
        edges (pd.DataFrame): Raw hyperlink pairs, exactly as in the source file: columns source, target (page names) and
            weight (number of links). The upstream file is undirected: each linked pair appears once, with the smaller
            node index first, so the direction of the links is not available.
        source (dict): Provenance: URL, upstream commit, checksum and reference.
    """
    visits: pd.DataFrame
    edges: pd.DataFrame
    source: dict = field(repr=False)

    @property
    def names(self) -> pd.Index:
        return self.visits.columns

    def adjacency(self, largest_component: bool = True) -> tuple[sp.csr_array, pd.Index]:
        """
        Binary undirected adjacency matrix built from the hyperlink pairs (weights are ignored, self-loops dropped).

        Parameters:
            largest_component (bool): Keep only the largest connected component (which also removes isolated pages).

        Returns:
            (A, names): the CSR adjacency matrix and the page names of its rows/columns, in the original node order.
            Use visits[names] to select the matching time series.
        """
        idx = pd.Series(np.arange(len(self.names)), index=self.names)
        src, dst = idx[self.edges["source"]].to_numpy(), idx[self.edges["target"]].to_numpy()
        keep = src != dst
        n = len(self.names)
        W = sp.csr_array((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(n, n))
        W.data[:] = 1.0                                     # duplicates were summed: back to binary
        A = sp.csr_array(((W + W.T) > 0).astype(float))
        nodes = np.arange(n)
        if largest_component:
            _, labels = connected_components(A, directed=False)
            nodes = np.flatnonzero(labels == np.bincount(labels).argmax())
        else:
            nodes = nodes[np.asarray(A.sum(axis=1)).ravel() > 0]
        A = A[nodes][:, nodes].tocsr()
        A.eliminate_zeros()
        return A, self.names[nodes]


def load_wikimaths(data_dir: str | os.PathLike | None = None, download: bool = True) -> WikiMaths:
    """
    Load the WikiMaths dataset (Rozemberczki et al., 2021, PyTorch Geometric Temporal): 1,068 Wikipedia articles on
    vital mathematics topics, the (undirected) hyperlinks between them, and their daily visit counts from 2019-03-16 to
    2021-03-15.

    The raw JSON file is taken from a pinned commit of the upstream repository, cached unmodified in
    data_dir/wikimaths/ together with a SOURCE.json provenance file, and verified against its SHA-256 checksum on every
    load. Nothing is transformed: visits are raw counts and edges are the raw weighted link pairs.

    Parameters:
        data_dir: Cache directory. Defaults to $GNAR_DATA_DIR or ~/.cache/gnar.
        download (bool): Download the file if it is not cached. Defaults to True.
    """
    folder = Path(data_dir if data_dir is not None else default_data_dir()) / "wikimaths"
    path = folder / WIKIMATHS_FILE
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} not found and download=False.")
        _download(WIKIMATHS_URL, path, WIKIMATHS_SHA256)
    elif _sha256(path) != WIKIMATHS_SHA256:
        raise ValueError(f"{path} does not match the expected checksum: the cached raw file was modified or corrupted.")

    source = {
        "dataset": "WikiMaths (Wikipedia vital mathematics articles): hyperlink graph and daily page visits",
        "url": WIKIMATHS_URL,
        "upstream_repository": "https://github.com/benedekrozemberczki/pytorch_geometric_temporal (MIT licence)",
        "upstream_commit": WIKIMATHS_COMMIT,
        "sha256": WIKIMATHS_SHA256,
        "reference": "Rozemberczki et al. (2021), PyTorch Geometric Temporal: Spatiotemporal Signal Processing with "
                     "Neural Machine Learning Models, CIKM 2021",
        "notes": "Page-view data originate from Wikipedia (Wikimedia pageviews).",
    }
    provenance = folder / "SOURCE.json"
    if not provenance.exists():
        provenance.write_text(json.dumps({**source, "file": WIKIMATHS_FILE}, indent=2))

    with open(path) as fh:
        raw = json.load(fh)
    node_ids = raw["node_ids"]
    names = [None] * len(node_ids)
    for name, i in node_ids.items():
        names[i] = name
    if any(n is None for n in names):
        raise ValueError("The node ids in the raw file are not a permutation of 0..N-1.")
    T = int(raw["time_periods"])
    entries = [raw[str(t)] for t in range(T)]
    if [e["index"] for e in entries] != list(range(T)):
        raise ValueError("The time entries in the raw file are not in order.")
    dates = pd.to_datetime([f"{e['year']}-{e['month']:02d}-{e['day']:02d}" for e in entries])
    visits = pd.DataFrame(np.array([e["y"] for e in entries]), index=pd.DatetimeIndex(dates, name="date"),
                          columns=pd.Index(names, name="page"))
    edge_array = np.asarray(raw["edges"])
    edges = pd.DataFrame({"source": np.asarray(names, dtype=object)[edge_array[:, 0]],
                          "target": np.asarray(names, dtype=object)[edge_array[:, 1]],
                          "weight": np.asarray(raw["weights"])})
    return WikiMaths(visits=visits, edges=edges, source=source)


# ----------------------------------------------------------------------------------------------------------------------
# US domestic flights: BTS Reporting Carrier On-Time Performance
# ----------------------------------------------------------------------------------------------------------------------

BTS_URL_TEMPLATE = ("https://transtats.bts.gov/PREZIP/"
                    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")
BTS_FILE_TEMPLATE = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
BTS_DEFAULT_MONTHS = tuple((y, m) for y in (2023, 2024) for m in range(1, 13))

# SHA-256 of the monthly files as downloaded on 2026-11-20. BTS does not version its files and occasionally re-uploads
# them, so these pin the exact copy our analyses use: a mismatch means the cached or upstream file has changed.
BTS_SHA256: dict[tuple[int, int], str] = {
    (2023, 1): "327924faa362d360747e9e4cf37f461c877441916321754f1789fadd61fd403a",
    (2023, 2): "bfa6eb7bebb53f10603110aa11bdebf00a89f51d870b331f6565181bb943ddbf",
    (2023, 3): "1a61dce7c50e5c4f074ebff69a833840f4c6be4e71d4a4707be540ace9e6d58b",
    (2023, 4): "adf3ecf6e3763a55c2acfc1fcf1c0ee0ac5a7ca079cb16cf15be5e39b921f7b4",
    (2023, 5): "aec2e926b11e55f88dd0ac48b649492048b4eba0983f1a564e746546568185b4",
    (2023, 6): "67dc6b993ba2e7c2175a874da7a8fbf12081c23c87523c0a5cd7d2f3e50450a1",
    (2023, 7): "b1b73635dcb2add363bb001d95c3f951e0ce4fc32130cbc76b565a531ced2146",
    (2023, 8): "d374aa3ec2b844d47c675d17cf71f2ade0af07b20670f9b8a2c6c1f5fe5d57bd",
    (2023, 9): "4e7bc3f76857accd1d4e493f03fb5ba2c1f68e82496cf16fd61addf4d8464cfa",
    (2023, 10): "a92cc51c6bb1e7fcf2732e27ac36ebbc92293acf8e3c0b33126abe28698ecf51",
    (2023, 11): "9ad54595568704a1cb7d821908611c220cf36da4d9a5ccea03b4deb9053b5025",
    (2023, 12): "c8391a3f06749b6ee4dec493fb7974f398b9d066a4e731c4cbb8932eddb774ce",
    (2024, 1): "fe089b45523f9d4ac0ccd0e176a543d274e914ee5ae5bd384dbaafc7dc06ebfd",
    (2024, 2): "8463683d100504a97847497d2f2281008fd9add9639bf7436a9747032df15f9a",
    (2024, 3): "e2c5021406f480e813a52a2ed795c251eb1169613da6a416daf88236db8c9013",
    (2024, 4): "d8b1e88626a7375d351962917fe5ec132660c1636dc8b91f778627c769e0e15a",
    (2024, 5): "03e4ae26c2d1247de02d0b9a4d87160f8021718abf475a1421de9c45b7d68b04",
    (2024, 6): "4f329439fd6892aaf89b32908191b2a007e70f775e2551181a22e704ef28a0ab",
    (2024, 7): "4d992fee134137b3fa43094d7e8cf4a8e6feaa6a422cffb4063f1ed6c7f3f731",
    (2024, 8): "58d651379af90cc44635657e95fe098567ff954046aec21d6d2cd18424a317f9",
    (2024, 9): "c0df7503b0050ca46099dab1edfffa33464a0a1031ad712c542af6a4ecece24c",
    (2024, 10): "a417136d6c1663736437dfeeacefa5b93b82e9db322c863c2f57b19bdd3f04fb",
    (2024, 11): "26b6e89e7c1f66163a412380c743c648eb470a9017074de4efbd209f1e09860a",
    (2024, 12): "a324577aa76d1f0aa36239f8010b6b5270fea0ff5ac846177753b76a42c5d01c",
}

BTS_COLUMNS = {
    "FlightDate": "str", "Reporting_Airline": "category", "Tail_Number": "str",
    "Origin": "str", "OriginCityName": "str", "OriginState": "str",
    "Dest": "str", "DestCityName": "str", "DestState": "str",
    "CRSDepTime": "str", "DepDelay": "float64", "ArrDelay": "float64",
    "Cancelled": "float64", "Diverted": "float64", "Distance": "float64",
}


def _read_bts_month(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(csvs) != 1:
            raise ValueError(f"{path} should contain exactly one CSV file, found {csvs}.")
        with z.open(csvs[0]) as fh:
            return pd.read_csv(fh, usecols=list(BTS_COLUMNS), dtype=BTS_COLUMNS)


@dataclass
class Flights:
    """
    US domestic flights from the BTS Reporting Carrier On-Time Performance data, unprocessed.

    Attributes:
        flights (pd.DataFrame): One row per scheduled flight, with the raw columns
            date (FlightDate), airline, tail_number, origin, dest, crs_dep_time (scheduled departure, local time,
            "hhmm"), dep_delay and arr_delay (minutes, negative = early; missing for cancelled flights), cancelled,
            diverted (booleans) and distance (miles). Airports are IATA codes.
        airports (pd.DataFrame): One row per airport code seen in the data: city and state (as reported by BTS).
        source (dict): Provenance: URLs, checksums and reference.
    """
    flights: pd.DataFrame
    airports: pd.DataFrame
    source: dict = field(repr=False)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(np.sort(self.flights["date"].unique()), name="date")

    def daily_departures(self) -> pd.DataFrame:
        """Number of scheduled departures and of operated (non-cancelled) departures per airport and day.

        Returns a DataFrame with a (date, airport) row MultiIndex and columns scheduled, operated."""
        f = self.flights
        g = f.groupby(["date", "origin"], observed=True)
        out = pd.DataFrame({"scheduled": g.size(), "operated": (~f["cancelled"]).groupby([f["date"], f["origin"]]).sum()})
        out.index.names = ["date", "airport"]
        return out

    def daily_delay(self, airports=None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Average departure delay (minutes) of the operated flights, per day and origin airport.

        Parameters:
            airports: Airports (columns) to return. Defaults to all airports, sorted.

        Returns:
            (delay, count): two (T, N) DataFrames indexed by date: the average departure delay, NaN on days without an
            operated departure, and the number of operated departures it averages.
        """
        f = self.flights[~self.flights["cancelled"] & self.flights["dep_delay"].notna()]
        g = f.groupby(["date", "origin"], observed=True)["dep_delay"]
        delay, count = g.mean().unstack(), g.size().unstack()
        cols = pd.Index(sorted(delay.columns) if airports is None else list(airports), name="airport")
        delay = delay.reindex(index=self.dates, columns=cols)
        count = count.reindex(index=self.dates, columns=cols).fillna(0).astype(int)
        return delay, count

    def routes(self) -> pd.DataFrame:
        """Number of scheduled flights between each pair of airports over the whole period, both directions summed.

        Returns a DataFrame with columns a, b (airport codes, a < b) and flights, sorted by flights (descending)."""
        o, d = self.flights["origin"].to_numpy(dtype=object), self.flights["dest"].to_numpy(dtype=object)
        a, b = np.where(o < d, o, d), np.where(o < d, d, o)
        r = pd.DataFrame({"a": a, "b": b}).groupby(["a", "b"]).size().rename("flights").reset_index()
        return r.sort_values("flights", ascending=False, ignore_index=True)

    def adjacency(self, min_flights_per_week: float = 1.0, airports=None, largest_component: bool = True
                  ) -> tuple[sp.csr_array, pd.Index]:
        """
        Binary undirected route network: airports a and b are linked if, over the whole period, the scheduled flights
        between them (both directions summed) average at least min_flights_per_week.

        Parameters:
            min_flights_per_week (float): Route threshold. Defaults to 1 (one flight a week).
            airports: Restrict the network to these airports (e.g. those with enough daily traffic). Defaults to all.
            largest_component (bool): Keep only the largest connected component. Isolated airports are always removed.

        Returns:
            (A, names): the CSR adjacency matrix and the airport codes of its rows/columns (sorted).
        """
        weeks = len(self.dates) / 7.0
        r = self.routes()
        r = r[(r["a"] != r["b"]) & (r["flights"] >= min_flights_per_week * weeks)]
        names = pd.Index(sorted(set(r["a"]) | set(r["b"]) if airports is None else set(airports)), name="airport")
        r = r[r["a"].isin(names) & r["b"].isin(names)]
        idx = pd.Series(np.arange(len(names)), index=names)
        i, j = idx[r["a"]].to_numpy(), idx[r["b"]].to_numpy()
        n = len(names)
        A = sp.csr_array((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        nodes = np.flatnonzero(np.asarray(A.sum(axis=1)).ravel() > 0)
        A = A[nodes][:, nodes].tocsr()
        if largest_component and len(nodes):
            _, labels = connected_components(A, directed=False)
            keep = np.flatnonzero(labels == np.bincount(labels).argmax())
            A, nodes = A[keep][:, keep].tocsr(), nodes[keep]
        return A, names[nodes]


def load_flights(months=BTS_DEFAULT_MONTHS, data_dir: str | os.PathLike | None = None,
                 download: bool = True) -> Flights:
    """
    Load US domestic flights from the Bureau of Transportation Statistics (BTS) Reporting Carrier On-Time Performance
    data (https://www.transtats.bts.gov), one row per flight operated or scheduled by the reporting carriers.

    The raw monthly zip files are downloaded from BTS and cached unmodified in data_dir/bts_ontime/, together with a
    SOURCE.json provenance file. Months listed in BTS_SHA256 (Jan 2023 - Dec 2024) are verified against their pinned
    SHA-256 checksum on every load; other months are accepted with a warning and their checksum is recorded in
    SOURCE.json. Only a subset of the columns is read, and nothing is transformed.

    Parameters:
        months: Iterable of (year, month) pairs. Defaults to Jan 2023 - Dec 2024.
        data_dir: Cache directory. Defaults to $GNAR_DATA_DIR or ~/.cache/gnar.
        download (bool): Download missing files. Defaults to True.
    """
    folder = Path(data_dir if data_dir is not None else default_data_dir()) / "bts_ontime"
    months = [(int(y), int(m)) for y, m in months]
    provenance = folder / "SOURCE.json"
    recorded = json.loads(provenance.read_text())["files"] if provenance.exists() else {}
    frames = []
    for y, m in months:
        name = BTS_FILE_TEMPLATE.format(year=y, month=m)
        url = BTS_URL_TEMPLATE.format(year=y, month=m)
        path = folder / name
        expected = BTS_SHA256.get((y, m))
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} not found and download=False.")
            if expected is not None:
                _download(url, path, expected)
            else:
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as tmp:
                    with urllib.request.urlopen(url, timeout=60) as response:
                        while chunk := response.read(1 << 20):
                            tmp.write(chunk)
                Path(tmp.name).replace(path)
        digest = _sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"{path} does not match the pinned checksum: the cached raw file was modified or "
                             "corrupted.")
        if expected is None:
            if name in recorded and recorded[name]["sha256"] != digest:
                raise ValueError(f"{path} does not match the checksum recorded in SOURCE.json.")
            warnings.warn(f"No pinned checksum for {y}-{m:02d}: its checksum is recorded in SOURCE.json instead.",
                          stacklevel=2)
        recorded[name] = {"url": url, "sha256": digest, "pinned": expected is not None}
        frames.append(_read_bts_month(path))

    source = {
        "dataset": "BTS Reporting Carrier On-Time Performance (1987-present), US domestic flights",
        "publisher": "US Department of Transportation, Bureau of Transportation Statistics (public domain)",
        "landing_page": "https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ",
        "files": recorded,
    }
    folder.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps(source, indent=2))

    raw = pd.concat(frames, ignore_index=True)
    flights = pd.DataFrame({
        "date": pd.to_datetime(raw["FlightDate"]),
        "airline": raw["Reporting_Airline"],
        "tail_number": raw["Tail_Number"],
        "origin": raw["Origin"].astype("category"),
        "dest": raw["Dest"].astype("category"),
        "crs_dep_time": raw["CRSDepTime"],
        "dep_delay": raw["DepDelay"],
        "arr_delay": raw["ArrDelay"],
        "cancelled": raw["Cancelled"].astype(bool),
        "diverted": raw["Diverted"].astype(bool),
        "distance": raw["Distance"],
    })
    ends = pd.concat([raw[["Origin", "OriginCityName", "OriginState"]].set_axis(["airport", "city", "state"], axis=1),
                      raw[["Dest", "DestCityName", "DestState"]].set_axis(["airport", "city", "state"], axis=1)])
    airports = ends.drop_duplicates("airport", keep="last").set_index("airport").sort_index()
    return Flights(flights=flights, airports=airports, source=source)


# ----------------------------------------------------------------------------------------------------------------------
# Bluesky: follower network and user activity
# ----------------------------------------------------------------------------------------------------------------------

BLUESKY_RECORD = "14669616"                  # Zenodo record of version 3 (published 2025-01-16)
BLUESKY_URL_TEMPLATE = "https://zenodo.org/records/" + BLUESKY_RECORD + "/files/{name}?download=1"
BLUESKY_FILES = ("followers.csv.gz", "user_posts.tar.gz")
# Checksums of the files as downloaded on 2026-11-20 (the Zenodo record lists the MD5s; SHA-256 computed locally).
BLUESKY_MD5 = {"followers.csv.gz": "33eb37998142681ab0a993765c18b5cb",
               "user_posts.tar.gz": "a8ea3b82b9c85485077fde935ddf1161"}
BLUESKY_SHA256 = {
    "followers.csv.gz": "24343cfd5db4567045a96d27dd6d58ec4b618644168bc36db70261edb7c05c42",
    "user_posts.tar.gz": "2ca4c0e99ae9f92e11237362afc4b67475a43f33894b31a7f08780f253da88c2",
}
BLUESKY_KINDS = ("original", "reply", "repost")
_BLUESKY_DERIVED_VERSION = 1                 # bump when the derived files change, to force a rebuild


def _bluesky_source() -> dict:
    return {
        "dataset": "Bluesky Social Dataset (Failla & Rossetti), version 3",
        "zenodo_record": f"https://zenodo.org/records/{BLUESKY_RECORD}",
        "doi": "10.5281/zenodo.14669616",
        "concept_doi": "10.5281/zenodo.11082878",
        "reference": "Failla, A. & Rossetti, G. (2024). \"I'm in the Bluesky Tonight\": Insights from a year's worth of "
                     "social data. PLOS ONE 19(11): e0310330. https://doi.org/10.1371/journal.pone.0310330",
        "access": "open; pseudonymised personal data for research use (no licence stated on the record). Do not attempt "
                  "to re-identify users.",
        "notes": "Users can request removal under GDPR; the authors update the record when needed and restrict access to "
                 "previous versions, so a later download may differ from the pinned checksums.",
        "files": {n: {"url": BLUESKY_URL_TEMPLATE.format(name=n), "md5": BLUESKY_MD5[n],
                      "sha256": BLUESKY_SHA256.get(n)} for n in BLUESKY_FILES},
    }


def _bluesky_raw(folder: Path, download: bool, verify: bool) -> None:
    """Make sure the raw files are present (downloading them if allowed) and, if verify, match their pinned checksums."""
    for name in BLUESKY_FILES:
        path = folder / name
        expected = BLUESKY_SHA256.get(name)
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} not found and download=False.")
            if expected is None:
                raise ValueError(f"No pinned checksum for {name}: refusing to download it unverified.")
            _download(BLUESKY_URL_TEMPLATE.format(name=name), path, expected)
        elif verify and expected is not None and _sha256(path) != expected:
            raise ValueError(f"{path} does not match the pinned checksum: the cached raw file was modified or corrupted, "
                             "or the upstream record changed.")
    provenance = folder / "SOURCE.json"
    if not provenance.exists():
        provenance.write_text(json.dumps(_bluesky_source(), indent=2))


def _post_kind(rec: dict) -> int:
    # 0 original (including quote posts), 1 reply, 2 repost
    if rec.get("repost_from") is not None:
        return 2
    return 1 if rec.get("reply_to") is not None else 0


def build_bluesky_counts(posts_path, followers_path, out_dir, progress: bool = False) -> dict:
    """
    Build the derived Bluesky files from the raw archives, in one streaming pass (the archive is never extracted).

    Writes to out_dir:
        counts_original.npz, counts_reply.npz, counts_repost.npz: sparse (users x days) CSR matrices of the number of
            posts of each kind per user and UTC day. Rows are the anonymised user ids, columns the days in dates.csv.
        follows.npz: sparse (users x users) CSR matrix, entry (u, v) = 1 if user u follows user v (self-follows dropped).
        dates.csv: the days of the columns.
        BUILD.json: what was read (checksums of the inputs, numbers of files, posts and problems found) and when.

    Post kinds: a post is a repost if repost_from is set, otherwise a reply if reply_to is set, otherwise an original post
    (quote posts count as original posts). The text of the posts is not used.

    Returns the content of BUILD.json.
    """
    posts_path, followers_path, out_dir = Path(posts_path), Path(followers_path), Path(out_dir)
    t0 = time.perf_counter()
    chunks, buf = [], []                     # rows (user, day code, kind, count)
    n_files = n_posts = n_bad = n_mismatch = 0
    with tarfile.open(posts_path, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".jsonl"):
                continue
            uid = int(Path(member.name).stem)
            counter = collections.Counter()
            for line in tar.extractfile(member):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    day = int(rec["date"]) // 10000          # YYYYMMDDhhmm -> YYYYMMDD
                except (ValueError, KeyError, TypeError):
                    n_bad += 1
                    continue
                if rec.get("user_id") != uid:
                    n_mismatch += 1
                counter[day, _post_kind(rec)] += 1
                n_posts += 1
            buf.extend((uid, d, k, c) for (d, k), c in counter.items())
            n_files += 1
            if len(buf) > 5_000_000:
                chunks.append(np.array(buf, dtype=np.int64)); buf = []
            if progress and n_files % 200_000 == 0:
                print(f"  {n_files:,} files, {n_posts:,} posts, {time.perf_counter() - t0:.0f}s", flush=True)
    chunks.append(np.array(buf, dtype=np.int64).reshape(-1, 4))
    rows = np.concatenate(chunks)
    t_posts = time.perf_counter() - t0

    follows = pd.read_csv(followers_path, header=None, names=["u", "v"], dtype=np.int32, engine="c")
    n_self = int((follows["u"] == follows["v"]).sum())
    follows = follows[follows["u"] != follows["v"]]
    n_users = int(max(follows["u"].max(), follows["v"].max(), rows[:, 0].max() if len(rows) else -1)) + 1
    F = sp.csr_array((np.ones(len(follows), dtype=np.int8), (follows["u"].to_numpy(), follows["v"].to_numpy())),
                     shape=(n_users, n_users))
    n_dup = len(follows) - F.nnz
    F.data[:] = 1

    codes = np.unique(rows[:, 1])
    first, last = (pd.to_datetime(str(c), format="%Y%m%d") for c in (codes.min(), codes.max()))
    dates = pd.date_range(first, last, freq="D", name="date")
    day_of_code = pd.Series(np.arange(len(dates)), index=dates.strftime("%Y%m%d").astype(int))
    col = day_of_code[rows[:, 1]].to_numpy()

    out_dir.mkdir(parents=True, exist_ok=True)
    totals = {}
    for k, kind in enumerate(BLUESKY_KINDS):
        sel = rows[:, 2] == k
        M = sp.csr_array((rows[sel, 3].astype(np.int32), (rows[sel, 0], col[sel])), shape=(n_users, len(dates)))
        sp.save_npz(out_dir / f"counts_{kind}.npz", M)
        totals[kind] = int(M.sum())
    sp.save_npz(out_dir / "follows.npz", F)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d")}).to_csv(out_dir / "dates.csv", index=False)
    build = {
        "derived_version": _BLUESKY_DERIVED_VERSION,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {p.name: {"sha256": _sha256(p)} for p in (posts_path, followers_path)},
        "post_files": n_files, "posts": n_posts, "posts_by_kind": totals,
        "unparseable_lines": n_bad, "posts_with_another_user_id": n_mismatch,
        "users": n_users, "days": len(dates), "first_day": str(dates[0].date()), "last_day": str(dates[-1].date()),
        "follow_edges": int(F.nnz), "self_follows_dropped": n_self, "duplicate_follows_dropped": int(n_dup),
        "seconds": {"posts": round(t_posts, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    (out_dir / "BUILD.json").write_text(json.dumps(build, indent=2))
    return build


@dataclass
class Bluesky:
    """
    The Bluesky Social Dataset (version 3), reduced to daily activity counts and the follower network.

    Attributes:
        counts (dict): For each post kind ("original", "reply", "repost"), a sparse (users x days) CSR matrix of the
            number of posts per user and UTC day. Row u is the user with anonymised id u.
        dates (pd.DatetimeIndex): The days of the columns.
        follows (sp.csr_array): Directed follower network, (u, v) = 1 if user u follows user v; self-follows dropped.
        source (dict): Provenance (record, DOI, checksums, reference).
        build (dict): How the derived files were built (see build_bluesky_counts).
    """
    counts: dict
    dates: pd.DatetimeIndex
    follows: sp.csr_array
    source: dict = field(repr=False)
    build: dict = field(repr=False)

    @property
    def n_users(self) -> int:
        return self.follows.shape[0]

    def activity(self, kinds=("original", "reply")) -> sp.csr_array:
        """Sparse (users x days) matrix of the number of posts of the given kinds per user and day."""
        return sum((self.counts[k] for k in kinds[1:]), self.counts[kinds[0]].copy()).tocsr()

    def adjacency(self, users, largest_component: bool = True) -> tuple[sp.csr_array, np.ndarray, dict]:
        """
        Binary undirected follower network among the given users: i and j are linked if either follows the other
        (A | A.T, restricted to users). Isolated users are removed.

        Parameters:
            users: Anonymised user ids.
            largest_component (bool): Keep only the largest connected component.

        Returns:
            (A, ids, info): the CSR adjacency matrix, the user ids of its rows (a subset of users, in the given order),
            and a dict with the number of users given, directed and undirected edges among them, isolated users and the
            size of the largest weakly connected component.
        """
        users = np.asarray(users, dtype=np.int64)
        F = self.follows[users][:, users].tocsr()
        U = ((F + F.T) > 0).astype(np.float64).tocsr()
        U.eliminate_zeros()
        deg = np.asarray(U.sum(axis=1)).ravel()
        _, labels = connected_components(U, directed=False)
        lcc = labels == np.bincount(labels).argmax()
        info = {"users": len(users), "directed_edges": int(F.nnz), "undirected_edges": int(U.nnz // 2),
                "isolated": int((deg == 0).sum()), "largest_component": int(lcc.sum())}
        keep = lcc if largest_component else deg > 0
        return U[keep][:, keep].tocsr(), users[keep], info


def load_bluesky(data_dir: str | os.PathLike | None = None, download: bool = True, verify: bool = False,
                 progress: bool = True) -> Bluesky:
    """
    Load the Bluesky Social Dataset (Failla & Rossetti, PLOS ONE 2024; Zenodo record 14669616, version 3): the
    anonymised follower network of about 4.1 million users and their daily numbers of original posts, replies and
    reposts, from February 2023 to March 2024.

    The raw files (followers.csv.gz, 0.5 GB, and user_posts.tar.gz, 19.5 GB) are cached unmodified in
    data_dir/bluesky/ with a SOURCE.json provenance file, and their pinned SHA-256 checksums are checked when they are
    downloaded and whenever the derived files are built. The derived files (sparse count matrices and the follower
    network, see build_bluesky_counts) are built once, in about 10-15 minutes, into data_dir/bluesky/derived/ and reused
    afterwards; they are rebuilt if they were made from different raw files or by an older version of this code.

    The data are pseudonymised personal data: do not attempt to re-identify users.

    Parameters:
        data_dir: Cache directory. Defaults to $GNAR_DATA_DIR or ~/.cache/gnar.
        download (bool): Download missing raw files. Defaults to True.
        verify (bool): Also re-check the checksums of the raw files when the derived files already exist (slow: about
            a minute for 20 GB). Defaults to False.
        progress (bool): Print progress while building the derived files.
    """
    folder = Path(data_dir if data_dir is not None else default_data_dir()) / "bluesky"
    derived = folder / "derived"
    build_file = derived / "BUILD.json"
    build = json.loads(build_file.read_text()) if build_file.exists() else None
    pinned = {n: BLUESKY_SHA256.get(n) for n in BLUESKY_FILES}
    current = (build is not None and build.get("derived_version") == _BLUESKY_DERIVED_VERSION
               and all(build["inputs"].get(n, {}).get("sha256") == s for n, s in pinned.items()))
    if not current or verify:
        _bluesky_raw(folder, download, verify=True)
    if not current:
        if progress:
            print("Building the derived Bluesky files (one pass over the 19.5 GB archive)...", flush=True)
        build = build_bluesky_counts(folder / "user_posts.tar.gz", folder / "followers.csv.gz", derived, progress)
    counts = {k: sp.csr_array(sp.load_npz(derived / f"counts_{k}.npz")) for k in BLUESKY_KINDS}
    follows = sp.csr_array(sp.load_npz(derived / "follows.npz"))
    dates = pd.DatetimeIndex(pd.read_csv(derived / "dates.csv")["date"], name="date")
    return Bluesky(counts=counts, dates=dates, follows=follows, source=_bluesky_source(), build=build)


# ----------------------------------------------------------------------------------------------------------------------
# Gowalla: friendship network and check-ins (SNAP)
# ----------------------------------------------------------------------------------------------------------------------

GOWALLA_URL_TEMPLATE = "https://snap.stanford.edu/data/{name}"
GOWALLA_FILES = ("loc-gowalla_edges.txt.gz", "loc-gowalla_totalCheckins.txt.gz")
# SHA-256 of the files as downloaded on 2026-12-10 (SNAP has served them unchanged since 2011-08-11).
GOWALLA_SHA256 = {
    "loc-gowalla_edges.txt.gz": "ac54352b60aca48eb1c63e94e7002808a29fa232b090539a0088b4907c847421",
    "loc-gowalla_totalCheckins.txt.gz": "c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0",
}
_GOWALLA_DERIVED_VERSION = 1                 # bump when the derived file changes, to force a rebuild


def _gowalla_source() -> dict:
    return {
        "dataset": "Gowalla location-based social network (SNAP): friendship network and check-ins, Feb 2009 - Oct 2010",
        "page": "https://snap.stanford.edu/data/loc-Gowalla.html",
        "reference": "Cho, E., Myers, S. A. & Leskovec, J. (2011). Friendship and mobility: user movement in "
                     "location-based social networks. KDD 2011, 1082-1090. https://doi.org/10.1145/2020408.2020579",
        "access": "public; SNAP asks users to cite the reference above.",
        "notes": "Friendships were collected through the service's public API; each one is listed in both directions.",
        "files": {n: {"url": GOWALLA_URL_TEMPLATE.format(name=n), "sha256": GOWALLA_SHA256[n]} for n in GOWALLA_FILES},
    }


@dataclass
class Gowalla:
    """
    The Gowalla dataset (SNAP), unprocessed: the undirected friendship network and the time of every check-in.

    Attributes:
        edges (np.ndarray): Undirected friendships, shape (E, 2), one row per pair with the smaller user id first.
        checkin_user (np.ndarray): User id of each check-in (int64).
        checkin_time (np.ndarray): UTC time of each check-in (datetime64[s]), in the order of the raw file.
        n_users (int): Number of user ids (0, ..., n_users - 1); every user has at least one friend.
        source (dict): Provenance (URLs, checksums, reference).
    """
    edges: np.ndarray
    checkin_user: np.ndarray
    checkin_time: np.ndarray
    n_users: int
    source: dict = field(repr=False)

    def adjacency(self, users=None, largest_component: bool = True) -> tuple[sp.csr_array, np.ndarray]:
        """
        Binary undirected friendship network, optionally induced on a subset of users. Isolated users are removed.

        Parameters:
            users: User ids to keep (in any order; returned in increasing order). None for all users.
            largest_component (bool): Keep only the largest connected component.

        Returns:
            (A, ids): the CSR adjacency matrix and the user ids of its rows.
        """
        n = self.n_users
        A = sp.csr_array((np.ones(len(self.edges)), (self.edges[:, 0], self.edges[:, 1])), shape=(n, n))
        A = (A + A.T).tocsr()
        ids = np.arange(n) if users is None else np.unique(np.asarray(users, dtype=np.int64))
        A = A[ids][:, ids].tocsr()
        if largest_component:
            _, labels = connected_components(A, directed=False)
            keep = labels == np.bincount(labels).argmax()
        else:
            keep = np.asarray(A.sum(axis=1)).ravel() > 0
        return A[keep][:, keep].tocsr(), ids[keep]

    def weekly_counts(self, start, weeks: int) -> tuple[sp.csr_array, pd.DatetimeIndex]:
        """
        Number of check-ins per user and week, for `weeks` consecutive weeks from `start` (a Monday, 00:00 UTC).

        Returns:
            (C, week_starts): a sparse (weeks x n_users) CSR matrix of counts, and the first day of each week.
        """
        start = pd.Timestamp(start)
        if start != start.normalize() or start.day_of_week != 0:
            raise ValueError("start must be a Monday at 00:00 (weeks run Monday to Sunday, UTC).")
        t0 = np.datetime64(start.to_datetime64(), "s")
        days = (self.checkin_time - t0).astype("timedelta64[D]").astype(np.int64)
        m = (days >= 0) & (days < 7 * weeks)
        C = sp.csr_array((np.ones(m.sum()), (days[m] // 7, self.checkin_user[m])), shape=(weeks, self.n_users))
        C.sum_duplicates()
        return C, pd.date_range(start, periods=weeks, freq="7D", name="week")


def load_gowalla(data_dir: str | os.PathLike | None = None, download: bool = True) -> Gowalla:
    """
    Load the Gowalla dataset (Cho, Myers & Leskovec, KDD 2011; https://snap.stanford.edu/data/loc-Gowalla.html):
    196,591 users, their 950,327 friendships and 6,442,890 check-ins from February 2009 to October 2010.

    The raw files (6 MB of edges, 105 MB of check-ins) are cached unmodified in data_dir/gowalla/ with a SOURCE.json
    provenance file and verified against their pinned SHA-256 checksums on every load. The check-in users and times are
    parsed once (about 20 s) into data_dir/gowalla/derived/checkins.npz and reused afterwards; the file is rebuilt if it
    was made from a different raw file or by an older version of this code.

    Parameters:
        data_dir: Cache directory. Defaults to $GNAR_DATA_DIR or ~/.cache/gnar.
        download (bool): Download missing raw files. Defaults to True.
    """
    folder = Path(data_dir if data_dir is not None else default_data_dir()) / "gowalla"
    for name in GOWALLA_FILES:
        path = folder / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} not found and download=False.")
            _download(GOWALLA_URL_TEMPLATE.format(name=name), path, GOWALLA_SHA256[name])
        elif _sha256(path) != GOWALLA_SHA256[name]:
            raise ValueError(f"{path} does not match the expected checksum: the cached raw file was modified or corrupted.")
    provenance = folder / "SOURCE.json"
    if not provenance.exists():
        provenance.write_text(json.dumps(_gowalla_source(), indent=2))

    e = pd.read_csv(folder / GOWALLA_FILES[0], sep="\t", header=None, names=["a", "b"], dtype=np.int64).to_numpy()
    e = e[e[:, 0] != e[:, 1]]
    pairs = np.unique(np.sort(e, axis=1), axis=0)
    n_users = int(e.max()) + 1

    derived = folder / "derived" / "checkins.npz"
    tag = f"{_GOWALLA_DERIVED_VERSION}:{GOWALLA_SHA256[GOWALLA_FILES[1]]}"
    if derived.exists() and str(np.load(derived)["tag"]) == tag:
        z = np.load(derived)
        user, time_ = z["user"], z["time"].astype("datetime64[s]")
    else:
        c = pd.read_csv(folder / GOWALLA_FILES[1], sep="\t", header=None, usecols=[0, 1], names=["user", "time"],
                        dtype={"user": np.int64, "time": str})
        user = c["user"].to_numpy()
        time_ = pd.to_datetime(c["time"], format="%Y-%m-%dT%H:%M:%SZ").to_numpy().astype("datetime64[s]")
        derived.parent.mkdir(parents=True, exist_ok=True)
        np.savez(derived, user=user, time=time_.astype(np.int64), tag=tag)
    if user.max() >= n_users:
        raise ValueError("Check-ins refer to users that are not in the friendship network.")
    return Gowalla(edges=pairs, checkin_user=user, checkin_time=time_, n_users=n_users, source=_gowalla_source())
