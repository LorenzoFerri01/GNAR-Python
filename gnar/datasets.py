"""
Real-world network time series datasets.

Raw files are downloaded once from a pinned upstream version, verified against a SHA-256 checksum, and cached unmodified
(together with a SOURCE.json provenance file), so that any preprocessing can always restart from the original data.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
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
