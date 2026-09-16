from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import hashlib
import numpy as np
import pandas as pd
from scipy import sparse

OFFICIAL_FILES = {
    "annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "neurotransmitters": "body-neurotransmitters-male-cns-v1.0.feather",
    "weights": "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
}

NT_SIGN = {
    "acetylcholine": 1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
    "histamine": -1.0,
    # monoamines are modulatory, not treated as fast E/I currents here
    "dopamine": 0.0,
    "octopamine": 0.0,
    "serotonin": 0.0,
    "tyramine": 0.0,
}

@dataclass
class Connectome:
    body_ids: np.ndarray
    W: sparse.csr_matrix  # W[post, pre], signed synapse count or normalized proxy weight
    nt_sign: np.ndarray
    annotations: pd.DataFrame | None = None
    source: str = "unknown"

    @property
    def n_neurons(self) -> int:
        return int(self.W.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.W.nnz)


def sha256_file(path: str | Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _body_col(df: pd.DataFrame) -> str:
    for c in ("bodyid", "bodyId", "body", "root_id"):
        if c in df.columns:
            return c
    raise ValueError(f"Could not find neuron id column. Columns: {list(df.columns)}")


def _nt_map(nt: pd.DataFrame) -> pd.Series:
    bcol = _body_col(nt)
    for c in ("consensus_nt", "predicted_nt", "top_nt"):
        if c in nt.columns:
            vals = nt[[bcol, c]].dropna().drop_duplicates(bcol, keep="first")
            return vals.set_index(bcol)[c].astype(str).str.lower()
    raise ValueError("No recognized neurotransmitter column")


def build_from_frames(
    annotations: pd.DataFrame,
    neurotransmitters: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    traced_only: bool = False,
    min_synapses: int = 1,
    keep_zero_sign: bool = False,
) -> Connectome:
    """Build a signed sparse MaleCNS graph from already-loaded official tables.

    The raw weight table includes segmentation objects beyond curated neurons. We retain
    annotated neuronal rows and then induce the graph over that set.
    """
    ann = annotations.copy()
    bcol = _body_col(ann)

    if traced_only and "status" in ann.columns:
        # The release uses several status spellings across interfaces; retain strings
        # containing 'traced' and exclude glia explicitly.
        st = ann["status"].fillna("").astype(str).str.lower()
        mask = st.str.contains("traced") & ~st.str.contains("glia")
        if mask.any():
            ann = ann.loc[mask].copy()

    if "superclass" in ann.columns:
        ann = ann.loc[ann["superclass"].notna()].copy()
    if "status" in ann.columns:
        ann = ann.loc[~ann["status"].fillna("").astype(str).str.lower().str.contains("glia")].copy()

    ann = ann.drop_duplicates(bcol, keep="first")
    body_ids = ann[bcol].to_numpy(dtype=np.int64, copy=True)
    body_ids.sort()
    index = pd.Series(np.arange(len(body_ids), dtype=np.int32), index=body_ids)

    nt_series = _nt_map(neurotransmitters)
    nt_names = nt_series.reindex(body_ids).fillna("unknown")
    signs = nt_names.map(lambda x: NT_SIGN.get(str(x).lower(), 0.0)).to_numpy(np.float32)

    req = {"body_pre", "body_post", "weight"}
    if not req.issubset(edges.columns):
        raise ValueError(f"Edges must have {sorted(req)}; got {list(edges.columns)}")
    e = edges.loc[edges["weight"] >= min_synapses, ["body_pre", "body_post", "weight"]].copy()
    pre = index.reindex(e["body_pre"].to_numpy()).to_numpy()
    post = index.reindex(e["body_post"].to_numpy()).to_numpy()
    valid = ~pd.isna(pre) & ~pd.isna(post)
    pre = pre[valid].astype(np.int32, copy=False)
    post = post[valid].astype(np.int32, copy=False)
    counts = e.loc[valid, "weight"].to_numpy(np.float32, copy=False)
    signed = counts * signs[pre]
    if not keep_zero_sign:
        nz = signed != 0
        pre, post, signed = pre[nz], post[nz], signed[nz]

    W = sparse.coo_matrix((signed, (post, pre)), shape=(len(body_ids), len(body_ids)), dtype=np.float32).tocsr()
    W.sum_duplicates()
    W.eliminate_zeros()
    ann = ann.set_index(bcol).reindex(body_ids)
    return Connectome(body_ids=body_ids, W=W, nt_sign=signs, annotations=ann, source="MaleCNS v1.0")


def load_official(raw_dir: str | Path, **kwargs) -> Connectome:
    raw = Path(raw_dir)
    missing = [name for name in OFFICIAL_FILES.values() if not (raw / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing official MaleCNS files in {raw}: {missing}")
    ann = pd.read_feather(raw / OFFICIAL_FILES["annotations"])
    nt = pd.read_feather(raw / OFFICIAL_FILES["neurotransmitters"])
    edges = pd.read_feather(raw / OFFICIAL_FILES["weights"])
    return build_from_frames(ann, nt, edges, **kwargs)


def save_npz(connectome: Connectome, out: str | Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    W = connectome.W.tocsr()
    np.savez_compressed(
        out,
        body_ids=connectome.body_ids,
        nt_sign=connectome.nt_sign,
        data=W.data,
        indices=W.indices,
        indptr=W.indptr,
        shape=np.asarray(W.shape, dtype=np.int64),
        source=np.asarray(connectome.source),
    )


def load_npz(path: str | Path) -> Connectome:
    z = np.load(path, allow_pickle=False)
    shape = tuple(int(x) for x in z["shape"])
    W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    source = str(z["source"]) if "source" in z.files else "npz"
    return Connectome(z["body_ids"], W, z["nt_sign"], source=source)


def make_scale_proxy(
    n_neurons: int = 166_691,
    n_edges: int = 25_582_938,
    *,
    seed: int = 1,
    weight_low: int = 1,
    weight_high: int = 6,
) -> Connectome:
    """Construct a same-scale sparse graph for engine benchmarking only.

    This is explicitly NOT anatomical data. It exists so the simulator can be stress-tested
    in network-restricted sandboxes before the official Feather files are available.
    """
    rng = np.random.default_rng(seed)
    n = int(n_neurons)
    m = int(n_edges)
    base, rem = divmod(m, n)
    counts = np.full(n, base, dtype=np.int64)
    counts[:rem] += 1
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = rng.integers(0, n, size=m, dtype=np.int32)
    # approximately 70/30 fast excitatory/inhibitory proxy population
    signs = np.where(rng.random(n) < 0.70, 1.0, -1.0).astype(np.float32)
    counts_w = rng.integers(weight_low, weight_high + 1, size=m, dtype=np.int16).astype(np.float32)
    data = counts_w * signs[indices]
    W = sparse.csr_matrix((data, indices, indptr), shape=(n, n), dtype=np.float32)
    return Connectome(np.arange(n, dtype=np.int64), W, signs, source="SCALE-PROXY (not anatomical)")

def load_official_streaming(
    raw_dir: str | Path,
    *,
    traced_only: bool = False,
    min_synapses: int = 1,
    batch_report_every: int = 0,
) -> Connectome:
    """Memory-map the 1.1-GB official edge Feather and induce the neuronal graph batchwise.

    Requires pyarrow. This avoids materializing the ~150M-row raw segment graph as a pandas
    DataFrame. The final retained COO arrays are then converted once to CSR.
    """
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Streaming official ingest requires pyarrow (`pip install pyarrow`).") from e

    raw = Path(raw_dir)
    missing = [name for name in OFFICIAL_FILES.values() if not (raw / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing official MaleCNS files in {raw}: {missing}")

    ann = pd.read_feather(raw / OFFICIAL_FILES["annotations"])
    nt = pd.read_feather(raw / OFFICIAL_FILES["neurotransmitters"])
    bcol = _body_col(ann)
    work = ann.copy()
    if traced_only and "status" in work.columns:
        st = work["status"].fillna("").astype(str).str.lower()
        mask = st.str.contains("traced") & ~st.str.contains("glia")
        if mask.any():
            work = work.loc[mask].copy()
    if "superclass" in work.columns:
        work = work.loc[work["superclass"].notna()].copy()
    if "status" in work.columns:
        work = work.loc[~work["status"].fillna("").astype(str).str.lower().str.contains("glia")].copy()
    work = work.drop_duplicates(bcol, keep="first")
    body_ids = np.sort(work[bcol].to_numpy(dtype=np.int64, copy=True))
    n = len(body_ids)

    nt_series = _nt_map(nt)
    nt_names = nt_series.reindex(body_ids).fillna("unknown")
    signs = nt_names.map(lambda x: NT_SIGN.get(str(x).lower(), 0.0)).to_numpy(np.float32)

    pre_chunks: list[np.ndarray] = []
    post_chunks: list[np.ndarray] = []
    data_chunks: list[np.ndarray] = []
    mm = pa.memory_map(str(raw / OFFICIAL_FILES["weights"]))
    reader = ipc.open_file(mm)
    kept = 0
    for bi in range(reader.num_record_batches):
        batch = reader.get_batch(bi)
        pre_id = batch["body_pre"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        post_id = batch["body_post"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        w = batch["weight"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        pre = np.searchsorted(body_ids, pre_id)
        post = np.searchsorted(body_ids, post_id)
        valid_pre = pre < n
        valid_post = post < n
        # guard searchsorted positions before indexing body_ids
        vp = np.zeros_like(valid_pre)
        vq = np.zeros_like(valid_post)
        if valid_pre.any():
            vp[valid_pre] = body_ids[pre[valid_pre]] == pre_id[valid_pre]
        if valid_post.any():
            vq[valid_post] = body_ids[post[valid_post]] == post_id[valid_post]
        valid = vp & vq & (w >= min_synapses)
        if valid.any():
            pi = pre[valid].astype(np.int32, copy=False)
            qi = post[valid].astype(np.int32, copy=False)
            dat = w[valid] * signs[pi]
            nz = dat != 0
            if nz.any():
                pre_chunks.append(pi[nz].copy())
                post_chunks.append(qi[nz].copy())
                data_chunks.append(dat[nz].astype(np.float32, copy=True))
                kept += int(nz.sum())
        if batch_report_every and (bi + 1) % batch_report_every == 0:
            print(f"edge batches {bi+1}/{reader.num_record_batches}: retained {kept:,}", flush=True)

    if not data_chunks:
        W = sparse.csr_matrix((n, n), dtype=np.float32)
    else:
        pre = np.concatenate(pre_chunks)
        post = np.concatenate(post_chunks)
        data = np.concatenate(data_chunks)
        W = sparse.coo_matrix((data, (post, pre)), shape=(n, n), dtype=np.float32).tocsr()
        W.sum_duplicates(); W.eliminate_zeros()
    work = work.set_index(bcol).reindex(body_ids)
    return Connectome(body_ids=body_ids, W=W, nt_sign=signs, annotations=work, source="MaleCNS v1.0")
