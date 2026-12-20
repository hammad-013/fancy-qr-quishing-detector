"""Regenerate original grayscale baseline features from the verified ECC-M bank.
The supplied arrays are ordering/eligibility fixtures and verification
references; none of their feature values are used in recomputation.
"""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from scan import render, degrade
from repair import features
from reconstruct_enhanced import vector
from extract import KEYS


def get_grids(ids):
    with np.load(ROOT / "data/private/TRUE_M.npz", allow_pickle=False) as z:
        records, v, offs, bits = [
            z[k] for k in ("source_record", "version", "offsets", "bits")
        ]
    ix = np.searchsorted(records, ids)
    assert (ix < len(records)).all() and np.array_equal(records[ix], ids)
    for i in ix:
        n = 17 + 4 * int(v[i])
        assert v[i] > 0
        yield np.unpackbits(bits[offs[i] : offs[i + 1]], count=n * n).reshape(n, n)


def get_vector(a):
    f = features(a)
    return np.full(len(KEYS), np.nan) if f is None else f[0]


def recover_train(task):
    g, style, damage, level, seed, condition = task
    a = render(g, style)
    if condition == "degraded":
        a = degrade(a, damage, level, seed)
    return np.stack((vector(g), get_vector(a)))


CONDITIONS = ("TRUE", "plain", "styled", "degraded")


def recover_val(task):
    g, style, damage, level, seed, _ = task
    a = render(g, style)
    return np.stack(
        (
            vector(g),
            get_vector(render(g, 0)),
            get_vector(a),
            get_vector(degrade(a, damage, level, seed)),
        )
    )


def tasks(meta):
    for g, row in zip(
        get_grids(meta.source_record.to_numpy()),
        meta.itertuples(index=False),
        strict=True,
    ):
        yield (
            g,
            int(row.style),
            int(row.damage),
            int(row.level),
            int(row.seed),
            row.image,
        )


def calculate(meta, func, workers):
    def consume(seq):
        out = []
        for i, x in enumerate(seq, 1):
            out.append(x)
            if i % 5000 == 0 or i == len(meta):
                print("Extracted", i, "/", len(meta), flush=True)
        return np.stack(out)

    if workers == 1:
        return consume(map(func, tasks(meta)))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        return consume(pool.map(func, tasks(meta), chunksize=16))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "output/rebuilt_features")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--limit",
        type=int,
        help="Small smoke check only; incomplete features cannot be used for full training.",
    )
    a = p.parse_args()
    if a.workers < 1 or a.limit is not None and a.limit < 1:
        p.error("Positive workers and limit required")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose an empty output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    d = ROOT / "data/design"
    r = ROOT / "data/processed"
    train = pd.read_csv(d / "train_M.csv").set_index("source_record")
    with np.load(r / "MINFO_data.npz", allow_pickle=False) as z:
        ids, y, T, R = (z[k] for k in ("ids", "y", "T", "R"))
    assert len(ids) == 80716 and np.array_equal(
        np.sort(ids), np.sort(train.index[train.INFO_keep])
    )
    assert np.array_equal(y, train.loc[ids, "label"])
    if a.limit is not None:
        ids, y, T, R = ids[: a.limit], y[: a.limit], T[: a.limit], R[: a.limit]
    x = calculate(train.loc[ids].reset_index(), recover_train, a.workers)
    np.testing.assert_allclose(x[:, 0], T, atol=1e-8, rtol=0)
    np.testing.assert_allclose(x[:, 1], R, atol=1e-8, rtol=0)
    np.savez_compressed(a.out / "MINFO_data.npz", ids=ids, y=y, T=x[:, 0], R=x[:, 1])
    ref = pd.read_csv(
        r / "M_validation.csv.gz",
        dtype={"image": str, "method": str},
        float_precision="round_trip",
    )
    ref = ref[ref.method.isin(["TRUE", "INFO"])].copy()
    meta = (
        pd.read_csv(d / "val_M.csv")
        .query("image=='styled'")
        .sort_values("source_record")
    )
    if a.limit is not None:
        meta = meta.head(a.limit)
    values = calculate(meta, recover_val, a.workers)
    ref = ref[ref.source_record.isin(meta.source_record)].copy()
    ix = pd.Index(meta.source_record).get_indexer(ref.source_record)
    c = pd.Index(CONDITIONS).get_indexer(ref.image)
    assert (ix >= 0).all() and (c >= 0).all() and len(ref) == len(meta) * 4
    val = values[ix, c]
    np.testing.assert_allclose(
        val, ref[KEYS].to_numpy(float), atol=1e-8, rtol=0, equal_nan=True
    )
    dest = ref[["source_record", "label", "image", "method"]].reset_index(drop=True)
    dest = pd.concat([dest, pd.DataFrame(val, columns=KEYS)], axis=1)
    dest.to_csv(a.out / "M_validation.csv.gz", index=False, compression="gzip")
    print(
        "PASS: regenerated training and validation features match archived features.",
        flush=True,
    )
    print(
        "SMOKE subset only"
        if a.limit is not None
        else "Full data: use train_baseline.py --data-dir " + str(a.out)
    )


if __name__ == "__main__":
    main()
