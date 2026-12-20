"""Shared frozen paired design and metric functions from color reconstruction."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from render_color import NAMES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "design"
BANK = ROOT / "data" / "private" / "TRUE_M.npz"
SEED = 707
CONDITIONS = ("styled", "degraded")


def plan_for(split, limit):
    f = DATA / ("train_M.csv" if split == "dev" else "val_M.csv")
    table = pd.read_csv(f)
    cols = ["source_record", "label", "style", "damage", "level", "seed", "exact_pair"]
    if split == "val":
        table = table[table.image == "styled"]
    plan = table[cols].sort_values("source_record").reset_index(drop=True)
    assert len(plan) == (84598 if split == "dev" else 18124)
    assert plan.source_record.is_unique and plan.label.isin([0, 1]).all()
    groups = plan.groupby("exact_pair")
    assert (groups.size() == 2).all() and (groups.label.sum() == 1).all()
    assert (groups[["style", "damage", "level", "seed"]].nunique() == 1).all().all()
    site = pd.read_csv(
        DATA / "site_plan.csv",
        usecols=["source_record", "split", "exact_pair", "label"],
    )
    lookup = site.set_index("source_record").loc[plan.source_record]
    assert lookup.split.eq("train" if split == "dev" else "val").all()
    assert np.array_equal(lookup.label, plan.label) and np.array_equal(
        lookup.exact_pair, plan.exact_pair
    )
    pairs = np.sort(plan.exact_pair.unique())
    permutation = np.random.default_rng(SEED).permutation(pairs)
    palettes = {p: NAMES[i % len(NAMES)] for i, p in enumerate(permutation)}
    if limit is None and split == "dev":
        limit = 128
    if limit is not None:
        if not 1 <= limit <= len(pairs):
            raise ValueError("--pairs exceeds available paired records")
        plan = plan[plan.exact_pair.isin(permutation[:limit])].copy()
    plan = plan.assign(palette=plan.exact_pair.map(palettes))
    return plan.reset_index(drop=True)


def tasks(plan, conditions):
    with np.load(BANK, allow_pickle=False) as z:
        ids, v, offs, bits = (
            z[k] for k in ("source_record", "version", "offsets", "bits")
        )
    ii = np.searchsorted(ids, plan.source_record.to_numpy())
    assert (ii < len(ids)).all() and np.array_equal(ids[ii], plan.source_record)
    for i, r in zip(ii, plan.itertuples(index=False)):
        n = 17 + 4 * int(v[i])
        assert v[i] > 0
        grid = np.unpackbits(bits[offs[i] : offs[i + 1]], count=n * n).reshape(n, n)
        yield (
            grid,
            r.palette,
            int(r.style),
            int(r.damage),
            int(r.level),
            int(r.seed),
            conditions,
        )


def r(a, b):
    return float(a / b) if b else np.nan


def metrics(q):
    valid = q.scored
    y = q.label.to_numpy()
    p = q.score.to_numpy()
    tn = int(((y == 0) & valid & (p < 0.5)).sum())
    fp = int(((y == 0) & valid & (p >= 0.5)).sum())
    fn = int(((y == 1) & valid & (p < 0.5)).sum())
    tp = int(((y == 1) & valid & (p >= 0.5)).sum())
    ab0 = int(((y == 0) & ~valid).sum())
    ab1 = int(((y == 1) & ~valid).sum())
    assert tn + fp + fn + tp + ab0 + ab1 == len(q)
    auc = roc_auc_score(y[valid], p[valid]) if np.unique(y[valid]).size == 2 else np.nan
    ap = (
        average_precision_score(y[valid], p[valid])
        if np.unique(y[valid]).size == 2
        else np.nan
    )
    # Module error aggregates over correctly dimensioned recovered grids only.
    # Also report all-attempt exact recovery and relevant denominators.
    return dict(
        attempts=len(q),
        recovered=int(q.recovered.sum()),
        right_dimension=int(q.right_dimension.sum()),
        scored=int(valid.sum()),
        coverage=valid.mean(),
        no_grid=int((~q.recovered).sum()),
        repair_unusable=int((q.recovered & ~q.usable).sum()),
        correct_dimension_rate=q.right_dimension.mean(),
        raw_module_error_mean=q.raw_error.mean(),
        raw_error_n=int(q.raw_error.notna().sum()),
        repaired_module_error_mean=q.repaired_error.mean(),
        repaired_error_n=int(q.repaired_error.notna().sum()),
        exact_repaired_all=(q.repaired_error == 0).mean(),
        overall_accuracy=q.correct.mean(),
        conditional_accuracy=r(tn + tp, valid.sum()),
        precision=r(tp, tp + fp),
        recall_all=r(tp, tp + fn + ab1),
        fpr_all=r(fp, tn + fp + ab0),
        f1_all=r(2 * tp, 2 * tp + fp + fn + ab1),
        roc_auc_scored=auc,
        average_precision_scored=ap,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        abstain_legit=ab0,
        abstain_phish=ab1,
        mean_reconstruction_ms=q.time_ms.mean(),
        median_reconstruction_ms=q.time_ms.median(),
        p95_reconstruction_ms=q.time_ms.quantile(0.95),
    )
