"""Compare all three existing models on identical original and final E grids.
Offline RGB-first evaluation; no new training and no URL or image export.
"""

import argparse
import os
import sys
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from experiment_data import plan_for, tasks, metrics, CONDITIONS
from reconstruct_enhanced import reconstruct, describe, KEYS
from render_color import render_rgb
from rgb_degrade import degrade_rgb

ARMS = ("baseline", "E_multipoint")
MODELS = ("LGBM", "XGB", "RF")


def one(task):
    true, palette, style, damage, level, seed, conditions = task
    rgb = render_rgb(true, style, palette)
    rows = []
    vectors = []
    for condition in conditions:
        image = rgb if condition == "styled" else degrade_rgb(rgb, damage, level, seed)
        result = reconstruct(image)
        for arm in ARMS:
            c, ms = result[arm]
            d, x = describe(c, true, ms)
            rows.append(dict(condition=condition, method=arm, **d))
            vectors.append(x)
    return rows, np.stack(vectors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "val"], default="val")
    p.add_argument(
        "--pairs",
        type=int,
        help="Limit to a paired smoke subset. Omit for full validation.",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose a new output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    plan = plan_for(a.split, a.pairs)
    n = len(CONDITIONS) * len(ARMS)
    x = np.empty((len(plan) * n, len(KEYS)))
    rows = []

    def collect(it):
        for i, (batch, vec) in enumerate(it):
            rows.extend(plan.iloc[i].to_dict() | d for d in batch)
            x[i * n : (i + 1) * n] = vec
            if (i + 1) % 250 == 0 or (i + 1) == len(plan):
                print(i + 1, "/", len(plan), flush=True)

    if a.workers == 1:
        collect(map(one, tasks(plan, CONDITIONS)))
    else:
        with ProcessPoolExecutor(
            max_workers=a.workers, mp_context=mp.get_context("spawn")
        ) as pool:
            collect(pool.map(one, tasks(plan, CONDITIONS), chunksize=4))
    from model_io import score

    base = pd.DataFrame(rows)
    data = []
    summary = []
    for model in MODELS:
        d = base.copy()
        d["model"] = model
        d["score"] = score(x, model)
        d["scored"] = np.isfinite(d.score)
        assert (d.scored == d.usable).all()
        d["correct"] = d.scored & ((d.score >= 0.5) == d.label)
        data.append(d)
        for (condition, method), q in d.groupby(["condition", "method"], sort=False):
            summary.append(
                dict(
                    model=model,
                    condition=condition,
                    method=method,
                    scope="dev_training_derived"
                    if a.split == "dev"
                    else "full_reused_validation"
                    if len(plan) == 18124
                    else "validation_subset",
                    **metrics(q),
                )
            )
    pd.concat(data, ignore_index=True).to_csv(
        a.out / "predictions.csv.gz", index=False, compression="gzip"
    )
    m = pd.DataFrame(summary)
    m.to_csv(a.out / "metrics.csv", index=False)
    print(
        m[
            [
                "model",
                "condition",
                "method",
                "attempts",
                "coverage",
                "overall_accuracy",
                "recall_all",
                "f1_all",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
