"""Refit the three proposed models on the original 80,716 Strategy B M/INFO rows.
Uses the actual grayscale baseline features, not the newly exported RGB images.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

ROOT = Path(__file__).resolve().parent
EXP = ROOT
sys.path.insert(0, str(EXP / "src"))
from extract import KEYS
from metrics import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "output" / "grayscale_baseline"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    a = parser.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        parser.error("Choose a new output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    with np.load(a.data_dir / "MINFO_data.npz", allow_pickle=False) as z:
        x, y, ids = z["R"], z["y"], z["ids"]
    assert (
        x.shape == (80716, 24)
        and len(y) == 80716
        and y.sum() == 40358
        and np.isfinite(x).all()
    )
    d = pd.read_csv(
        a.data_dir / "M_validation.csv.gz",
        dtype={"image": str, "method": str},
        float_precision="round_trip",
    )
    d = d[d.method.isin(["TRUE", "INFO"])].copy()
    assert len(d) == 72496 and not set(d.source_record).intersection(ids)
    models = {
        "LGBM": lgb.LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.1,
            n_jobs=4,
            random_state=42,
            verbosity=-1,
        ),
        "XGB": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, n_jobs=4, random_state=42
        ),
        "RF": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=6,
            random_state=42,
        ),
    }
    rows = []
    for name, model in models.items():
        train = x if name == "LGBM" else x.astype("f")
        model.fit(train, y)
        base = a.out / f"grayscale_{name}"
        if name == "LGBM":
            model.booster_.save_model(str(base) + ".txt")
        elif name == "XGB":
            model.save_model(str(base) + ".ubj")
        else:
            model.n_jobs = 2
            joblib.dump(model, str(base) + ".joblib", compress=1)
        for image, q in d.groupby("image", sort=False):
            features = q[KEYS].to_numpy(float if name == "LGBM" else "f")
            ok = np.isfinite(features).all(axis=1)
            p = np.full(len(q), np.nan)
            if name == "LGBM":
                p[ok] = model.booster_.predict(features[ok], num_threads=1)
            else:
                p[ok] = model.predict_proba(features[ok])[:, 1]
            result = metrics(q.label, pd.Series(p, index=q.index))
            rows.append(dict(model=name, image=image, **result))
    pd.DataFrame(rows).to_csv(a.out / "metrics.csv", index=False)
    print(
        pd.DataFrame(rows)
        .query("image in ['styled','degraded']")[
            ["model", "image", "overall", "coverage", "f1_all"]
        ]
        .to_string(index=False)
    )
    print("Saved new models and metrics to", a.out)


if __name__ == "__main__":
    main()
