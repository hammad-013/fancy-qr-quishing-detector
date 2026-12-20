"""Load checksum-verified grayscale baseline or RGB-aligned training classifiers; score offline."""

from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "grayscale": {
        "LGBM": "grayscale_LGBM.txt",
        "XGB": "grayscale_XGB.ubj",
        "RF": "grayscale_RF.joblib",
    },
    "rgb": {"LGBM": "rgb_LGBM.txt", "XGB": "rgb_XGB.ubj", "RF": "rgb_RF.npz"},
}


@lru_cache(6)
def load(name, generation="grayscale"):
    f = ROOT / "models" / FILES[generation][name]
    checks = {
        line.split()[1]: line.split()[0]
        for line in (ROOT / "models/weights.sha256").read_text().splitlines()
    }
    if hashlib.sha256(f.read_bytes()).hexdigest() != checks[f.name]:
        raise ValueError("Model checksum mismatch")
    if name == "LGBM":
        from lightgbm import Booster

        return Booster(model_file=str(f))
    if name == "RF":
        from forest_io import restore
        import joblib

        model = joblib.load(f) if generation == "grayscale" else restore(f)
        model.n_jobs = 1
    else:
        from xgboost import XGBClassifier

        model = XGBClassifier(n_jobs=1)
        model.load_model(f)
        model.set_params(n_jobs=1)
    return model


def score(x, name, generation="grayscale"):
    model = load(name, generation)
    x = np.asarray(x)
    valid = np.isfinite(x).all(axis=1)
    result = np.full(len(x), np.nan)
    if valid.any():
        result[valid] = (
            model.predict(x[valid], num_threads=1)
            if name == "LGBM"
            else model.predict_proba(x[valid].astype("f"))[:, 1]
        )
    return result
