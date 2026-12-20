"""RGB-aligned training: retrain on RGB-first color-aware reconstructed structural features.

All choices fixed before scoring validation. Training uses complete exact-length
pairs only. Compare previous frozen models, fresh RGB models, and two matched-ID
refits (old grayscale representation and RGB representation).
"""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import sys
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from experiment_data import plan_for, tasks, CONDITIONS
from render_color import render_rgb
from rgb_degrade import degrade_rgb
from reconstruct_enhanced import reconstruct, vector

MODELS = ("LGBM", "XGB", "RF")
SEED = 42
FEATURE_NAMES = ("rgb_train.npz", "rgb_validation.npz")


def train_plan():
    p = plan_for("dev", 42299)
    m = pd.read_csv(
        ROOT / "data/design/train_M.csv",
        usecols=["source_record", "image", "INFO_keep"],
    )
    p = p.merge(m, on="source_record", validate="one_to_one")
    assert len(p) == 84598 and p.source_record.is_unique
    assert (p.groupby("exact_pair").image.nunique() == 1).all()
    return p


def training_tasks(p):
    for task, cond in zip(tasks(p, ()), p.image, strict=True):
        yield task[:-1] + ((cond,),)


def recover_one(task):
    g, palette, style, damage, level, seed, conditions = task
    rgb = render_rgb(g, style, palette)
    out = []
    for cond in conditions:
        img = rgb if cond == "styled" else degrade_rgb(rgb, damage, level, seed)
        e, _ = reconstruct(img, early_exit=True)["E_multipoint"]
        out.append(vector(e.repaired if e is not None else None))
    return np.stack(out)


def calculate(task_iter, n, workers, tag):
    x = []
    start = perf_counter()

    def collect(it):
        for i, v in enumerate(it, 1):
            x.append(v)
            if i % 2000 == 0 or i == n:
                t = perf_counter() - start
                print(
                    f"{tag}: {i}/{n} records, {t:.1f}s, {i / t:.1f} records/s",
                    flush=True,
                )
        return np.stack(x)

    if workers == 1:
        return collect(map(recover_one, task_iter))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as p:
        return collect(p.map(recover_one, task_iter, chunksize=32))


def complete_pairs(pair, x):
    good = np.isfinite(x).all(1)
    c = pd.DataFrame({"pair": pair, "good": good}).groupby("pair").good.all()
    return np.array([bool(c.loc[p]) for p in pair])


def save_npz_atomic(dest, **data):
    temp = dest.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(dest)


def build_features(out, workers):
    # Resume only complete, verified intermediate files, if present.
    tp = out / FEATURE_NAMES[0]
    vp = out / FEATURE_NAMES[1]
    p = train_plan()
    if not tp.exists():
        x = calculate(training_tasks(p), len(p), workers, "RGB train")[:, 0, :]
        keep = complete_pairs(p.exact_pair.to_numpy(), x)
        assert keep.sum() % 2 == 0 and int(p.label.to_numpy()[keep].sum()) * 2 == int(
            keep.sum()
        )
        save_npz_atomic(
            tp,
            ids=p.source_record.to_numpy(),
            y=p.label.to_numpy(),
            pair=p.exact_pair.to_numpy(),
            image=p.image.to_numpy(dtype="U8"),
            palette=p.palette.to_numpy(dtype="U32"),
            x=x,
            keep=keep,
        )
        print(
            "New complete-pair training:",
            int(keep.sum()),
            "of",
            len(p),
            "records",
            flush=True,
        )
    else:
        print("Using complete existing", tp, flush=True)
    p = plan_for("val", None)
    if not vp.exists():
        x = calculate(tasks(p, CONDITIONS), len(p), workers, "RGB validation")
        save_npz_atomic(
            vp,
            ids=p.source_record.to_numpy(),
            y=p.label.to_numpy(),
            pair=p.exact_pair.to_numpy(),
            styled=x[:, 0, :],
            degraded=x[:, 1, :],
        )
    else:
        print("Using complete existing", vp, flush=True)


def read_features(directory):
    with np.load(directory / FEATURE_NAMES[0], allow_pickle=False) as z:
        tr = {k: z[k] for k in z.files}
    with np.load(directory / FEATURE_NAMES[1], allow_pickle=False) as z:
        va = {k: z[k] for k in z.files}
    p = train_plan()
    v = plan_for("val", None)
    for a, b in [(tr, p), (va, v)]:
        assert (
            np.array_equal(a["ids"], b.source_record)
            and np.array_equal(a["y"], b.label)
            and np.array_equal(a["pair"], b.exact_pair)
        )
    assert (
        np.array_equal(tr["image"], p.image)
        and np.array_equal(tr["palette"], p.palette)
        and tr["x"].shape == (84598, 24)
    )
    assert np.array_equal(tr["keep"], complete_pairs(tr["pair"], tr["x"]))
    assert va["styled"].shape == va["degraded"].shape == (18124, 24)
    assert not set(tr["ids"]).intersection(va["ids"])
    return tr, va


def ratio(a, b):
    return a / b if b else np.nan


def summary(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score

    ok = np.isfinite(p)
    pos = ok & (p >= 0.5)
    neg = ok & (p < 0.5)
    tp = int(((y == 1) & pos).sum())
    tn = int(((y == 0) & neg).sum())
    fp = int(((y == 0) & pos).sum())
    fn = int(((y == 1) & neg).sum())
    ab0 = int(((y == 0) & ~ok).sum())
    ab1 = int(((y == 1) & ~ok).sum())
    assert tp + tn + fp + fn + ab0 + ab1 == len(y)
    return dict(
        attempts=len(y),
        scored=int(ok.sum()),
        coverage=ok.mean(),
        overall_accuracy=(tp + tn) / len(y),
        conditional_accuracy=ratio(tp + tn, int(ok.sum())),
        precision=ratio(tp, tp + fp),
        recall_all=ratio(tp, tp + fn + ab1),
        f1_all=ratio(2 * tp, 2 * tp + fp + fn + ab1),
        fpr_all=ratio(fp, tn + fp + ab0),
        auc_scored=roc_auc_score(y[ok], p[ok]),
        ap_scored=average_precision_score(y[ok], p[ok]),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        abstain_legit=ab0,
        abstain_phish=ab1,
    )


def classifiers():
    import lightgbm as lgb
    from xgboost import XGBClassifier
    from sklearn.ensemble import RandomForestClassifier

    return {
        "LGBM": lgb.LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.1,
            n_jobs=4,
            random_state=SEED,
            verbosity=-1,
        ),
        "XGB": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            n_jobs=4,
            random_state=SEED,
        ),
        "RF": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=6,
            random_state=SEED,
        ),
    }


def predict_new(model, x, name):
    ok = np.isfinite(x).all(1)
    p = np.full(len(x), np.nan)
    if name == "LGBM":
        p[ok] = model.booster_.predict(x[ok], num_threads=1)
    else:
        p[ok] = model.predict_proba(x[ok].astype("f"))[:, 1]
    return p


def save_model(model, name, dest):
    import joblib

    dest.mkdir(exist_ok=True)
    f = dest / f"rgb_{name}"
    if name == "LGBM":
        model.booster_.save_model(str(f) + ".txt")
    elif name == "XGB":
        model.save_model(str(f) + ".ubj")
    else:
        # Preserve original tree thresholds and class counts via lossless packing.
        from forest_io import pack

        model.n_jobs = 2
        tmp = f.with_suffix(".joblib")
        joblib.dump(model, tmp, compress=1)
        pack(tmp, f.with_suffix(".npz"))
        tmp.unlink()


def compare_pairs(y, pair, a, b, tag):
    ca = np.isfinite(a) & ((a >= 0.5) == y)
    cb = np.isfinite(b) & ((b >= 0.5) == y)
    delta = cb.astype(int) - ca.astype(int)
    groups = (
        pd.DataFrame({"pair": pair, "delta": delta})
        .groupby("pair")
        .delta.mean()
        .to_numpy()
    )
    rng = np.random.default_rng(817)
    # Pair-level resampling, conditional on the frozen held-out validation set.
    draws = np.array(
        [rng.choice(groups, len(groups), replace=True).mean() for _ in range(2000)]
    )
    return dict(
        comparison=tag,
        delta_accuracy_pp=100 * delta.mean(),
        old_only_correct=int((ca & ~cb).sum()),
        new_only_correct=int((cb & ~ca).sum()),
        paired_ci_low_pp=100 * np.quantile(draws, 0.025),
        paired_ci_high_pp=100 * np.quantile(draws, 0.975),
    )


def fit_and_compare(features, out, baseline):
    from model_io import score

    tr, va = read_features(features)
    with np.load(baseline / "MINFO_data.npz", allow_pickle=False) as z:
        old_ids, old_y, old_x = z["ids"], z["y"], z["R"]
    indices = pd.Index(tr["ids"]).get_indexer(old_ids)
    assert (indices >= 0).all() and np.array_equal(tr["y"][indices], old_y)
    common = tr["keep"][indices]
    common_i = indices[common]
    assert old_y[common].sum() * 2 == int(common.sum())
    eligible = tr["keep"]
    x = tr["x"]
    y = tr["y"]
    config = dict(
        candidate_training_records=len(y),
        new_training_records=int(eligible.sum()),
        new_training_pairs=int(eligible.sum() // 2),
        original_training_records=len(old_ids),
        common_records=int(common.sum()),
        new_only_records=int(eligible.sum() - common.sum()),
        lost_old_records=int(len(old_ids) - common.sum()),
        validation_records=len(va["y"]),
        new_styled=int((tr["image"][eligible] == "styled").sum()),
        new_degraded=int((tr["image"][eligible] == "degraded").sum()),
        threshold=0.5,
        seed=SEED,
        validation="previously used site-disjoint validation; no tuning",
        note="Full RGB fit uses complete pairs; matched comparison isolates representation on same IDs.",
    )
    (out / "training_summary.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)
    datasets = {
        "rgb_full": (x[eligible], y[eligible]),
        "gray_matched": (old_x[common], old_y[common]),
        "rgb_matched": (x[common_i], old_y[common]),
    }
    preds = {}
    metrics = []
    for name in MODELS:
        for cond in CONDITIONS:
            p = score(va[cond], name)
            preds["gray_original", name, cond] = p
            metrics.append(
                dict(
                    training="gray_original",
                    model=name,
                    condition=cond,
                    training_rows=len(old_ids),
                    **summary(va["y"], p),
                )
            )
    for arm, (X, Y) in datasets.items():
        for name, model in classifiers().items():
            model.fit(X if name == "LGBM" else X.astype("f"), Y)
            if arm == "rgb_full":
                save_model(model, name, out / "models")
            for cond in CONDITIONS:
                p = predict_new(model, va[cond], name)
                preds[arm, name, cond] = p
                metrics.append(
                    dict(
                        training=arm,
                        model=name,
                        condition=cond,
                        training_rows=len(Y),
                        **summary(va["y"], p),
                    )
                )
            print("Fitted", arm, name, len(Y), "rows", flush=True)
    m = pd.DataFrame(metrics)
    m.to_csv(out / "metrics.csv", index=False)
    archived = ROOT / "results/rgb_aligned/metrics.csv"
    if archived.exists():
        keys = ["training", "model", "condition"]
        old = pd.read_csv(archived).set_index(keys).sort_index()
        cur = m.set_index(keys).sort_index()
        assert old.index.equals(cur.index)
        same = np.isclose(
            cur.to_numpy(float),
            old[cur.columns].to_numpy(float),
            rtol=0,
            atol=1e-8,
            equal_nan=True,
        ).all(1)
        cur.assign(metrics_match=same).reset_index()[keys + ["metrics_match"]].to_csv(
            out / "refit_reference_check.csv", index=False
        )
        print(
            "Reference metric rows matched:",
            int(same.sum()),
            "/",
            len(same),
            flush=True,
        )
    rows = []
    for name in MODELS:
        for cond in CONDITIONS:
            for a, b in [
                ("gray_original", "rgb_full"),
                ("gray_matched", "rgb_matched"),
            ]:
                rows.append(
                    dict(
                        model=name,
                        condition=cond,
                        old_training=a,
                        new_training=b,
                        **compare_pairs(
                            va["y"],
                            va["pair"],
                            preds[a, name, cond],
                            preds[b, name, cond],
                            a + "→" + b,
                        ),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "paired_comparison.csv", index=False)
    frames = []
    for (arm, name, cond), p in preds.items():
        frames.append(
            pd.DataFrame(
                dict(
                    training=arm,
                    model=name,
                    condition=cond,
                    source_record=va["ids"],
                    label=va["y"],
                    score=p,
                )
            )
        )
    pd.concat(frames, ignore_index=True).to_csv(
        out / "predictions.csv.gz", index=False, compression="gzip"
    )
    prints = m.query("training in ['gray_original','rgb_full']")
    print(
        prints[
            [
                "training",
                "model",
                "condition",
                "training_rows",
                "overall_accuracy",
                "coverage",
                "recall_all",
                "f1_all",
            ]
        ].to_string(index=False),
        flush=True,
    )


def verify(features, out):
    """Score the six archived weights without refitting or needing the QR bank."""
    from model_io import score

    tr, va = read_features(features)
    ref = pd.read_csv(ROOT / "results/rgb_aligned/metrics.csv").set_index(
        ["training", "model", "condition"]
    )
    rows = []
    for arm, generation in [("gray_original", "grayscale"), ("rgb_full", "rgb")]:
        for name in MODELS:
            for cond in CONDITIONS:
                p = score(va[cond], name, generation)
                m = summary(va["y"], p)
                ref_row = ref.loc[(arm, name, cond)]
                match = all(
                    np.isclose(m[k], ref_row[k], atol=1e-8, rtol=0, equal_nan=True)
                    for k in m
                )
                rows.append(
                    dict(
                        training=arm,
                        model=name,
                        condition=cond,
                        metrics_match=match,
                        **m,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(out / "verified_metrics.csv", index=False)
    print(
        d[
            [
                "training",
                "model",
                "condition",
                "overall_accuracy",
                "coverage",
                "metrics_match",
            ]
        ].to_string(index=False)
    )
    assert d.metrics_match.all(), "Archived RGB-aligned training metrics differ"
    print("PASS: all 12 frozen RGB-aligned training comparison rows reproduced.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage", choices=["features", "fit", "verify", "all"], default="all"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "output/rgb_aligned")
    p.add_argument(
        "--features-dir",
        type=Path,
        help="Use precomputed RGB-aligned training NPZ files with --stage fit",
    )
    p.add_argument("--baseline-dir", type=Path, default=ROOT / "data/processed")
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("all", "features"):
        build_features(a.out, a.workers)
    if a.stage in ("all", "fit"):
        fit_and_compare(a.features_dir or a.out, a.out, a.baseline_dir)
    if a.stage == "verify":
        verify(a.features_dir or ROOT / "data/processed", a.out)


if __name__ == "__main__":
    main()
