"""Evaluate the frozen RGB classifiers on the matched test cohort in Quishing_Local."""
import argparse
from train_rgb import ROOT, MODELS, CONDITIONS, calculate, summary
from generate_dataset import assignment
from experiment_data import BANK, tasks
from build_bank import sha, BANK_SHA
from model_io import score
import numpy as np
import pandas as pd


def test_plan():
    site = pd.read_csv(ROOT / "data/design/site_plan.csv")
    plan = site[(site.split == "test") & (site.exact_pair > 0)].copy()
    plan = plan.sort_values("source_record").reset_index(drop=True)
    pairs = plan.groupby("exact_pair")
    if not (site.source_record.is_unique and len(plan) == 18134
            and plan.label.isin([0, 1]).all() and (pairs.size() == 2).all()
            and (pairs.label.sum() == 1).all()
            and (pairs.url_byte_length.nunique() == 1).all()):
        raise ValueError("Unexpected test design. Check site_plan.csv.")
    for name in ["MINFO_data.npz", "rgb_train.npz", "rgb_validation.npz"]:
        with np.load(ROOT / "data/processed" / name, allow_pickle=False) as z:
            if plan.source_record.isin(z["ids"]).any():
                raise ValueError(f"Test records overlap with {name}")
    for name in ["train_M.csv", "val_M.csv"]:
        used = pd.read_csv(ROOT / "data/design" / name, usecols=["source_record"])
        if plan.source_record.isin(used.source_record).any():
            raise ValueError(f"Test records overlap with {name}")
    # Preserve the exporter's exact integer seeds, including unsigned 64-bit values.
    params = [assignment(r) for r in plan.itertuples(index=False)]
    for key, values in zip(["style", "damage", "level", "seed", "palette"], zip(*params)):
        plan[key] = np.array(values, dtype=np.uint64 if key == "seed" else None)
    return plan.drop(columns="url_sha256")


def evaluate(plan, features, out):
    rows, predictions = [], []
    for model in MODELS:
        for i, condition in enumerate(CONDITIONS):
            p = score(features[:, i, :], model, "rgb")
            rows.append(dict(model=model, condition=condition,
                             **summary(plan.label.to_numpy(), p)))
            frame = plan[["source_record", "exact_pair", "label"]].copy()
            frame["model"], frame["condition"], frame["score"] = model, condition, p
            frame["prediction"] = np.where(np.isfinite(p), (p >= 0.5).astype(int), -1)
            predictions.append(frame)
    results = pd.DataFrame(rows)
    results.to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(out / "predictions.csv.gz", index=False)
    cols = ["overall_accuracy", "coverage", "precision", "recall_all", "f1_all"]
    print(results[["model", "condition", "attempts"] + cols].to_string(
        index=False, formatters={key: "{:.2%}".format for key in cols}))
    print("Output:", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check-only", action="store_true", help="Audit split without scoring.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count.")
    plan = test_plan()
    print("Matched test split: 9,067 pairs, no train/validation record overlap.")
    if args.check_only:
        return
    if not BANK.exists() or sha(BANK) != BANK_SHA:
        parser.error("Missing or incorrect TRUE_M.npz. Run build_bank.py first.")
    out = ROOT / "output/test"
    if (out / "metrics.csv").exists():
        parser.error("Test results already exist. Read output/test/metrics.csv.")
    out.mkdir(parents=True, exist_ok=True)
    plan.to_csv(out / "test_plan.csv", index=False)
    x = calculate(tasks(plan, CONDITIONS), len(plan), args.workers, "Matched test")
    evaluate(plan, x, out)


if __name__ == "__main__":
    main()
