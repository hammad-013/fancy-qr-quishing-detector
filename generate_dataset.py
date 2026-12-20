"""Offline private RGB dataset export from the existing ECC-M QR matrix bank.
RGB derivatives used by RGB-aligned training; not the original grayscale baseline training pixels.
Never open or distribute the embedded untrusted destinations.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import cv2 as cv
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "design"
BANK = ROOT / "data" / "private" / "TRUE_M.npz"
sys.path.insert(0, str(ROOT / "src"))
from render_color import render_rgb, NAMES
from rgb_degrade import degrade_rgb

SEED = 707


def recorded(split):
    f = pd.read_csv(DATA / ("train_M.csv" if split == "train" else "val_M.csv"))
    if split == "val":
        f = f[f.image == "styled"].copy()
    assert f.source_record.is_unique
    expected = 84598 if split == "train" else 18124
    assert len(f) == expected
    pairs = np.sort(f.exact_pair.unique())
    order = np.random.default_rng(SEED).permutation(pairs)
    palettes = {p: NAMES[i % len(NAMES)] for i, p in enumerate(order)}
    f["palette"] = f.exact_pair.map(palettes)
    f["original_condition"] = f.image
    f["recorded_assignment"] = True
    if split == "val":
        f["INFO_keep"] = False
    cols = [
        "source_record",
        "style",
        "damage",
        "level",
        "seed",
        "palette",
        "original_condition",
        "INFO_keep",
        "recorded_assignment",
    ]
    return f[cols]


def assignment(row):
    # Independent of label, same parameters for both members of a matched pair.
    group = (
        f"pair:{row.exact_pair}"
        if row.exact_pair > 0
        else f"record:{row.source_record}"
    )
    digest = hashlib.sha256(f"color-export-v1|{row.split}|{group}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    return (
        int(rng.integers(1, 8)),
        int(rng.integers(0, 8)),
        int(rng.integers(1, 3)),
        seed,
        NAMES[int(rng.integers(0, len(NAMES)))],
    )


def plan_for(scope):
    plan = pd.read_csv(
        DATA / "site_plan.csv",
        usecols=["source_record", "label", "split", "exact_pair"],
    )
    assert len(plan) == 235368 and plan.source_record.is_unique
    ref = pd.concat([recorded("train"), recorded("val")], ignore_index=True)
    assert ref.source_record.is_unique
    if scope in ("study", "used", "rgb"):
        plan = plan[plan.source_record.isin(ref.source_record)].copy()
    plan = plan.merge(ref, on="source_record", how="left", validate="one_to_one")
    plan["INFO_keep"] = plan.INFO_keep.eq(True)
    plan["recorded_assignment"] = plan.recorded_assignment.eq(True)
    rgb = ROOT / "data/processed/rgb_train.npz"
    if rgb.exists():
        with np.load(rgb, allow_pickle=False) as z:
            rgb_ids = z["ids"][z["keep"]]
        plan["rgb_keep"] = plan.source_record.isin(rgb_ids)
    else:
        if scope == "rgb":
            raise FileNotFoundError(rgb)
        plan["rgb_keep"] = False
    if scope == "rgb":
        plan = plan[(plan.split == "val") | plan.rgb_keep].copy()
        assert len(plan) == len(rgb_ids) + 18124
    if scope == "used":
        plan = plan[(plan.split == "val") | plan.INFO_keep].copy()
        with np.load(
            ROOT / "data" / "processed" / "MINFO_data.npz", allow_pickle=False
        ) as z:
            train_ids = plan.loc[plan.split == "train", "source_record"].to_numpy()
            assert np.array_equal(np.sort(train_ids), np.sort(z["ids"]))
        assert len(plan) == 98840
    if scope == "study":
        assert len(plan) == 102722
    return plan.sort_values("source_record").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scope",
        choices=["all", "study", "used", "rgb"],
        default="all",
        help="all cleaned URLs; study matched train+val; used grayscale baseline eligible cohort; rgb RGB eligible cohort + full validation",
    )
    p.add_argument(
        "--conditions",
        choices=["styled", "both", "assigned"],
        default="styled",
        help="one styled image; both styled and RGB-degraded; or original training assignment and both validation conditions",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Private local output directory. Do not put it in a public Git repository.",
    )
    p.add_argument("--limit", type=int, help="Small local smoke export only")
    a = p.parse_args()
    if a.conditions == "assigned" and a.scope == "all":
        p.error("assigned requires study, used or rgb scope")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose an empty output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    plan = plan_for(a.scope)
    if a.limit is not None:
        plan = plan.head(a.limit)
    with np.load(BANK, allow_pickle=False) as z:
        ids, versions, offsets, packed = [
            z[k] for k in ("source_record", "version", "offsets", "bits")
        ]
    ix = np.searchsorted(ids, plan.source_record.to_numpy())
    assert (ix < len(ids)).all() and np.array_equal(ids[ix], plan.source_record)
    fields = [
        "source_record",
        "label",
        "split",
        "exact_pair",
        "grayscale_training_eligible",
        "rgb_training_eligible",
        "ecc",
        "version",
        "palette",
        "style",
        "damage",
        "level",
        "seed",
        "condition",
        "status",
        "image_path",
        "recorded_assignment",
    ]
    written = failed = 0
    with (a.out / "manifest.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for count, (i, row) in enumerate(zip(ix, plan.itertuples(index=False)), 1):
            if row.recorded_assignment:
                style, damage, level, seed, palette = (
                    int(row.style),
                    int(row.damage),
                    int(row.level),
                    int(row.seed),
                    row.palette,
                )
            else:
                style, damage, level, seed, palette = assignment(row)
            v = int(versions[i])
            meta = dict(
                source_record=int(row.source_record),
                label=int(row.label),
                split=row.split,
                exact_pair=int(row.exact_pair),
                grayscale_training_eligible=bool(row.INFO_keep),
                rgb_training_eligible=bool(row.rgb_keep),
                ecc="M",
                version=v,
                palette=palette,
                style=style,
                damage=damage,
                level=level,
                seed=seed,
                recorded_assignment=bool(row.recorded_assignment),
            )
            if a.conditions == "both" or (
                a.conditions == "assigned" and row.split == "val"
            ):
                conditions = ("styled", "degraded")
            elif a.conditions == "assigned":
                conditions = (row.original_condition,)
            else:
                conditions = ("styled",)
            if v == 0:
                failed += 1
                for cond in conditions:
                    writer.writerow(
                        meta
                        | dict(
                            condition=cond, status="capacity_exceeded", image_path=""
                        )
                    )
                continue
            n = 17 + 4 * v
            grid = np.unpackbits(
                packed[offsets[i] : offsets[i + 1]], count=n * n
            ).reshape(n, n)
            rgb = render_rgb(grid, style, palette)
            for cond in conditions:
                image = (
                    rgb if cond == "styled" else degrade_rgb(rgb, damage, level, seed)
                )
                rel = (
                    Path("images")
                    / row.split
                    / cond
                    / (str(row.source_record) + ".png")
                )
                dest = a.out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not cv.imwrite(str(dest), cv.cvtColor(image, cv.COLOR_RGB2BGR)):
                    raise OSError(dest)
                writer.writerow(
                    meta
                    | dict(
                        condition=cond, status="generated", image_path=rel.as_posix()
                    )
                )
                written += 1
            if count % 5000 == 0:
                print(
                    count, "of", len(plan), "records;", written, "RGB PNGs", flush=True
                )
    summary = dict(
        scope=a.scope,
        conditions=a.conditions,
        limited=a.limit is not None,
        records=len(plan),
        png_images=written,
        capacity_failed_records=failed,
        ecc="M",
        seed=SEED,
        note="RGB derivatives used for RGB-aligned training when assigned; not the original grayscale baseline training pixels. Private untrusted research data.",
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
