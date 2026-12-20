#!/usr/bin/env python3
"""
FAST ablation on the FAST-evaluation dataset. One reconstruction per image, then the SAME raw grid is
post-processed with different FAST configurations:

  raw | F | A | S | T | FAST (F+A+S+T) | FAST+info (also repairs format/version bits)

Reported per (condition x variant): accuracy on each component's cells (F/A/S/T), whole function-pattern accuracy,
exact-grid match, and data-module accuracy (must be identical across configs: FAST never touches data modules).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import qr_tables as T
from alfa_convert import reconstruct, fast_recover

CONFIGS = {"raw": None, "F": ("F", False), "A": ("A", False), "S": ("S", False), "T": ("T", False),
           "FAST": ("FAST", False), "FAST+info": ("FAST", True)}


def one(a):
    rec, data = a
    row = dict(id=rec["id"], variant=rec["variant"], ok=0, version_ok=0)
    img = cv2.imread(str(Path(data) / rec["path"]))
    z = np.load(Path(data) / "grids" / f"{rec['id']}.npz")
    truth, logo = z["grid"], z["logo_mask"].astype(bool)
    try:
        r = reconstruct(img)
    except Exception:
        return row
    if not r.ok:
        return row
    row["ok"], row["version_ok"], row["fmt_ok_raw"] = 1, int(r.version == int(rec["version"])), int(r.fmt_ok)
    if not row["version_ok"]:
        return row
    v = r.version
    fm, cm, keep = T.function_masks(v), T.component_masks(v), ~logo
    for name, cfg in CONFIGS.items():
        g = r.grid_raw if cfg is None else fast_recover(r.grid_raw, v, fix_format=cfg[1], parts=cfg[0])
        for k in "FAST":
            m = cm[k] & keep
            row[f"{k}_acc|{name}"] = float((g[m] == truth[m]).mean())
        m = fm["known"] & keep
        row[f"func_acc|{name}"] = float((g[m] == truth[m]).mean())
        m = fm["data"] & keep
        row[f"data_acc|{name}"] = float((g[m] == truth[m]).mean())
        m = fm["info"] & keep
        row[f"info_acc|{name}"] = float((g[m] == truth[m]).mean())
        row[f"exact|{name}"] = int(np.array_equal(g[keep], truth[keep]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fast_eval_ds")
    ap.add_argument("--results", default="results/fast_ablation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    meta = pd.read_csv(Path(a.data) / "metadata.csv")
    if a.limit:
        meta = meta.head(a.limit)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, [(r, a.data) for r in meta.to_dict("records")], chunksize=8))
    df = meta.merge(pd.DataFrame(res), on=["id", "variant"])
    out = Path(a.results)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    d = df[df.version_ok == 1]
    pd.set_option("display.width", 220)
    cov = df.groupby(["variant", "condition"]).agg(n=("id", "size"), recon_ok=("ok", "mean"), version_ok=("version_ok", "mean")).round(3)
    print("\n=== coverage (rows where reconstruction failed are EXCLUDED from the tables below; report this too) ===")
    print(cov.to_string())
    cov.to_csv(out / "coverage.csv")
    print(f"reconstruction ok={df.ok.mean():.3f} version_ok={df.version_ok.mean():.3f} (rows={len(df)})")
    for metric in ("exact", "func_acc"):
        cols = [f"{metric}|{c}" for c in CONFIGS]
        t = d.groupby(["variant", "condition"])[cols].mean().round(3)
        t.columns = list(CONFIGS)
        print(f"\n=== {metric}: raw vs FAST components (by variant, condition) ===\n{t.to_string()}")
        t.to_csv(out / f"{metric}_by_condition.csv")
    t = d.groupby(["variant", "condition"])[[f"{k}_acc|{c}" for k in "FAST" for c in ("raw", "FAST")]].mean().round(3)
    print(f"\n=== per-component cell accuracy, raw vs FAST ===\n{t.to_string()}")
    t.to_csv(out / "component_acc.csv")
    chk = d[[f"data_acc|{c}" for c in CONFIGS]].round(6)
    print("\ndata-module accuracy identical across all FAST configs:", bool((chk.nunique(axis=1) == 1).all()))
    t = d.groupby(["variant", "condition"])[[f"info_acc|{c}" for c in ("raw", "FAST", "FAST+info")]].mean().round(3)
    print(f"\n=== format/version-info cell accuracy ===\n{t.to_string()}")


if __name__ == "__main__":
    main()
