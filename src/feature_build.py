#!/usr/bin/env python3
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from alfa_convert import reconstruct
from extract_features import extract_features, FEATURE_NAMES

ID_COLS = ["id", "variant", "split", "host", "label", "module_style", "eye_outer", "logo", "ec", "version"]


def work(a):
    rec, data, modes, norm, scope = a
    base = {k: rec[k] for k in ID_COLS if k in rec}
    outs = {}
    nan = {k: np.nan for k in FEATURE_NAMES}

    raw_label = rec.get("label")
    if isinstance(raw_label, str):
        label_str = "legitimate" if raw_label.lower() in ("legitimate", "legit") else "phishing"
    else:
        label_str = "legitimate" if int(raw_label) == 0 else "phishing"

    if "true" in modes:
        candidates = [
            Path(data) / "grids_true" / label_str / f"{rec['id']}.npz",
            Path(data) / "grids" / f"{rec['id']}.npz",
        ]
        z = None
        for p in candidates:
            if p.exists():
                z = np.load(p)
                break
        if z is None:
            outs["true"] = {**base, "recon_ok": 0, "version_detected": -1, "fmt_ok": 0,
                            "fail_reason": "grid_not_found", **nan}
        else:
            g = z["grid"].copy()
            if "logo_mask" in z:
                g[z["logo_mask"].astype(bool)] = 2
            outs["true"] = {**base, "recon_ok": 1, "version_detected": int(rec["version"]), "fmt_ok": 1,
                            "fail_reason": "", **extract_features(g, norm, scope)}

    if {"raw", "fast"} & set(modes):
        img_path = rec.get("image_path", rec.get("path"))
        img = cv2.imread(str(Path(data) / img_path))
        r = None
        if img is not None:
            try:
                r = reconstruct(img)
            except Exception:
                r = None

        if r is not None and r.ok:
            grid_raw = r.grid_raw.copy()
            grid_fast = r.grid_fast.copy()
            _diff = int((grid_raw != grid_fast).sum())
            for m, g in (("raw", grid_raw), ("fast", grid_fast)):
                if m not in modes:
                    continue
                outs[m] = {**base, "recon_ok": 1, "version_detected": r.version, "fmt_ok": int(r.fmt_ok),
                           "fail_reason": r.fail_reason, "cells_changed": _diff,
                           **extract_features(g, norm, scope)}
        else:
            fail = "unreadable_or_exception" if r is None else r.fail_reason
            for m in ("raw", "fast"):
                if m not in modes:
                    continue
                outs[m] = {**base, "recon_ok": 0, "version_detected": -1, "fmt_ok": 0,
                           "fail_reason": fail, "cells_changed": 0, **nan}

    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fancy_qr_ds")
    ap.add_argument("--out", default="results/features")
    ap.add_argument("--modes", nargs="+", default=["true", "raw", "fast"], choices=["true", "raw", "fast"])
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--scope", default="data", choices=["data", "full"])
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    meta = pd.read_csv(Path(a.data) / "metadata.csv")
    img_col = "image_path" if "image_path" in meta.columns else "path"
    meta = meta[meta[img_col].apply(lambda p: (Path(a.data) / p).exists())]

    if a.variants:
        meta = meta[meta["variant"].isin(a.variants)]
    if a.limit:
        meta = meta.head(a.limit)

    tasks = [(r, a.data, a.modes, not a.no_normalize, a.scope) for r in meta.to_dict("records")]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(work, tasks, chunksize=8))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for m in a.modes:
        df = pd.DataFrame([r[m] for r in results])
        tag = f"{m}_{a.scope}" + ("_raw-counts" if a.no_normalize else "")
        df.to_csv(out / f"features_{tag}.csv", index=False)
        print(f"[+] {tag}: {len(df)} rows, recon_ok={df.recon_ok.mean():.3f}")
        if "cells_changed" in df.columns:
            print(f"    cells_changed: mean={df['cells_changed'].mean():.2f}, "
                  f"min={df['cells_changed'].min()}, max={df['cells_changed'].max()}")


if __name__ == "__main__":
    main()
