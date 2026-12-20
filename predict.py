"""Offline single-image demonstration; one feature vector, three trained models."""

import argparse
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from reconstruct_enhanced import reconstruct, vector
from model_io import score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument(
        "--generation",
        choices=["grayscale", "rgb", "both"],
        default="rgb",
        help="Original or RGB-retrained model generation",
    )
    p.add_argument("--model", choices=["all", "LGBM", "XGB", "RF"], default="all")
    p.add_argument(
        "--reconstruction", choices=["baseline", "E_multipoint"], default="E_multipoint"
    )
    a = p.parse_args()
    bgr = cv.imread(str(a.image), cv.IMREAD_COLOR)
    if bgr is None:
        p.error("Cannot read image")
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    candidate, ms = reconstruct(
        rgb,
        only_baseline=a.reconstruction == "baseline",
        early_exit=a.reconstruction == "E_multipoint",
    )[a.reconstruction]
    print("Reconstruction:", a.reconstruction)
    if candidate is None or not candidate.usable:
        print("Unresolved: no usable grid. Do not infer that the QR is safe.")
        return
    print(
        "Grid:",
        candidate.raw.shape,
        "representation:",
        candidate.channel,
        "threshold:",
        candidate.threshold,
    )
    features = vector(candidate.repaired)[None]
    for generation in (
        ["grayscale", "rgb"] if a.generation == "both" else [a.generation]
    ):
        print("Models:", generation)
        for name in ["LGBM", "XGB", "RF"] if a.model == "all" else [a.model]:
            prob = score(features, name, generation)[0]
            print(
                f"{name:5s} score={prob:.6f}  "
                + (
                    "UNRESOLVED"
                    if not np.isfinite(prob)
                    else "phishing"
                    if prob >= 0.5
                    else "legitimate"
                )
            )
    print(
        "Scores are research predictions, not guarantees of safety. No destination was opened."
    )


if __name__ == "__main__":
    main()
