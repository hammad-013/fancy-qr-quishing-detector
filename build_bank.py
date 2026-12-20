"""Rebuild the exact private ECC-M bank from the pinned UCI 967 CSV.
Uses the frozen retained-record manifest, original encoder layout and score
rules, plus the independent Nayuki C encoder check. No URL is opened.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from bisect import bisect_left
from importlib.metadata import version

import numpy as np
from qrcode import QRCode, base, constants

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "data" / "private"
PLAN = ROOT / "data" / "design" / "site_plan.csv"
RAW_SHA = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
BANK_SHA = "e1ddb4383c1c65363136ab6ec9faeaaa0ba0a4690727d6b71314c1e0af14a3d8"
N = 235368


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(source, temp):
    require(sha(source) == RAW_SHA, "Expected original UCI 967 CSV (checksum mismatch)")
    with PLAN.open(encoding="utf8", newline="") as f:
        p = list(csv.DictReader(f))
    require(len(p) == N, "Unexpected design manifest")
    retained = {int(x["source_record"]): x for x in p}
    require(len(retained) == N, "Duplicate record IDs")
    ids = []
    with (
        source.open(encoding="utf-8-sig", newline="") as f,
        (temp / "inputs.bin").open("wb") as out,
    ):
        for rec, row in enumerate(csv.DictReader(f, strict=True), 1):
            r = retained.get(rec)
            if r is None:
                continue
            payload = row["URL"].encode("utf-8")
            require(
                1 - int(row["label"]) == int(r["label"])
                and len(payload) == int(r["url_byte_length"])
                and hashlib.sha256(payload).hexdigest() == r["url_sha256"],
                "Pinned record identity mismatch",
            )
            require(
                payload.startswith((b"http://", b"https://")), "Unexpected payload type"
            )
            out.write(struct.pack("<II", rec, len(payload)) + payload)
            ids.append(rec)
    require(
        rec == 235795 and ids == list(retained) and len(ids) == N,
        "Cleaned selection mismatch",
    )
    print(
        "Verified frozen cleaning manifest:",
        len(ids),
        "retained, 427 excluded",
        flush=True,
    )


def tables(temp):
    require(version("qrcode") == "8.3.1", "Use pinned qrcode version")
    caps = []
    with (temp / "tables.bin").open("wb") as f:
        for v in range(1, 41):
            blocks = base.rs_blocks(v, constants.ERROR_CORRECT_M)
            k = sum(x.data_count for x in blocks)
            p = blocks[0].total_count - blocks[0].data_count
            caps.append(k - (2 if v <= 9 else 3))
            f.write(struct.pack("<III", k, len(blocks), p))
            q = QRCode(version=v, error_correction=constants.ERROR_CORRECT_M, border=0)
            q.data_cache = []
            for mask in range(8):
                q.makeImpl(False, mask)
                f.write(bytes(x for r in q.modules for x in r))
            q.map_data = lambda *args: None
            q.makeImpl(False, 0)
            n = 17 + 4 * v
            pos = []
            for j, right in enumerate(range(n - 1, 0, -2)):
                right -= int(right <= 6)
                for y in range(n) if j % 2 else reversed(range(n)):
                    for x in (right, right - 1):
                        if q.modules[y][x] is None:
                            pos.append(y * n + x)
            length = 8 * sum(x.total_count for x in blocks)
            require(length <= len(pos) < length + 8, "Layout position count")
            f.write(struct.pack("<%dH" % length, *pos[:length]))
    return caps


def compile_and_run(temp, workers):
    src = ROOT / "encoder"
    for n in ["qrcodegen.c", "qrcodegen.h", "batch.cpp"]:
        shutil.copy2(src / n, temp / n)
    subprocess.run(
        ["gcc", "-O3", "-c", "qrcodegen.c", "-o", "reference.o"], cwd=temp, check=True
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-fopenmp",
            "-O3",
            "batch.cpp",
            "reference.o",
            "-o",
            "batch",
        ],
        cwd=temp,
        check=True,
    )
    subprocess.run(
        ["./batch", "inputs.bin", "full.raw", "2048"],
        cwd=temp,
        check=True,
        env=dict(os.environ, OMP_NUM_THREADS=str(workers)),
    )


def pack(temp, caps):
    idx = np.zeros(N, np.int32)
    v = np.zeros(N, np.uint8)
    m = np.full(N, 255, np.uint8)
    s = np.zeros((N, 8), np.uint16)
    offs = np.zeros(N + 1, np.int64)
    bits = bytearray()
    with (temp / "inputs.bin").open("rb") as inp, (temp / "full.raw").open("rb") as out:
        for j in range(N):
            rec, length = struct.unpack("<II", inp.read(8))
            require(len(inp.read(length)) == length, "Short input")
            i, e, version_id, mask, *scores = struct.unpack("<IBBB8i", out.read(39))
            expected = bisect_left(caps, length) + 1
            require(
                i == rec
                and e == 1
                and version_id == (expected if expected <= 40 else 0),
                "Encoding record/version mismatch",
            )
            idx[j] = rec
            if version_id:
                require(
                    mask == scores.index(min(scores))
                    and min(scores) > 0
                    and max(scores) < 65536,
                    "Mask score",
                )
                v[j] = version_id
                m[j] = mask
                s[j] = scores
                length_bytes = ((17 + 4 * version_id) ** 2 + 7) // 8
                payload = out.read(length_bytes)
                require(
                    len(payload) == length_bytes and not payload[-1] & 127,
                    "Packed data length/padding",
                )
                bits.extend(payload)
            offs[j + 1] = len(bits)
        require(not inp.read(1) and not out.read(1), "Unexpected trailing data")
    require(int((v > 0).sum()) == 235360, "Capacity count mismatch")
    dest = temp / "TRUE_M.npz"
    np.savez(
        dest,
        source_record=idx,
        version=v,
        mask=m,
        scores=s,
        bits=np.frombuffer(bits, np.uint8),
        offsets=offs,
    )
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    dest = PRIVATE / "TRUE_M.npz"
    if dest.exists():
        require(sha(dest) == BANK_SHA, "Existing bank differs; move it aside first")
        print("PASS: existing verified bank", dest)
        return
    with tempfile.TemporaryDirectory(prefix=".bank-", dir=PRIVATE) as td:
        temp = Path(td)
        inputs(a.csv, temp)
        caps = tables(temp)
        compile_and_run(temp, a.workers)
        f = pack(temp, caps)
        require(
            sha(f) == BANK_SHA,
            "Generated matrix bank differs from the original archive",
        )
        f.replace(dest)
    print(
        "PASS: exact original ECC-M bank (235,360 usable matrices, 8 capacity failures)."
    )
    print(dest)


if __name__ == "__main__":
    main()
