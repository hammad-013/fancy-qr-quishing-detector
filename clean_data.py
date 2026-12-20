"""Offline cleaning of the pinned UCI 967 release. Python 3.12, tldextract==5.4.0."""

import argparse
import csv
import hashlib
import ipaddress
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit
import tldextract

SOURCE = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def comparison(u):
    """Duplicate comparison only. Never serialize this key as the payload."""
    p = urlsplit(u)
    host = (p.hostname or "").lower().rstrip(".")
    if not host or p.scheme not in ("http", "https"):
        raise ValueError("Unexpected host or scheme")
    port = p.port
    net = p.netloc
    if "@" not in net and ":" not in host:
        net = host
        if port is not None and (p.scheme, port) not in [("http", 80), ("https", 443)]:
            net += ":" + str(port)
    key = (
        p.scheme,
        net,
        p.path or "/",
        p.query,
        p.fragment,
        "?" in u.partition("#")[0],
        "#" in u,
    )
    return host, digest(repr(key).encode("utf-8"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        for i, r in enumerate(reader, 1):
            if None in r or None in r.values() or r["label"] not in ("0", "1"):
                raise ValueError(f"Invalid record {i}")
            yield i, r


def main(src, out):
    if digest(src.read_bytes()) != SOURCE or tldextract.__version__ != "5.4.0":
        raise ValueError("Expected the original UCI CSV and tldextract 5.4.0")
    psl = tldextract.TLDExtract(
        suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
    )
    labels = defaultdict(int)
    for i, r in records(src):
        _, key = comparison(r["URL"])
        labels[key] |= 1 << int(r["label"])
    if i != 235795 or sum(v == 3 for v in labels.values()) != 1:
        raise ValueError("Unexpected release or comparison key counts")
    out.mkdir(parents=True, exist_ok=False)
    first = {}
    with (
        (out / "PhiUSIIL_clean.csv").open("x", encoding="utf-8", newline="") as clean,
        (out / "PhiUSIIL_exclusions.csv").open(
            "x", encoding="utf-8", newline=""
        ) as log,
    ):
        save = csv.writer(clean, lineterminator="\n")
        audit = csv.writer(log, lineterminator="\n")
        base = [
            "source_record",
            "source_filename",
            "uci_label",
            "label",
            "url_sha256",
            "comparison_group",
        ]
        save.writerow(
            base
            + [
                "url",
                "url_char_length",
                "url_byte_length",
                "host",
                "site",
                "registry_domain",
            ]
        )
        audit.writerow(base + ["reason", "retained_source_record"])
        for i, r in records(src):
            url = r["URL"]
            b = url.encode("utf-8")
            host, key = comparison(url)
            lab = int(r["label"])
            row = [i, r["FILENAME"], lab, 1 - lab, digest(b), key]
            if labels[key] == 3:
                audit.writerow(row + ["conflicting_comparison_labels", ""])
            elif b in first:
                audit.writerow(row + ["exact_duplicate", first[b]])
            else:
                first[b] = i
                try:
                    ipaddress.ip_address(host)
                    site = registry = host
                except ValueError:
                    g = psl(host)
                    site = g.top_domain_under_public_suffix or host
                    registry = g.top_domain_under_registry_suffix or host
                save.writerow(row + [url, len(url), len(b), host, site, registry])
    print("Retained", len(first), "Excluded", i - len(first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("new_output_directory", type=Path)
    a = parser.parse_args()
    main(a.source, a.new_output_directory)
