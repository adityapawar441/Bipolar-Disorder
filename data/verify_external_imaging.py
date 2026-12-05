"""Evaluate the frozen MindScreen release on public TCP scans. Run from the project root."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import nibabel as nib
import numpy as np

from backend.app.ml.imaging import ARTIFACT
from data.verify_imaging import encode, export_slice, post_scan, summarize, verification_client


RELEASE = "1.1.3"
REPO = "OpenNeuroDatasets/ds005237"
RAW = f"https://raw.githubusercontent.com/{REPO}/{RELEASE}"
ARCHIVE = "https://s3.amazonaws.com/openneuro.org/ds005237"
MODES = ("high_sensitivity", "standard")


def fetch(url, limit):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "MindScreen-research-validation"}), timeout=75) as res:
                body = res.read(limit + 1)
            if len(body) > limit:
                raise ValueError("The release file exceeds its expected size.")
            return body
        except (HTTPError, URLError, TimeoutError) as error:
            if (isinstance(error, HTTPError) and error.code < 500) or attempt == 2:
                raise
            time.sleep(attempt + 1)


def release_file(path):
    pointer = fetch(f"{RAW}/{path}", 4096).decode().strip().rsplit("/", 1)[-1]
    target = re.fullmatch(r"(SHA256|MD5)E-s(\d+)--([a-f0-9]+)\..+", pointer)
    if not target:
        raise ValueError("Unrecognized checksum in the pinned dataset release.")
    algorithm, length, digest = target.groups()
    body = fetch(f"{ARCHIVE}/{path}", int(length))
    if len(body) != int(length) or hashlib.new(algorithm.lower(), body).hexdigest() != digest:
        raise ValueError("The public mirror differs from the pinned dataset release.")
    return body


def select_participants():
    # demos.tsv uses an NDA version line followed by CSV-formatted records.
    data = io.StringIO(release_file("phenotype/demos.tsv").decode("latin-1"), newline=None)
    next(data)
    rows = csv.DictReader(line for line in data if line.strip())
    sites = defaultdict(lambda: {"bipolar": [], "control": []})
    included = set()
    for row in rows:
        primary = row["Primary_Dx"].strip().upper()
        if row["Group"] == "Patient" and primary in {"BP1", "BPI"}:
            group = "bipolar"
        elif row["Group"] == "GenPop" and primary == row["Non-Primary_Dx"].strip() == "999":
            group = "control"
        else:
            continue
        sid = "sub-" + row["subjectkey"].replace("_", "")
        if sid in included:
            raise ValueError("Duplicate participant in the diagnostic table.")
        included.add(sid)
        sites[row["Site"]][group].append(sid)
    selected = []
    for site, groups in sorted(sites.items()):
        cases = sorted(groups["bipolar"])
        controls = sorted(groups["control"], key=lambda sid: hashlib.sha256(sid.encode()).digest())
        if len(controls) < len(cases):
            raise ValueError("Insufficient controls for within-site matching.")
        selected.extend((site, "bipolar", sid) for sid in cases)
        selected.extend((site, "control", sid) for sid in controls[:len(cases)])
    if not selected:
        raise ValueError("No eligible patients.")
    return selected


def scan_paths():
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{RELEASE}?recursive=1", 12_000_000))
    if tree["truncated"]:
        raise ValueError("Incomplete release file inventory.")
    paths = {}
    for entry in sorted(tree["tree"], key=lambda item: item["path"]):
        path = PurePosixPath(entry["path"])
        if path.parts[0].startswith("sub-") and path.parent.name == "anat" and path.name.endswith("_T1w.nii.gz"):
            paths.setdefault(path.parts[0], str(path))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-only", action="store_true", help="Verify selection without downloading any scans.")
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    selected = select_participants()
    paths = scan_paths()
    labels = [group for _, group, _ in selected]
    report = {"study": "OpenNeuro ds005237", "release": RELEASE,
              "cohort": dict(Counter(labels)), "site_counts": dict(Counter(site for site, _, _ in selected)),
              "missing_volume": sum(sid not in paths for _, _, sid in selected),
              "missing_by_group": dict(Counter(group for _, group, sid in selected if sid not in paths)),
              "source": f"https://openneuro.org/datasets/ds005237/versions/{RELEASE}",
              "selection": "All primary bipolar I cases and an equal number of controls per site. Controls had no primary or secondary diagnosis and were ordered by hash of public study ID. First available anatomical T1 per person. No replacement for missing scans."}
    if args.cohort_only:
        report["model_sha256"] = hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        print(json.dumps(report, indent=2))
        return
    outputs = defaultdict(list)
    with verification_client(args.artifact) as (client, digest), ThreadPoolExecutor(max_workers=3) as pool:
        report["model_sha256"] = digest
        def download(participant):
            path = paths.get(participant[2])
            return release_file(path) if path else None

        # Limit in-flight scans. None of the source files or participant-level results are saved.
        for batch in batched(selected, 3):
            for data in pool.map(download, batch):
                bodies = {"png": None, "jpeg85": None, "volume": data}
                if data:
                    nii = nib.Nifti1Image.from_bytes(gzip.decompress(data))
                    view = export_slice(np.asarray(nib.as_closest_canonical(nii).dataobj))
                    bodies.update(png=encode(view, "PNG"), jpeg85=encode(view, "JPEG"))
                for mode in MODES:
                    for kind, body in bodies.items():
                        outputs[(mode, kind)].append(post_scan(client, body, mode) if body else (None, None))
    for mode in MODES:
        report[mode] = {kind: summarize(labels, outputs[(mode, kind)]) for kind in ("png", "jpeg85", "volume")}
        report[mode]["jpeg85_changes_from_png"] = sum(
            p[0] != j[0] for p, j in zip(outputs[(mode, "png")], outputs[(mode, "jpeg85")]))
        for kind in ("png", "jpeg85", "volume"):
            metrics = report[mode][kind]
            metrics["api_rejected"] = metrics["rejected"] - report["missing_volume"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
