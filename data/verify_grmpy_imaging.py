"""Freeze or replay an independent GRMPY adult cohort through the imaging upload route."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
from tempfile import TemporaryDirectory
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from data.verify_external_imaging import MODES, fetch
from data.verify_imaging import encode, export_slice, post_scan, summarize, verification_client


DATASET = "ds008579"
RELEASE = "1.0.0"
TREE = "d8772055fef401cdf951cc8959f4e38e0a0ba8de"
SELECTION_SHA256 = "6102886e413c18e2f31c53d3576974cf6ea652f2e4752607f9a5a71081bd950d"
REPO = f"OpenNeuroDatasets/{DATASET}"
RAW = f"https://raw.githubusercontent.com/{REPO}/{RELEASE}"
ARCHIVE = f"https://s3.amazonaws.com/openneuro.org/{DATASET}"
SCANNER_KEYS = ("InstitutionName", "Manufacturer", "ManufacturersModelName", "MagneticFieldStrength",
                "MRAcquisitionType", "ProtocolName")
FORMATS = ("png", "jpeg85", "volume")


def inventory():
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{TREE}?recursive=1", 18_000_000))
    if tree["truncated"] or tree["sha"] != TREE:
        raise ValueError("The pinned GRMPY file inventory could not be verified.")
    return {item["path"]: item["sha"] for item in tree["tree"] if item["type"] == "blob"}


def pinned_blob(path, tree):
    body = fetch(f"{RAW}/{path}", 500_000)
    header = f"blob {len(body)}\0".encode()
    if hashlib.sha1(header + body).hexdigest() != tree[path]:
        raise ValueError("Release file disagrees with the pinned GRMPY tree.")
    return body


def acquisition(person, tree):
    path = f"{person}/ses-1/anat/{person}_ses-1_rec-refaced_T1w.json"
    if path not in tree:
        return ("unknown",) * len(SCANNER_KEYS)
    sidecar = json.loads(pinned_blob(path, tree))
    return tuple(str(sidecar.get(key, "unknown")) for key in SCANNER_KEYS)


def select(tree):
    description = json.loads(pinned_blob("dataset_description.json", tree))
    if description["Name"] != "GRMPY" or description["DatasetDOI"] != f"doi:10.18112/openneuro.{DATASET}.v{RELEASE}":
        raise ValueError("Unexpected study or release.")
    dictionary = json.loads(pinned_blob("participants.json", tree))
    for field, meaning in (("dx_bp", "Bipolar disorder"), ("dx_none", "No psychiatric diagnosis")):
        if not dictionary[field]["Description"].startswith(meaning) or dictionary[field]["Levels"] != {"1": "Present", "0": "Absent"}:
            raise ValueError("Unexpected diagnostic dictionary.")
    records = csv.DictReader(io.StringIO(pinned_blob("participants.tsv", tree).decode("utf-8-sig")), delimiter="\t")
    flags = [field for field in records.fieldnames if field.startswith("dx_") and field not in {"dx_none", "dx_pscat"}]
    flow = Counter(dict.fromkeys(("missing_age", "under_18", "adult_other_or_unclear_diagnosis",
                                  "eligible_controls_not_sampled"), 0))
    case_age = Counter(dict.fromkeys(("missing_age", "under_18", "adult"), 0))
    eligible = {}
    people = set()
    for row in records:
        person = row["participant_id"]
        if person in people or not re.fullmatch(r"sub-[a-zA-Z0-9]+", person):
            raise ValueError("Repeated or invalid GRMPY participant identifier.")
        people.add(person)
        try:
            age = float(row["age"])
        except ValueError:
            age = math.nan
        age_group = "missing_age" if not math.isfinite(age) else "under_18" if age < 18 else "adult"
        if row["dx_bp"] == "1":
            case_age[age_group] += 1
        if age_group != "adult":
            flow[age_group] += 1
        elif row["dx_bp"] == "1":
            if row["dx_none"] == "1":
                raise ValueError("Conflicting bipolar and no-diagnosis status.")
            eligible[person] = "bipolar"
        elif row["dx_none"] == "1" and row["dx_pscat"] == "noDSMdx" and all(row[k] == "0" for k in flags):
            eligible[person] = "control"
        else:
            flow["adult_other_or_unclear_diagnosis"] += 1

    strata = defaultdict(lambda: {"bipolar": [], "control": []})
    with ThreadPoolExecutor(max_workers=8) as pool:
        for person, key in zip(eligible, pool.map(lambda p: acquisition(p, tree), eligible)):
            strata[key][eligible[person]].append(person)
    selected = []
    matched = []
    for key, groups in sorted(strata.items()):
        cases = sorted(groups["bipolar"])
        controls = sorted(groups["control"], key=lambda p: hashlib.sha256(p.encode()).digest())
        if len(controls) < len(cases):
            raise ValueError("Insufficient diagnostically verified adult controls in an acquisition stratum.")
        selected.extend((p, "bipolar") for p in cases)
        selected.extend((p, "control") for p in controls[:len(cases)])
        flow["eligible_controls_not_sampled"] += len(controls) - len(cases)
        matched.append({**dict(zip(SCANNER_KEYS, key)), "bipolar": len(cases), "control": len(cases),
                        "eligible_controls": len(controls)})
    if not selected:
        raise ValueError("Empty GRMPY cohort.")
    selected = sorted(selected)
    paths = []
    for person, group in selected:
        path = f"{person}/ses-1/anat/{person}_ses-1_rec-refaced_T1w.nii.gz"
        paths.append(path if path in tree else None)
    missing = Counter(group for (_, group), path in zip(selected, paths) if not path)
    fingerprint = hashlib.sha256("\n".join(f"{p}\t{g}" for p, g in selected).encode()).hexdigest()
    if fingerprint != SELECTION_SHA256:
        raise ValueError("Selection differs from the prospectively frozen GRMPY cohort.")
    report = {
        "study": f"OpenNeuro {DATASET} (GRMPY)", "release": RELEASE, "git_tree": TREE,
        "source": f"https://openneuro.org/datasets/{DATASET}/versions/{RELEASE}",
        "selection": "All adults with dx_bp=1 (any bipolar spectrum). Controls require dx_none=1, "
                     "dx_pscat=noDSMdx and all other binary diagnosis flags absent. Equal numbers per "
                     "T1 site and acquisition stratum, controls ordered by SHA256 of public ID. "
                     "Session 1 refaced T1; missing scans and API rejections count as unsuccessful.",
        "unique_participants": len(people), "excluded": dict(flow), "age_among_bipolar_cases": dict(case_age),
        "cohort": dict(Counter(g for _, g in selected)), "acquisition_strata": matched,
        "selection_sha256": fingerprint, "missing_volume": sum(missing.values()),
        "missing_by_group": {g: missing[g] for g in ("bipolar", "control")},
    }
    if len(selected) + sum(flow.values()) != len(people):
        raise ValueError("Cohort selection does not account for every release participant.")
    return [g for _, g in selected], paths, report


def verified_scan(path, tree, cache):
    if path is None:
        return None
    pointer = pinned_blob(path, tree).decode().strip().rsplit("/", 1)[-1]
    target = re.fullmatch(r"SHA256E-s(\d+)--([a-f0-9]{64})\.nii\.gz", pointer)
    if not target:
        raise ValueError("Unexpected annex pointer in the GRMPY release.")
    length, digest = target.groups()
    local = cache / (digest + ".nii.gz") if cache is not None else None
    if local is not None and local.is_file():
        cached = local.read_bytes()
        if len(cached) == int(length) and hashlib.sha256(cached).hexdigest() == digest:
            return cached
    body = fetch(f"{ARCHIVE}/{path}", int(length))
    if len(body) != int(length) or hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("T1 bytes disagree with the pinned GRMPY release.")
    if local is not None:
        with TemporaryDirectory(dir=cache) as staging:
            partial = Path(staging) / local.name
            partial.write_bytes(body)
            partial.replace(local)
    return body


def replay(artifact, labels, paths, tree, cache, missing):
    outputs = defaultdict(list)
    with verification_client(artifact) as (client, digest):
        for path in paths:
            volume = verified_scan(path, tree, cache)
            bodies = {"png": None, "jpeg85": None, "volume": volume}
            if volume is not None:
                image = nib.Nifti1Image.from_bytes(gzip.decompress(volume))
                view = export_slice(np.asarray(nib.as_closest_canonical(image).dataobj))
                bodies.update(png=encode(view, "PNG"), jpeg85=encode(view, "JPEG"))
            for mode in MODES:
                for kind, body in bodies.items():
                    outputs[mode, kind].append(post_scan(client, body, mode) if body else (None, None))
    report = {"model_sha256": digest}
    for mode in MODES:
        report[mode] = {}
        for kind in FORMATS:
            stats = summarize(labels, outputs[mode, kind])
            stats["api_rejected"] = stats["rejected"] - missing
            report[mode][kind] = stats
        report[mode]["jpeg85_changes_from_png"] = sum(
            p[0] != j[0] for p, j in zip(outputs[mode, "png"], outputs[mode, "jpeg85"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path,
                        help="Replay this frozen artifact. Omit to verify cohort selection only.")
    parser.add_argument("--cache", type=Path, help="Optional private scratch directory for checksum-verified T1 files.")
    parser.add_argument("--prepare", action="store_true", help="Verify and cache selected T1 files without scoring.")
    parser.add_argument("--output", type=Path, help="Save aggregate JSON in this file.")
    args = parser.parse_args()
    if args.prepare and (args.artifact or args.cache is None):
        parser.error("--prepare requires a cache and cannot be combined with scoring")
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    tree = inventory()
    labels, paths, report = select(tree)
    if args.prepare:
        with ThreadPoolExecutor(max_workers=3) as pool:
            report["verified_t1_files"] = sum(pool.map(lambda p: verified_scan(p, tree, args.cache) is not None, paths))
    if args.artifact:
        report.update(replay(args.artifact, labels, paths, tree, args.cache, report["missing_volume"]))
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
