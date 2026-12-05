"""Replay the frozen 44-person imaging holdout through the upload route. Run from the project root."""
import argparse
import csv
import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from backend.app.ml import imaging
from backend.app.routers.imaging import router

TRAIN_DIGEST = "181393753c161f435d96ed81328f33089188d25901714d5ee275b887f8ac6cc9"
TEST_DIGEST = "7a570684357e2774f0b862ef188eb41ec95dec101eb733017ce778b9e60096e5"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "mindscreen_imaging" / "mindscreen_imaging"


@contextmanager
def verification_client(path):
    """Use the real loader and upload routes, with one artifact pinned for this local replay."""
    app = FastAPI()
    app.include_router(router, prefix="/api")
    with patch.object(imaging, "ARTIFACT", path):
        imaging.artifact.cache_clear()
        try:
            model = imaging.artifact()
            with TestClient(app) as client:
                yield client, model["artifact_sha256"]
        finally:
            imaging.artifact.cache_clear()


def frozen_split(data):
    with (data / "metadata_all_t1.csv").open(encoding="utf-8-sig", newline="") as source:
        people = sorted((r["participant_id"], r["diagnosis"].lower()) for r in csv.DictReader(source)
                        if r["diagnosis"].lower() in {"bipolar", "control"})
    if len(people) != len({pid for pid, _ in people}):
        raise ValueError("Repeated participant ID.")
    train, test = train_test_split(people, test_size=0.25, random_state=42,
                                   stratify=[int(g == "bipolar") for _, g in people])
    for group, expected in [(train, TRAIN_DIGEST), (test, TEST_DIGEST)]:
        participant_labels = "\n".join(f"{p}\t{label}" for p, label in sorted(group))
        digest = hashlib.sha256(participant_labels.encode()).hexdigest()
        if digest != expected:
            raise ValueError("The dataset differs from the original training and holdout split.")
    return train, test


def encode(image, fmt, quality=85):
    out = io.BytesIO()
    image.save(out, format=fmt, **({"quality": quality} if fmt == "JPEG" else {}))
    return out.getvalue()


def export_slice(vol):
    central = vol[:, :, vol.shape[2] // 2]
    low, high = np.percentile(central, [1, 98])
    pixels = (255 * np.clip((central - low) / (high - low), 0, 1)).astype(np.uint8)
    return Image.fromarray(pixels).resize((180, 180), Image.Resampling.BILINEAR)


def fixed_cube(volume):
    # Reconstruct the independent, fixed 32-cube comparator used before model selection changed.
    low, high = np.percentile(volume[::4, ::4, ::4], [1, 98])
    grid = np.meshgrid(*(np.linspace(0, n - 1, 32) for n in volume.shape), indexing="ij")
    sampled = map_coordinates(volume, grid, order=1, prefilter=False)
    return np.clip((sampled - low) / (high - low), 0, 1).astype(np.float32).ravel()


def post_scan(client, body, mode):
    res = client.post("/api/imaging/predict", params={"operating_point": mode}, content=body, headers={"Content-Type": "application/octet-stream"})
    if res.status_code in {413, 422}:
        return None, None
    res.raise_for_status()
    value = res.json()
    if value.get("operating_point") != mode:
        raise ValueError("The response used a different operating mode.")
    fmt = "png" if body.startswith(b"\x89PNG") else "jpeg" if body.startswith(b"\xff\xd8\xff") else "nifti"
    if value["input_format"] != fmt or value["modality"] != ("volume" if fmt == "nifti" else "image"):
        raise ValueError("The response input format or modality differs from the submitted bytes.")
    score, threshold = value["model_score"], value["decision_threshold"]
    if not (0 <= score <= 1 and 0 <= threshold <= 1):
        raise ValueError("Invalid score or cutoff.")
    if threshold != value["benchmark"]["decision_threshold"]:
        raise ValueError("The prediction cutoff differs from its published benchmark.")
    expected = "bipolar" if score >= threshold else "control"
    if expected != value["predicted_group"]:
        raise ValueError("HTTP prediction disagrees with its returned score and cutoff.")
    return value["predicted_group"], value["model_score"]


def summarize(labels, outputs):
    if len(labels) != len(outputs):
        raise ValueError("Every selected participant must have a prediction, rejection or missing scan.")
    predicted = [p for p, _ in outputs]
    accepted = [i for i, p in enumerate(predicted) if p is not None]
    tp = sum(t == "bipolar" and p == t for t, p in zip(labels, predicted))
    tn = sum(t == "control" and p == t for t, p in zip(labels, predicted))
    fp = sum(t == "control" and p == "bipolar" for t, p in zip(labels, predicted))
    fn = sum(t == "bipolar" and p == "control" for t, p in zip(labels, predicted))
    n, positives = len(labels), labels.count("bipolar")
    sensitivity, specificity = tp / positives, tn / (n - positives)
    ci = binomtest(tp + tn, n).proportion_ci(method="wilson")
    sensitivity_ci = binomtest(tp, positives).proportion_ci(method="wilson")
    accepted_truth = [int(labels[i] == "bipolar") for i in accepted]
    return {
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "accepted": len(accepted), "rejected": n - len(accepted), "rejected_bipolar": positives - tp - fn,
        "rejected_control": n - positives - tn - fp, "correct": tp + tn, "total": n,
        "accuracy": round((tp + tn) / n, 4), "accuracy_ci_95": [round(ci.low, 4), round(ci.high, 4)],
        "sensitivity_ci_95": [round(sensitivity_ci.low, 4), round(sensitivity_ci.high, 4)],
        "sensitivity": round(sensitivity, 4), "specificity": round(specificity, 4),
        "balanced_accuracy": round((sensitivity + specificity) / 2, 4),
        "accepted_roc_auc": round(float(roc_auc_score(accepted_truth, [outputs[i][1] for i in accepted])), 4)
                            if len(set(accepted_truth)) == 2 else None,
    }


def replay(data, client, mode):
    train, test = frozen_split(data)
    train_x, test_x, train_y = [], [], []
    voxel_hashes = set()
    outputs = {"png": [], "jpeg": [], "jpeg_quality_60": [], "volume": []}
    supplied = []
    raw_slice_checks = []
    for is_train, group in [(True, train), (False, test)]:
        for pid, diagnosis in group:
            path = data / "raw" / diagnosis / f"{pid}_T1w.nii.gz"
            volume = np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj)
            digest = hashlib.sha256(volume.tobytes()).digest()
            if digest in voxel_hashes:
                raise ValueError("The same voxel data were supplied for more than one participant.")
            voxel_hashes.add(digest)
            if is_train:
                train_x.append(fixed_cube(volume))
                train_y.append(int(diagnosis == "bipolar"))
                continue
            test_x.append(fixed_cube(volume))
            preview = data / "preview" / f"{diagnosis}_{pid}.png"
            supplied.append(preview.is_file())
            if preview.is_file():
                with Image.open(preview) as source:
                    image = source.convert("RGB")
                png = preview.read_bytes()
                raw_slice_checks.append((diagnosis, post_scan(client, encode(export_slice(volume), "PNG"), mode)[0]))
            else:
                image = export_slice(volume)
                png = encode(image, "PNG")
            # Only bytes cross the API boundary. Metadata and filenames stay with the evaluator.
            for key, content in (("png", png), ("jpeg", encode(image, "JPEG")),
                                 ("jpeg_quality_60", encode(image, "JPEG", quality=60)), ("volume", path.read_bytes())):
                outputs[key].append(post_scan(client, content, mode))
    model = LogisticRegression(C=1, class_weight="balanced", max_iter=500).fit(np.stack(train_x), train_y)
    scores = model.predict_proba(np.stack(test_x))[:, 1]
    outputs["fixed_32cube"] = [("bipolar" if x >= .5 else "control", float(x)) for x in scores]
    benchmark = client.get("/api/imaging/benchmark")
    benchmark.raise_for_status()
    modalities = benchmark.json()["modalities"]
    fixed = modalities["volume"]["model_baseline"]
    reported = {k: (v if mode == "high_sensitivity" else v["standard_operating_point"])
                for k, v in modalities.items()}
    if "at_sensitivity_cutoff" in fixed:
        cutoff = fixed["at_sensitivity_cutoff"]["decision_threshold"]
        outputs["fixed_32cube_at_development_cutoff"] = [
            ("bipolar" if x >= cutoff else "control", float(x)) for x in scores
        ]
    labels = [y for _, y in test]
    report = {k: summarize(labels, arr) for k, arr in outputs.items()}
    expected = {"png": reported["image"], "jpeg": reported["image"]["jpeg_quality_85"],
                "volume": reported["volume"], "fixed_32cube": fixed}
    if "at_sensitivity_cutoff" in fixed:
        expected["fixed_32cube_at_development_cutoff"] = fixed["at_sensitivity_cutoff"]
    for name, published in expected.items():
        for key in ("confusion", "rejected", "accuracy", "sensitivity", "specificity"):
            if report[name][key] != published[key]:
                raise ValueError(f"{name}: observed {key} {report[name][key]} differs from published {published[key]}.")
    report["supplied_previews"] = {
        "people": sum(supplied),
        "correct_on_same_people_using_native_exports": sum(a == b for a, b in raw_slice_checks),
        "correct_png": sum(exists and pred[0] == y for exists, pred, y in zip(supplied, outputs["png"], labels)),
        "correct_jpeg": sum(exists and pred[0] == y for exists, pred, y in zip(supplied, outputs["jpeg"], labels)),
    }
    report["png_label_disagreement"] = {
        key: sum(p[0] != j[0] for p, j in zip(outputs["png"], outputs[key]))
        for key in ("jpeg", "jpeg_quality_60")
    }
    return report, outputs, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifact", type=Path, default=imaging.ARTIFACT)
    parser.add_argument("--mode", choices=["high_sensitivity", "standard", "both"], default="standard")
    args = parser.parse_args()
    with verification_client(args.artifact) as (client, digest):
        if args.mode == "both":
            report = {mode: replay(args.dataset, client, mode)[0] for mode in ("standard", "high_sensitivity")}
        else:
            report, _, _ = replay(args.dataset, client, args.mode)
        report["model_sha256"] = digest
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
