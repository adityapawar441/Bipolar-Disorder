"""From the project root: python -m data.train_imaging [path/to/mindscreen_imaging]."""

import argparse
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from backend.app.ml.imaging import (
    ARTIFACT, classifier_features, orient_slice, raster_view, reference_similarity,
    slice_orientation, volume_array, volume_cube, volume_views,
)

SENSITIVITY_TARGET = 0.80
SPECIFICITY_FLOOR = 0.60
CANDIDATES = {
    "image": [(kind, c) for kind in ("pixels8", "pixels16", "foreground_gradient") for c in (1.0, 10.0)],
    "volume": [(kind, c) for kind in ("planes8", "planes16") for c in (1.0, 10.0)]
              + [("cube32", c) for c in (0.1, 1.0, 10.0)],
}
PREVIOUS = {"image": ("pixels8", 10.0), "volume": ("planes16", 10.0)}
FIXED = {"image": ("pixels8", 1.0), "volume": ("cube32", 1.0)}
STANDARD = {"image": PREVIOUS["image"], "volume": FIXED["volume"]}
DESCRIPTIONS = {
    "pixels8": "8×8 central axial slice pixels", "pixels16": "16×16 central axial slice pixels",
    "foreground_gradient": "Central axial slice intensities plus foreground-cropped 48×48 regional gradients",
    "planes8": "Nine 8×8 planes at 40%, 50% and 60% along each canonical axis",
    "planes16": "Nine 16×16 planes at 40%, 50% and 60% along each canonical axis",
    "cube32": "32×32×32 whole-head voxels, trilinearly resampled in canonical orientation",
}


def load_subject(item):
    subject, group, path, preview = item
    vol = volume_array(nib.load(path))
    views = volume_views(vol)
    # Rebuild a whole-volume comparator for every participant, including the 76
    # controls missing from the supplied 98-person processed archive.
    cube = volume_cube(vol)
    if preview.is_file():
        with Image.open(preview) as im:
            rendered = im.convert("RGB")
        png_bytes = preview.read_bytes()
    else:
        axial = vol[:, :, vol.shape[2] // 2]
        low, high = np.percentile(axial, [1, 98])
        pixels = np.uint8(255 * np.clip((axial - low) / (high - low), 0, 1))
        rendered = Image.fromarray(pixels).resize((180, 180), Image.Resampling.BILINEAR)
        with io.BytesIO() as buf:
            rendered.save(buf, format="PNG")
            png_bytes = buf.getvalue()
    with io.BytesIO() as buf:
        rendered.save(buf, format="JPEG", quality=85)
        jpg_bytes = buf.getvalue()
    return (group, views, cube, (raster_view(png_bytes), raster_view(png_bytes, 48)),
            (raster_view(jpg_bytes), raster_view(jpg_bytes, 48)), preview.is_file())


def evaluate(labels, probabilities, accepted, threshold):
    positive = probabilities >= threshold
    c = {"tp": int(sum((labels == 1) & positive & accepted)),
         "tn": int(sum((labels == 0) & ~positive & accepted)),
         "fp": int(sum((labels == 0) & positive & accepted)),
         "fn": int(sum((labels == 1) & ~positive & accepted))}
    sensitivity = c["tp"] / sum(labels == 1)
    specificity = c["tn"] / sum(labels == 0)
    correct = c["tp"] + c["tn"]
    return {"accuracy": round(correct / len(labels), 4),
            "balanced_accuracy": round(float((sensitivity + specificity) / 2), 4),
            "sensitivity": round(float(sensitivity), 4), "specificity": round(float(specificity), 4),
            "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
            "baseline_accuracy": round(float(sum(labels == 0) / len(labels)), 4),
            "baseline_balanced_accuracy": 0.5, "correct": correct, "test_subjects": len(labels),
            "rejected": int(sum(~accepted)), "confusion": c,
            "targets_met": bool(sensitivity >= SENSITIVITY_TARGET and specificity >= SPECIFICITY_FLOOR)}


def operating_point(labels, scores, accepted, sensitivity_first=True):
    """Pick thresholds between observed scores. Ties preserve the candidate order."""
    unique = np.unique(scores)
    thresholds = np.r_[0.0, (unique[1:] + unique[:-1]) / 2, 1.0]
    positive = scores[:, None] >= thresholds
    sensitivity = (positive & (labels[:, None] == 1) & accepted[:, None]).sum(axis=0) / sum(labels == 1)
    specificity = (~positive & (labels[:, None] == 0) & accepted[:, None]).sum(axis=0) / sum(labels == 0)
    best = None
    for i, (sens, spec) in enumerate(zip(sensitivity, specificity)):
        feasible = sens >= SENSITIVITY_TARGET
        if sensitivity_first:
            # The sensitivity goal takes precedence over the desired specificity.
            rank = (feasible, spec if feasible else sens, sens if feasible else spec)
        else:
            if spec < SPECIFICITY_FLOOR:
                continue
            rank = (feasible, spec if feasible else (sens + spec) / 2, sens)
        if best is None or rank > best[0]:
            best = rank, float(thresholds[i])
    if best is None:
        raise ValueError("The development sample cannot support the minimum specificity, including abstentions.")
    return best


class Cohort:
    def __init__(self, rows):
        self.labels = np.array([r[0] for r in rows])
        self.volumes = np.stack([r[1] for r in rows])
        self.cubes = np.stack([r[2] for r in rows])
        self.png = [r[3] for r in rows]
        self.jpg = [r[4] for r in rows]
        self.supplied = np.array([r[5] for r in rows])

    def orientation_reference(self, fit):
        central = self.volumes[fit, 0]
        reference = central.mean(axis=0)
        reference -= reference.mean()
        reference /= np.linalg.norm(reference)
        similarities = [reference_similarity(v, reference) for v in central]
        minimum = max(0.60, float(np.quantile(similarities, 0.01)) - 0.08)
        return reference, minimum

    def features(self, modality, ids, kinds, reference, minimum, jpeg=False):
        if modality == "volume":
            features = {kind: self.cubes[ids] if kind == "cube32" else
                        np.stack([classifier_features(kind, self.volumes[i]) for i in ids])
                        for kind in kinds}
            central = self.volumes[ids, 0]
        else:
            source = self.jpg if jpeg else self.png
            features = {kind: [] for kind in kinds}
            central = []
            for i in ids:
                view, detail = source[i]
                orientation = slice_orientation(view, reference)
                aligned = orient_slice(view, orientation)
                detail = orient_slice(detail, orientation)
                central.append(aligned)
                for kind in kinds:
                    features[kind].append(classifier_features(kind, aligned[None], detail))
            features = {kind: np.stack(values) for kind, values in features.items()}
        accept = np.array([reference_similarity(v, reference) >= minimum for v in central])
        return features, accept


def training_basis(x):
    """Exact orthonormal basis of training rows speeds up L2 fits on the 32³ images."""
    x = x.astype(np.float64)
    if x.shape[1] <= 512:
        return x, None, None
    mean = x.mean(axis=0)
    centered = x - mean
    values, vectors = np.linalg.eigh(centered @ centered.T)
    keep = values > max(values[-1] * 1e-12, 1e-10)
    roots = np.sqrt(values[keep])
    projection = centered.T @ (vectors[:, keep] / roots)
    return vectors[:, keep] * roots, mean, projection


def fit_weights(basis, labels, c):
    x, mean, projection = basis
    fitted = LogisticRegression(C=c, class_weight="balanced", max_iter=500, tol=1e-6).fit(x, labels)
    weights = fitted.coef_[0]
    bias = float(fitted.intercept_[0])
    if projection is not None:
        weights = projection @ weights
        bias -= float(mean @ weights)
    return weights, bias


def probability(x, weights, bias):
    return 1 / (1 + np.exp(-np.clip(x @ weights + bias, -40, 40)))


def historical_weights(x, labels, c):
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=500).fit(x, labels)
    return model.coef_[0], float(model.intercept_[0])


def select(cohort, modality, ids):
    candidates = CANDIDATES[modality]
    kinds = list(dict.fromkeys(kind for kind, _ in candidates))
    oof = {candidate: np.empty(len(ids)) for candidate in candidates}
    fixed_oof = {candidate: np.empty(len(ids)) for candidate in (PREVIOUS[modality], FIXED[modality])}
    accepted = np.zeros(len(ids), dtype=bool)
    y = cohort.labels[ids]
    for tr, val in StratifiedKFold(5, shuffle=True, random_state=17).split(ids, y):
        reference, minimum = cohort.orientation_reference(ids[tr])
        features, available = cohort.features(modality, ids, kinds, reference, minimum)
        accepted[val] = available[val]
        for kind in kinds:
            basis = training_basis(features[kind][tr])
            for candidate in (item for item in candidates if item[0] == kind):
                weights, bias = fit_weights(basis, y[tr], candidate[1])
                oof[candidate][val] = probability(features[kind][val], weights, bias)
        for (key, strength), output in fixed_oof.items():
            weights, bias = historical_weights(features[key][tr], y[tr], strength)
            output[val] = probability(features[key][val], weights, bias)
    selections = {}
    for protocol in ("first_locked_trial", "high_sensitivity"):
        high = protocol == "high_sensitivity"
        options = {}
        for candidate, scores in oof.items():
            if high and candidate in fixed_oof:
                scores = fixed_oof[candidate]
            rank, cutoff = operating_point(y, scores, accepted, sensitivity_first=high)
            options[candidate] = (rank, cutoff, evaluate(y, scores, accepted, cutoff))
        eligible = [STANDARD["volume"]] if high and modality == "volume" else options
        selected = max(eligible, key=lambda candidate: options[candidate][0])
        selections[protocol] = selected, options
    return selections


def protocol_points(modality, selections):
    points = {"previous_model": (*PREVIOUS[modality], 0.5),
              "standard_operating_point": (*STANDARD[modality], 0.5)}
    for protocol, (candidate, options) in selections.items():
        points[protocol] = (*candidate, options[candidate][1])
    return points


def protocol_weights(protocol, modality, candidate, x, y):
    if (protocol in {"previous_model", "standard_operating_point", "model_baseline"}
            or (protocol == "high_sensitivity" and candidate in (PREVIOUS[modality], FIXED[modality]))):
        return historical_weights(x, y, candidate[1])
    return fit_weights(training_basis(x), y, candidate[1])


def nested_validation(cohort, modality, development):
    y = cohort.labels[development]
    collected = {}
    accepted = np.zeros(len(y), dtype=bool)
    for tr, val in StratifiedKFold(5, shuffle=True, random_state=29).split(development, y):
        fit = development[tr]
        points = protocol_points(modality, select(cohort, modality, fit))
        reference, minimum = cohort.orientation_reference(fit)
        kinds = list(dict.fromkeys(kind for kind, _, _ in points.values()))
        x, available = cohort.features(modality, development, kinds, reference, minimum)
        accepted[val] = available[val]
        for protocol, (kind, c, cutoff) in points.items():
            if protocol not in collected:
                collected[protocol] = (np.empty(len(y)), np.empty(len(y)), [])
            scores, thresholds, folds = collected[protocol]
            weights, bias = protocol_weights(protocol, modality, (kind, c), x[kind][tr], y[tr])
            scores[val] = probability(x[kind][val], weights, bias)
            thresholds[val] = cutoff
            folds.append({"representation": kind, "C": c, "decision_threshold": cutoff,
                          "test_subjects": len(val)})
    return {protocol: {**evaluate(y, scores, accepted, cuts), "outer_folds": folds}
            for protocol, (scores, cuts, folds) in collected.items()}


def train(dataset, output):
    if not (dataset / "metadata_all_t1.csv").is_file():
        nested = dataset / "mindscreen_imaging"
        if not (nested / "metadata_all_t1.csv").is_file():
            raise ValueError(f"Could not find metadata_all_t1.csv in {dataset} or its mindscreen_imaging subfolder.")
        dataset = nested
    subjects = []
    with (dataset / "metadata_all_t1.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            group = row["diagnosis"].lower()
            if group not in ("control", "bipolar"):
                continue
            sid = row["participant_id"]
            subjects.append((sid, int(group == "bipolar"), dataset / "raw" / group / f"{sid}_T1w.nii.gz",
                             dataset / "preview" / f"{group}_{sid}.png"))
    if len({s[0] for s in subjects}) != len(subjects):
        raise ValueError("Expected exactly one volume per unique participant.")
    subjects.sort()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(load_subject, subjects))
    cohort = Cohort(rows)
    development, holdout = train_test_split(np.arange(len(rows)), test_size=0.25,
                                            stratify=cohort.labels, random_state=42)
    y_train, y_test = cohort.labels[development], cohort.labels[holdout]
    reference, minimum = cohort.orientation_reference(development)
    artifact = {"version": 3, "reference": reference.ravel().tolist(), "minimum_similarity": minimum,
                "classifiers": {}, "standard_classifiers": {}, "modalities": {},
                "patient_split": {"seed": 42, "development": len(development), "holdout": len(holdout),
                                  "development_bipolar": int(sum(y_train)), "holdout_bipolar": int(sum(y_test)),
                                  "ordering": "participant_id ascending, stratified 25% split"}}
    plans = {}
    # Lock every model and operating point before scoring either modality on the reused holdout.
    for modality in CANDIDATES:
        nested = nested_validation(cohort, modality, development)
        selections = select(cohort, modality, development)
        points = protocol_points(modality, selections)
        points["model_baseline"] = (*FIXED[modality], 0.5)
        kinds = list(dict.fromkeys(kind for kind, _, _ in points.values()))
        x, _ = cohort.features(modality, development, kinds, reference, minimum)
        fitted = {}
        for protocol, (kind, c, cutoff) in points.items():
            weights, bias = protocol_weights(protocol, modality, (kind, c), x[kind], y_train)
            fitted[protocol] = {"representation": kind, "regularization_C": c, "decision_threshold": cutoff,
                                "weights": weights.tolist(), "intercept": bias}
        artifact["classifiers"][modality] = fitted["high_sensitivity"]
        standard = fitted["standard_operating_point"]
        if standard["weights"] == fitted["high_sensitivity"]["weights"] and standard["intercept"] == fitted["high_sensitivity"]["intercept"]:
            artifact["standard_classifiers"][modality] = {"use_default_weights": True, "decision_threshold": 0.5}
        else:
            artifact["standard_classifiers"][modality] = standard
        plans[modality] = selections, nested, points, fitted
        print("Locked", modality, points["high_sensitivity"], "standard", points["standard_operating_point"],
              "first trial", points["first_locked_trial"], flush=True)
    for modality, (selections, nested, points, fitted) in plans.items():
        kinds = list(dict.fromkeys(kind for kind, _, _ in points.values()))
        xt, accept = cohort.features(modality, holdout, kinds, reference, minimum)
        jpg = jpg_accept = None
        if modality == "image":
            jpg, jpg_accept = cohort.features(modality, holdout, kinds, reference, minimum, jpeg=True)
        records = {}
        for protocol, (kind, c, cutoff) in points.items():
            classifier = fitted[protocol]
            scores = probability(xt[kind], classifier["weights"], classifier["intercept"])
            metrics = evaluate(y_test, scores, accept, cutoff)
            metrics.update(name=DESCRIPTIONS[kind] + " logistic regression", train_subjects=len(development),
                           subjects=len(rows), seed=42, test_bipolar=int(sum(y_test)),
                           test_control=int(sum(y_test == 0)), regularization_C=c, decision_threshold=cutoff,
                           representation=kind, input_representation=DESCRIPTIONS[kind])
            if protocol in nested:
                metrics["nested_validation"] = nested[protocol]
            if protocol in selections:
                candidate, options = selections[protocol]
                dev = options[candidate][2]
                metrics["development_oof"] = dev
                metrics["validation_balanced_accuracy"] = dev["balanced_accuracy"]
                high = protocol == "high_sensitivity"
                targets = {"sensitivity": SENSITIVITY_TARGET, "specificity": SPECIFICITY_FLOOR}
                for split, result in [("development", dev), ("nested", nested[protocol]), ("holdout", metrics)]:
                    targets[split + "_sensitivity_met"] = result["sensitivity"] >= SENSITIVITY_TARGET
                    targets[split + "_specificity_met"] = result["specificity"] >= SPECIFICITY_FLOOR
                    targets[split + "_met"] = result["targets_met"]
                targets["fallback_used"] = (not targets["development_sensitivity_met"] if high
                                            else not targets["development_met"])
                metrics["selection_targets"] = targets
                metrics["selection"] = "Nested patient-level 5-by-5 validation; final operating point from 5-fold development predictions."
                metrics["selection_rule"] = (
                    "Reach 80% development sensitivity, then maximize specificity and sensitivity. Report any shortfall from 60% specificity."
                    if high else "First locked trial: enforce 60% specificity; if the joint target is missed, maximize balanced accuracy.")
                eligible = [STANDARD["volume"]] if high and modality == "volume" else options
                metrics["development_candidates"] = [
                    {"representation": key, "C": strength, "cutoff": options[(key, strength)][1],
                     "sensitivity": options[(key, strength)][2]["sensitivity"],
                     "specificity": options[(key, strength)][2]["specificity"],
                     "targets_met": options[(key, strength)][2]["targets_met"]}
                    for key, strength in eligible]
            else:
                tuned_cutoff = selections["high_sensitivity"][1][(kind, c)][1]
                metrics["at_sensitivity_cutoff"] = {"decision_threshold": tuned_cutoff,
                    **evaluate(y_test, scores, accept, tuned_cutoff)}
            if modality == "image":
                j = probability(jpg[kind], classifier["weights"], classifier["intercept"])
                metrics["jpeg_quality_85"] = evaluate(y_test, j, jpg_accept, cutoff)
                actual = cohort.supplied[holdout]
                metrics["supplied_preview_test_subjects"] = int(sum(actual))
                metrics["supplied_preview_correct"] = int(sum(((scores >= cutoff) == y_test) & accept & actual))
            records[protocol] = metrics
        default = records.pop("high_sensitivity")
        default.update(records)
        default["holdout_context"] = "The same 44 subjects were evaluated in earlier trials. They were excluded from fitting, feature choice and threshold selection."
        artifact["modalities"][modality] = default
        print(modality, "default", default["confusion"], "nested", nested["high_sensitivity"]["confusion"],
              "standard", records["standard_operating_point"]["confusion"], flush=True)
    encoded = json.dumps(artifact, separators=(",", ":"), allow_nan=False) + "\n"
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / output.name
        staged.write_text(encoded, encoding="utf-8")
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path,
                        default=Path("mindscreen_imaging/mindscreen_imaging"))
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    train(args.dataset, args.output)
