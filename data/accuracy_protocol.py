"""Compare replacement standard MRI classifiers on the frozen patient split."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from backend.app.ml.imaging import ARTIFACT
from data import accuracy_slices, accuracy_volumes
from data.train_imaging import (
    Cohort, evaluate, fit_weights, historical_weights, load_subject, probability, training_basis,
)
from data.verify_imaging import frozen_split


METHODS = {"image": accuracy_slices, "volume": accuracy_volumes}
RELEASE_RULE = (
    "Increase nested development correct count and preserve balanced accuracy. On the original "
    "and external cohorts separately, preserve correct count and improve at least one. Preserve "
    "total bipolar true positives across those two cohorts. Use PNG as the primary slice encoding "
    "and replay JPEG separately."
)


def load_cohort(dataset, people):
    items = [(pid, int(group == "bipolar"), dataset / "raw" / group / f"{pid}_T1w.nii.gz",
              dataset / "preview" / f"{group}_{pid}.png") for pid, group in people]
    with ThreadPoolExecutor(max_workers=3) as pool:
        return Cohort(list(pool.map(load_subject, items)))


def select_point(labels, scores, accepted, baseline):
    """Use training-fold predictions only. Preserve incumbent case recall and balanced accuracy."""
    positives = labels == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    def counts(values, cuts):
        pred = values[:, None] >= cuts
        tp = (pred & (positives & accepted)[:, None]).sum(axis=0)
        tn = (~pred & (~positives & accepted)[:, None]).sum(axis=0)
        return tp, tn

    tp, tn = counts(scores[baseline], np.array([0.5]))
    min_tp = int(tp[0])
    min_balance = int(tp[0] * n_neg + tn[0] * n_pos)
    best = (min_tp + int(tn[0]), min_balance)
    selected = (*baseline, 0.5)
    # The incumbent at 0.5 wins exact ties. Within a representation prefer cutoffs close to 0.5.
    for candidate, values in scores.items():
        observed = np.unique(values[accepted])
        cuts = np.unique(np.r_[0., 0.5, (observed[:-1] + observed[1:]) / 2, 1.])
        tp, tn = counts(values, cuts)
        balance = tp * n_neg + tn * n_pos
        for index in np.argsort(abs(cuts - 0.5), kind="stable"):
            rank = (int(tp[index] + tn[index]), int(balance[index]))
            if tp[index] >= min_tp and balance[index] >= min_balance and rank > best:
                best, selected = rank, (*candidate, float(cuts[index]))
    return selected


def fit_candidates(x, y, candidates, baseline):
    for kind in dict.fromkeys(k for k, _ in candidates):
        basis = None
        for candidate in (c for c in candidates if c[0] == kind):
            if candidate == baseline:
                fitted = historical_weights(x[kind], y, candidate[1])
            else:
                if basis is None:
                    basis = training_basis(x[kind])
                fitted = fit_weights(basis, y, candidate[1])
            yield candidate, fitted


def split_predictions(cohort, features, train, test, candidates, baseline):
    reference, minimum = cohort.orientation_reference(train)
    kinds = list(dict.fromkeys(k for k, _ in candidates))
    x, _ = features(train, kinds, reference, minimum)
    xt, accepted = features(test, kinds, reference, minimum)
    return {c: probability(xt[c[0]], w, b) for c, (w, b) in
            fit_candidates(x, cohort.labels[train], candidates, baseline)}, accepted


def select(cohort, features, ids, methods):
    candidates = [methods.BASELINE, *methods.CANDIDATES]
    predictions = {candidate: np.empty(len(ids)) for candidate in candidates}
    accepted = np.zeros(len(ids), dtype=bool)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=17).split(ids, cohort.labels[ids]):
        scores, accepted[test] = split_predictions(cohort, features, ids[train], ids[test],
                                                   candidates, methods.BASELINE)
        for candidate in candidates:
            predictions[candidate][test] = scores[candidate]
    return select_point(cohort.labels[ids], predictions, accepted, methods.BASELINE)


def lock(cohort, methods):
    features = methods.feature_provider(cohort)
    y = cohort.labels
    ids = np.arange(len(y))
    thresholds = np.empty(len(y))
    accepted = np.zeros(len(y), dtype=bool)
    predictions, incumbent = np.empty(len(y)), np.empty(len(y))
    folds = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=29).split(ids, y):
        kind, c, cut = select(cohort, features, train, methods)
        candidates = list(dict.fromkeys([methods.BASELINE, (kind, c)]))
        scores, accepted[test] = split_predictions(cohort, features, train, test, candidates, methods.BASELINE)
        predictions[test], incumbent[test], thresholds[test] = scores[(kind, c)], scores[methods.BASELINE], cut
        folds.append({"representation": kind, "C": c, "decision_threshold": cut, "test_subjects": len(test)})
    nested = {**evaluate(y, predictions, accepted, thresholds), "outer_folds": folds}
    current = evaluate(y, incumbent, accepted, 0.5)
    kind, c, cut = select(cohort, features, ids, methods)
    reference, minimum = cohort.orientation_reference(ids)
    x, _ = features(ids, [kind], reference, minimum)
    (_, (w, b)), = fit_candidates(x, y, [(kind, c)], methods.BASELINE)
    return ({"representation": kind, "regularization_C": c, "decision_threshold": cut,
             "weights": w.tolist(), "intercept": b}, nested, current)


def experiment(dataset, base, output, report_path, additional_training=None):
    destinations = {output.resolve(), report_path.resolve()}
    if len(destinations) != 2 or destinations & {ARTIFACT.resolve(), base.resolve()}:
        raise ValueError("Use separate paths for the deployed model, candidate and report.")
    if not (dataset / "metadata_all_t1.csv").exists():
        dataset = dataset / "mindscreen_imaging"
    train, test = frozen_split(dataset)
    cohort = load_cohort(dataset, train)
    ref, minimum = cohort.orientation_reference(np.arange(len(train)))
    model = json.loads(base.read_bytes())
    if not np.allclose(ref.ravel(), model["reference"], atol=1e-7) or not np.isclose(minimum, model["minimum_similarity"]):
        raise ValueError("The artifact's orientation reference differs from this training cohort.")
    trials = {}
    if additional_training:
        from data.accuracy_multisite import lock_multisite, scanner_labels
        from data.fetch_araba_t1 import training_participants
        extra = load_cohort(additional_training, training_participants(additional_training))
        scanner = scanner_labels(dataset, train)
    for modality, methods in METHODS.items():
        trials[modality] = (lock_multisite(cohort, methods, modality, extra, scanner)
                            if additional_training else lock(cohort, methods))
        clf, nested, current = trials[modality]
        print("Locked", modality, clf["representation"], clf["regularization_C"], clf["decision_threshold"],
              "nested correct", nested["correct"], "incumbent", current["correct"], flush=True)

    # Both classifiers and thresholds are final before reading a single held-out volume.
    holdout = load_cohort(dataset, test)
    ids = np.arange(len(test))
    report = {"release_rule": RELEASE_RULE, "development_patients": len(train), "modalities": {},
              "base_artifact_sha256": hashlib.sha256(base.read_bytes()).hexdigest()}
    if additional_training:
        report.update(additional_training="Araba T1_original, Zenodo 3935636",
                      prospective_rule="Also preserve both correct and bipolar true positive counts in adult GRMPY.")
    for modality, (clf, nested, current) in trials.items():
        kind, cut = clf["representation"], clf["decision_threshold"]
        features = METHODS[modality].feature_provider(holdout)
        def score(jpeg=False):
            values, accept = features(ids, [kind], ref, minimum, jpeg=jpeg)
            probs = probability(values[kind], clf["weights"], clf["intercept"])
            return evaluate(holdout.labels, probs, accept, cut), (probs >= cut) == holdout.labels, accept

        metrics, right, accept = score()
        description = METHODS[modality].DESCRIPTIONS[kind]
        metrics.update(input_representation=description, name=description + " logistic regression",
                       representation=kind, regularization_C=clf["regularization_C"], decision_threshold=cut,
                       train_subjects=len(train), subjects=len(train) + len(test), seed=42,
                       test_bipolar=int(holdout.labels.sum()), test_control=int((holdout.labels == 0).sum()),
                       nested_validation=nested)
        if modality == "image":
            metrics.update(jpeg_quality_85=score(jpeg=True)[0],
                           supplied_preview_test_subjects=int(holdout.supplied.sum()),
                           supplied_preview_correct=int((right & accept & holdout.supplied).sum()))
        if additional_training:
            metrics["train_subjects"] += sum(clf["additional_training_accepted"].values())
            metrics["subjects"] = metrics["train_subjects"] + len(test)
            metrics["additional_training_accepted"] = clf["additional_training_accepted"]
        report["modalities"][modality] = {"development_incumbent": current, "development_candidate": nested,
                                         "candidate": {k: v for k, v in clf.items() if k not in ("weights", "intercept")},
                                         "original_holdout": {k: metrics[k] for k in ("correct", "confusion", "accuracy")}}
        model["standard_classifiers"][modality] = clf
        model["modalities"][modality]["standard_operating_point"] = metrics
    output.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    report["candidate_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("mindscreen_imaging"))
    parser.add_argument("--base-artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--additional-training", type=Path, help="Extracted Araba T1_original cohort for the fixed multisite trial.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        experiment(args.dataset, args.base_artifact, args.output, args.report, args.additional_training)
