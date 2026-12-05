"""Train from UCLA and Araba images, with scanner and diagnosis balanced during fitting."""

import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from data.train_imaging import evaluate, historical_weights, probability, training_basis


def scanner_labels(dataset, people):
    with (dataset / "participants.tsv").open(encoding="utf-8-sig", newline="") as stream:
        scanner = {r["participant_id"]: r["ScannerSerialNumber"] for r in csv.DictReader(stream, delimiter="\t")}
    groups = np.array([scanner[p] for p, _ in people])
    if len(np.unique(groups)) != 2:
        raise ValueError("Expected the two recorded UCLA scanners.")
    return groups


def balanced_weights(labels, scanners):
    # Each scanner/diagnosis cell contributes the same total weight.
    _, cells, counts = np.unique(np.column_stack((scanners, labels)), axis=0,
                                 return_inverse=True, return_counts=True)
    if len(counts) != 2 * len(np.unique(scanners)):
        raise ValueError("Each training scanner needs both diagnostic groups.")
    return len(labels) / (len(counts) * counts[cells])


def lock_multisite(cohort, methods, modality, extra, scanner):
    # One fixed model per format and no cutoff search. Combine the historical linear score
    # with a second linear score learned from class-balanced examples across three groups.
    kind, strength = methods.BASELINE
    ids, extra_ids = np.arange(len(cohort.labels)), np.arange(len(extra.labels))
    kinds = [kind]

    def fit(train, test):
        ref, minimum = cohort.orientation_reference(train)
        def images(source, indices):
            values, passed = source.features(modality, indices, kinds, ref, minimum)
            return values[kind], passed
        raw, ok = images(cohort, train)
        addition, extra_ok = images(extra, extra_ids)
        x = [raw[ok], addition[extra_ok]]
        y = np.r_[cohort.labels[train][ok], extra.labels[extra_ok]]
        groups = np.r_[scanner[train][ok], np.full(extra_ok.sum(), "Araba")]
        if not extra_ok.any():
            raise ValueError("The additional training images did not pass the input checks.")
        sw = balanced_weights(y, groups)
        if modality == "image":
            # Each person keeps the same total weight when a second encoding is added.
            jpeg, j_ok = cohort.features(modality, train, kinds, ref, minimum, jpeg=True)
            extra_jpeg, ej_ok = extra.features(modality, extra_ids, kinds, ref, minimum, jpeg=True)
            both_ok = np.r_[j_ok[ok], ej_ok[extra_ok]]
            x.append(np.vstack((jpeg[kind][ok], extra_jpeg[kind][extra_ok]))[both_ok])
            sw[both_ok] /= 2
            sw = np.r_[sw, sw[both_ok]]
            y = np.r_[y, y[both_ok]]
        matrix, mean, projection = training_basis(np.vstack(x))
        trained = LogisticRegression(C=strength, max_iter=500, tol=1e-6).fit(matrix, y, sample_weight=sw)
        w, b = trained.coef_[0], float(trained.intercept_[0])
        if projection is not None:
            w = projection @ w
            b -= float(mean @ w)
        original_w, original_b = historical_weights(raw, cohort.labels[train], strength)
        mixed_w, mixed_b = (original_w + w) / 2, (original_b + b) / 2
        used = {"bipolar": int(sum(extra_ok & (extra.labels == 1))),
                "control": int(sum(extra_ok & (extra.labels == 0)))}
        clf = {"representation": kind, "regularization_C": strength, "weights": mixed_w.tolist(),
               "intercept": mixed_b, "decision_threshold": 0.5, "additional_training_accepted": used}
        if test is None:
            return clf
        xt, allowed = images(cohort, test)
        return probability(xt, mixed_w, mixed_b), probability(xt, original_w, original_b), allowed

    challenger, baseline, allowed = np.empty(len(ids)), np.empty(len(ids)), np.zeros(len(ids), dtype=bool)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=29).split(ids, cohort.labels):
        challenger[test], baseline[test], allowed[test] = fit(train, test)
    return (fit(ids, None), evaluate(cohort.labels, challenger, allowed, .5),
            evaluate(cohort.labels, baseline, allowed, .5))
