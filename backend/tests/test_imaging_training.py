import hashlib

import numpy as np
import pytest

from data.accuracy_multisite import balanced_weights
from data.accuracy_protocol import select_point


def test_site_balance_gives_each_scanner_and_diagnosis_equal_total_weight():
    scanners = np.array(["a", "a", "a", "b", "b", "b", "b"])
    labels = np.array([0, 0, 1, 0, 1, 1, 1])
    weights = balanced_weights(labels, scanners)
    for scanner in ("a", "b"):
        for label in (0, 1):
            assert weights[(scanners == scanner) & (labels == label)].sum() == pytest.approx(len(labels) / 4)
    with pytest.raises(ValueError, match="both diagnostic groups"):
        balanced_weights(labels[:4], scanners[:4])


def test_threshold_selection_preserves_case_recall_and_respects_abstention():
    labels = np.array([1, 1, 1, 0, 0, 0, 0])
    eligible = np.array([True, True, False, True, True, True, True])
    baseline, challenger = ("old", 1.), ("new", 1.)
    scores = {baseline: np.array([.6, .7, .9, .65, .64, .62, .1]),
              challenger: np.array([.4, .35, .01, .3, .2, .2, .3])}
    kind, c, cutoff = select_point(labels, scores, eligible, baseline)
    assert (kind, c) == challenger
    assert .3 < cutoff <= .35
    assert select_point(labels, {baseline: np.array([.6, .7, .1, .2, .1, .1, .2])},
                        eligible, baseline) == (*baseline, .5)


def test_validation_download_recovers_an_incomplete_cache_entry(tmp_path, monkeypatch):
    from data import verify_grmpy_imaging as grmpy
    body = b"sample scan bytes"
    digest = hashlib.sha256(body).hexdigest()
    pointer = f"SHA256E-s{len(body)}--{digest}.nii.gz".encode()
    monkeypatch.setattr(grmpy, "pinned_blob", lambda path, tree: pointer)
    monkeypatch.setattr(grmpy, "fetch", lambda url, size: body)
    cached = tmp_path / (digest + ".nii.gz")
    cached.write_bytes(body[:3])
    assert grmpy.verified_scan("example.nii.gz", {}, tmp_path) == body
    monkeypatch.setattr(grmpy, "fetch", lambda *_: pytest.fail("Verified scan was already cached"))
    assert grmpy.verified_scan("example.nii.gz", {}, tmp_path) == cached.read_bytes() == body
