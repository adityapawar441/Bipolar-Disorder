"""Prespecified candidates for patient-grouped development on PNG and JPEG slices."""

from functools import lru_cache

import numpy as np

from backend.app.ml.imaging import (
    classifier_features, orient_slice, reference_similarity, slice_orientation,
)
from backend.app.ml.slice_accuracy import DESCRIPTIONS as RANK_DESCRIPTIONS, rank_features
from data.train_imaging import DESCRIPTIONS as ORIGINAL_DESCRIPTIONS


BASELINE = ("pixels8", 10.0)
# Prefer smaller representations, then stronger regularization when performance ties.
CANDIDATES = [
    ("pixels8", 1.0),
    ("rank_grid", 0.3), ("rank_grid", 3.0),
    ("rank_regions", 0.3), ("rank_regions", 3.0),
    ("pixels16", 1.0), ("foreground_gradient", 1.0),
]
DESCRIPTIONS = {
    **{key: ORIGINAL_DESCRIPTIONS[key] for key in ("pixels8", "pixels16", "foreground_gradient")},
    **RANK_DESCRIPTIONS,
}


def feature_provider(cohort):
    # Only single-scan descriptors are reused. Each fitting fold supplies its own
    # reference, which determines both orientation and the input eligibility gate.
    @lru_cache(maxsize=None)
    def representation(patient, jpeg, orientation, kind):
        view, detail = (cohort.jpg if jpeg else cohort.png)[patient]
        aligned_detail = orient_slice(detail, orientation)
        if kind in RANK_DESCRIPTIONS:
            return rank_features(kind, aligned_detail)
        aligned = orient_slice(view, orientation)
        return classifier_features(kind, aligned[None], aligned_detail)

    def features(ids, kinds, reference, minimum, jpeg=False):
        source = cohort.jpg if jpeg else cohort.png
        arrays = {kind: [] for kind in kinds}
        accepted = []
        for patient in ids:
            view = source[patient][0]
            orientation = slice_orientation(view, reference)
            aligned = orient_slice(view, orientation)
            accepted.append(reference_similarity(aligned, reference) >= minimum)
            for kind in arrays:
                arrays[kind].append(representation(patient, jpeg, orientation, kind))
        return {kind: np.stack(values) for kind, values in arrays.items()}, np.array(accepted)

    return features
