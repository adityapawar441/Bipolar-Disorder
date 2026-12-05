"""Fixed candidate set for the patient-level volume accuracy experiment."""

import numpy as np

from backend.app.ml.imaging import reference_similarity
from backend.app.ml.volume_accuracy import flatten_grids, volume_grids


BASELINE = ("cube32", 1.0)
CANDIDATES = [(kind, c) for kind in ("head_rank8", "head_rank16", "cube32_head_rank16")
              for c in (0.3, 1.0)]
DESCRIPTIONS = {
    "cube32": "32×32×32 whole-head intensity grid",
    "head_rank8": "8×8×8 cropped-head intensity-rank grid",
    "head_rank16": "16×16×16 cropped-head intensity-rank grid",
    "cube32_head_rank16": "32×32×32 whole-head intensity grid plus a 16×16×16 cropped-head intensity-rank grid",
}


def feature_provider(cohort):
    # These grids use no fitted parameters. Reuse them across all training folds.
    new_kinds = list(dict.fromkeys(kind for kind, _ in CANDIDATES))
    rows = {kind: [] for kind in new_kinds}
    for cube in cohort.cubes:
        for kind, grids in volume_grids(cube, new_kinds).items():
            rows[kind].append(flatten_grids(grids))
    cached = {kind: np.stack(items) for kind, items in rows.items()}
    cached["cube32"] = cohort.cubes

    def features(ids, kinds, reference, minimum, jpeg=False):
        accepted = np.array([reference_similarity(view, reference) >= minimum
                             for view in cohort.volumes[ids, 0]])
        return {kind: cached[kind][ids] for kind in kinds}, accepted

    return features
