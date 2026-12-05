"""Per-scan features for foreground-normalized structural T1 volume experiments."""

import numpy as np
from scipy.ndimage import binary_fill_holes, label, map_coordinates
from scipy.stats import rankdata


def _rank_grid(cube):
    """Locate the largest head component and equalize intensities within it."""
    counts, edges = np.histogram(cube, bins=64, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    count = counts.cumsum()
    weighted_sum = (counts * centers).cumsum()
    denominator = count * (count[-1] - count)
    separation = np.zeros_like(centers)
    np.divide((weighted_sum[-1] * count - weighted_sum * count[-1]) ** 2,
              denominator, out=separation, where=denominator > 0)
    components, n = label(cube >= edges[separation.argmax() + 1])
    if not n:
        return np.zeros((16, 16, 16), dtype=np.float32)
    largest = np.bincount(components.ravel())[1:].argmax() + 1
    mask = binary_fill_holes(components == largest)
    ranked = np.zeros_like(cube)
    ranked[mask] = rankdata(cube[mask]) / mask.sum()

    # Trim sparse outlying voxels independently along each anatomical axis, then
    # average subvoxels. Crop and contrast are determined by this scan alone.
    coordinates = []
    for axis in np.nonzero(mask):
        lo, hi = np.percentile(axis, [1, 99])
        coordinates.append(np.linspace(lo, hi, 32))
    sampled = map_coordinates(ranked, np.meshgrid(*coordinates, indexing="ij"),
                              order=1, prefilter=False)
    return sampled.reshape(16, 2, 16, 2, 16, 2).mean(axis=(1, 3, 5))


def volume_grids(cube, kinds):
    """Return the actual grids supplied to each classifier, in feature order."""
    raw = np.asarray(cube, dtype=np.float32).reshape(32, 32, 32)
    kinds = set(kinds)
    grids = {}
    if "cube32" in kinds:
        grids["cube32"] = (raw,)
    if kinds - {"cube32"}:
        ranked = _rank_grid(raw)
        if "head_rank8" in kinds:
            grids["head_rank8"] = (ranked.reshape(8, 2, 8, 2, 8, 2).mean(axis=(1, 3, 5)),)
        if "head_rank16" in kinds:
            grids["head_rank16"] = (ranked,)
        if "cube32_head_rank16" in kinds:
            # Equalize block lengths under an L2 penalty.
            grids["cube32_head_rank16"] = (raw, ranked * np.sqrt(np.float32(raw.size / ranked.size)))
    if missing := kinds - grids.keys():
        raise ValueError(f"Unknown volume representation: {sorted(missing)}")
    return grids


def flatten_grids(grids):
    if len(grids) == 1:
        return grids[0].ravel()
    return np.concatenate([grid.ravel() for grid in grids])


def volume_features(cube, kind):
    return flatten_grids(volume_grids(cube, [kind])[kind])
