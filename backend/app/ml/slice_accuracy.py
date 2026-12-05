"""Single-slice features for the development accuracy comparison."""

import numpy as np
from PIL import Image


DESCRIPTIONS = {
    "rank_grid": "8 × 8 mean intensity ranks within the central ellipse of a head-cropped axial slice",
    "rank_regions": "Central intensity ranks plus regional dark and bright fractions and left–right differences",
}


def rank_features(kind, aligned_detail):
    """Use the oriented 48 × 48 image after the normal raster input checks."""
    if kind not in DESCRIPTIONS:
        raise ValueError(f"Unknown rank representation: {kind}")
    foreground = aligned_detail > 0.12
    rows = np.flatnonzero(foreground.sum(axis=1) >= 0.1 * foreground.shape[1])
    cols = np.flatnonzero(foreground.sum(axis=0) >= 0.1 * foreground.shape[0])
    detail = aligned_detail
    if rows.size and cols.size:
        detail = detail[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    region = np.asarray(Image.fromarray(detail).resize((48, 48), Image.Resampling.BILINEAR))

    # A fixed central ellipse leaves out the peripheral scalp and frame. It is
    # a geometric sampling region, so it does not depend on segmentation labels.
    axis = (np.arange(48) + 0.5 - 24) / 24
    ellipse = (axis[:, None] / 0.81) ** 2 + (axis[None, :] / 0.81) ** 2 <= 1
    support = ellipse & (region > 0.025)
    ranks = np.zeros_like(region, dtype=np.float32)
    values = region[support]
    if values.size:
        ordered = np.sort(values)
        lower = np.searchsorted(ordered, values, side="left")
        upper = np.searchsorted(ordered, values, side="right")
        ranks[support] = (lower + upper) / (2 * values.size)

    def pool(channel):
        return channel.reshape(8, 6, 8, 6).mean(axis=(1, 3), dtype=np.float32)

    grid = pool(ranks)
    if kind == "rank_grid":
        return grid.ravel()
    dark = pool(support & (ranks < 1 / 3))
    bright = pool(support & (ranks >= 2 / 3))
    # Canonical axial view axis zero runs left–right. Each pair contributes once.
    asymmetry = np.abs(grid[:4] - grid[::-1][:4])
    return np.concatenate((grid.ravel(), dark.ravel(), bright.ravel(), asymmetry.ravel()))
