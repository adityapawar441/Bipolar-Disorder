"""Research-only classification of structural T1 volumes and central axial slice exports."""

import gzip
import hashlib
import io
import json
import math
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import map_coordinates

from .slice_accuracy import DESCRIPTIONS as RANK_SLICE_KINDS, rank_features
from .volume_accuracy import volume_features

ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "imaging_model.json"
MAX_VOLUME_BYTES = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
SIDE = 16
VOLUME_GRID_SIDES = {"cube32": 32, "head_rank8": 8, "head_rank16": 16, "cube32_head_rank16": 32}
LIMITATION = (
    "Research cohort comparison only. The score is a model output, not a probability "
    "of illness. Performance on this supplied T1 sample has no independent clinical validation."
)
INPUT_GUIDE = (
    "Use one unannotated, grayscale central axial T1 brain MRI slice on a dark background "
    "(PNG/JPEG), a supplied single-person preview, or a 3D T1 NIfTI-1 volume (.nii/.nii.gz)."
)


def is_raster(data):
    return data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"))


def slice_pixels(array, size=SIDE):
    """Use the same robust contrast and square grid for native and exported slices."""
    low, high = np.percentile(array, [1, 98])
    if high <= low or not np.isfinite([low, high]).all():
        raise ValueError("This image has insufficient intensity variation. " + INPUT_GUIDE)
    normalized = np.clip((array.astype(np.float32) - low) / (high - low), 0, 1)
    return np.asarray(Image.fromarray(normalized).resize((size, size), Image.Resampling.BOX))


def raster_view(data, size=SIDE):
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("PNG and JPEG inputs must be at most 8 MiB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
            if (im.format not in {"PNG", "JPEG"} or getattr(im, "n_frames", 1) != 1
                    or min(width, height) < 64 or width * height > 4_000_000
                    or not 0.6 <= width / height <= 1.6):
                raise ValueError(INPUT_GUIDE)
            if im.mode.startswith("I"):
                gray = np.asarray(im)
            else:
                if "A" in im.getbands() or "transparency" in im.info:
                    rgba = im.convert("RGBA")
                    canvas = Image.new("RGB", im.size)
                    canvas.paste(rgba, mask=rgba.getchannel("A"))
                    rgb = np.asarray(canvas)
                else:
                    rgb = np.asarray(im.convert("RGB"))
                if np.mean(np.ptp(rgb, axis=2) > 15) > 0.03:
                    raise ValueError("This appears to be a color image. " + INPUT_GUIDE)
                gray = rgb[:, :, 1]
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("This image could not be decoded. " + INPUT_GUIDE) from exc
    # Supplied previews put the diagnosis and identifier in the bottom white frame.
    # Crop the scan using frame geometry, including resized or recompressed copies.
    white = np.iinfo(gray.dtype).max * 0.9
    if gray[:max(1, height // 100)].mean() > white and gray[-max(1, height // 100):].mean() > white:
        if abs(width / height - 200 / 214) > 0.015:
            raise ValueError("Remove the white frame, captions and montage panels. " + INPUT_GUIDE)
        gray = gray[round(height * 5 / 214):round(height * 185 / 214),
                    round(width * 10 / 200):round(width * 190 / 200)]
    return slice_pixels(gray, size)


def volume_array(image):
    shape = image.shape
    if (len(shape) != 3 or min(shape) < 96 or max(shape) > 512
            or math.prod(shape) > 16_000_000):
        raise ValueError("Expected one whole-head 3D structural T1 acquisition. " + INPUT_GUIDE)
    spacing = np.asarray(image.header.get_zooms()[:3])
    if not np.isfinite(spacing).all() or np.any((spacing < 0.6) | (spacing > 1.5)):
        raise ValueError("This model expects near-isotropic T1 MRI voxels (0.6–1.5 mm).")
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("The NIfTI must specify millimetres for its spatial units.")
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-6:
        raise ValueError("The scan has an invalid orientation transform.")
    volume = np.asanyarray(nib.as_closest_canonical(image).dataobj)
    if not np.isfinite(volume).all():
        raise ValueError("The volume contains non-finite intensities.")
    return volume


def volume_views(volume):
    # Order the central axial slice first so the same feature is available to both models.
    return np.stack([slice_pixels(np.take(volume, int(volume.shape[axis] * fraction), axis=axis))
                     for axis in (2, 1, 0) for fraction in (0.5, 0.4, 0.6)])


def volume_cube(volume):
    low, high = np.percentile(volume[::4, ::4, ::4], [1, 98])
    if high <= low:
        raise ValueError("The volume has insufficient intensity variation.")
    coordinates = np.meshgrid(*(np.linspace(0, n - 1, 32) for n in volume.shape), indexing="ij")
    sampled = map_coordinates(volume, coordinates, order=1, prefilter=False)
    return np.clip((sampled - low) / (high - low), 0, 1).astype(np.float32).ravel()


def decode_volume(data):
    try:
        if data.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                data = stream.read(MAX_VOLUME_BYTES + 1)
        if len(data) > MAX_VOLUME_BYTES:
            raise ValueError("The decoded NIfTI must be at most 64 MiB.")
        if len(data) < 352 or data[344:348] != b"n+1\0":
            raise ValueError(INPUT_GUIDE)
        header = nib.Nifti1Header.from_fileobj(io.BytesIO(data), check=False)
        shape = header.get_data_shape()
        dtype = header.get_data_dtype()
        offset = float(header["vox_offset"])
        if (len(shape) != 3 or dtype.kind not in "iuf" or dtype.itemsize > 4
                or min(shape) < 96 or max(shape) > 512 or math.prod(shape) > 16_000_000
                or not math.isfinite(offset) or not offset.is_integer() or offset < 352
                or offset + math.prod(shape) * dtype.itemsize > len(data)):
            raise ValueError("Unsupported or incomplete 3D NIfTI-1 data. " + INPUT_GUIDE)
        return volume_array(nib.Nifti1Image.from_bytes(data))
    except (OSError, EOFError, zlib.error, struct.error, OverflowError, KeyError,
            nib.spatialimages.HeaderDataError, nib.filebasedimages.ImageFileError,
            np.linalg.LinAlgError) as exc:
        raise ValueError("The NIfTI volume could not be decoded. " + INPUT_GUIDE) from exc


def reference_similarity(view, reference):
    centered = view - view.mean()
    return float(np.sum(centered * reference) / max(np.linalg.norm(centered), 1e-8))


def slice_orientation(view, reference):
    # JPEG/PNG exports may put anterior at the top, bottom or side.
    return max(range(8), key=lambda i: reference_similarity(orient_slice(view, i), reference))


def orient_slice(view, orientation):
    return np.rot90(np.fliplr(view) if orientation >= 4 else view, orientation % 4)


def model_features(views, size):
    step = SIDE // size
    return views.reshape(-1, size, step, size, step).mean(axis=(2, 4)).ravel()


def foreground_features(view, detail):
    # Estimate margins from the scan itself. All regional intensities and gradients
    # come from the scan area after the caption was removed by raster_view.
    foreground = detail > 0.12
    rows = np.flatnonzero(foreground.sum(axis=1) >= detail.shape[1] * 0.1)
    cols = np.flatnonzero(foreground.sum(axis=0) >= detail.shape[0] * 0.1)
    if rows.size and cols.size:
        detail = detail[max(0, rows[0]-1):rows[-1]+2, max(0, cols[0]-1):cols[-1]+2]
    region = np.asarray(Image.fromarray(detail).resize((48, 48), Image.Resampling.BILINEAR))
    dy, dx = np.gradient(region)
    magnitude = np.hypot(dx, dy)
    direction = np.floor(np.mod(np.arctan2(dy, dx), np.pi) * 4 / np.pi).astype(int) % 4
    channels = [region] + [4 * magnitude * (direction == i) for i in range(4)]
    regional = np.stack(channels).reshape(5, 8, 6, 8, 6).mean(axis=(2, 4))
    return np.concatenate((model_features(view, 8), regional.ravel()))


def classifier_features(kind, views, detail=None, cube=None):
    if kind in VOLUME_GRID_SIDES:
        return volume_features(cube, kind)
    if kind in RANK_SLICE_KINDS:
        return rank_features(kind, detail)
    if kind == "foreground_gradient":
        return foreground_features(views[0], detail)
    if kind in {"pixels8", "planes8"}:
        return model_features(views, 8)
    if kind in {"pixels16", "planes16"}:
        return model_features(views, 16)
    raise RuntimeError(f"Unsupported imaging representation: {kind}")


def input_grid(kind, features):
    """Show one spatial grid from the feature vector that produced the score."""
    if kind in VOLUME_GRID_SIDES:
        side = VOLUME_GRID_SIDES[kind]
        plane = features[:side**3].reshape(side, side, side)[:, :, side // 2]
        if kind in {"head_rank8", "head_rank16"}:
            description = (f"One central axial slice from the {side} × {side} × {side} cropped-head grid. "
                           "Brightness shows the rank of each voxel's intensity within the head.")
        else:
            description = "One central axial slice from the 32 × 32 × 32 volume used for scoring."
            if kind == "cube32_head_rank16":
                description += " The model also used a 16 × 16 × 16 cropped-head intensity-rank grid."
    elif kind in RANK_SLICE_KINDS:
        plane = features[:64].reshape(8, 8)
        description = ("The model used these 8 × 8 regional mean intensity ranks from the center of "
                       "the cropped slice. Brighter cells contain higher-ranked pixels.")
        if kind == "rank_regions":
            description += " It also compared dark and bright pixel fractions and left–right differences."
    elif kind in {"pixels8", "pixels16", "planes8", "planes16", "foreground_gradient"}:
        side = 16 if kind in {"pixels16", "planes16"} else 8
        plane = features[:side * side].reshape(side, side)
        description = f"The model used these {side} × {side} normalized slice intensities."
        if kind == "foreground_gradient":
            description += " It also measured intensities and edge directions within the cropped foreground."
        elif kind in {"planes8", "planes16"}:
            description += " This is the central axial slice of nine planes used for scoring."
    else:
        return None
    # Model axes follow the axial reference (x, y); display rows run from anterior to posterior.
    pixels = np.rint(np.rot90(plane) * 255).astype(np.uint8)
    return {"pixels": pixels.tolist(), "description": description}


@lru_cache(maxsize=1)
def artifact():
    raw = ARTIFACT.read_bytes()
    model = json.loads(raw)
    model["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    return model


def predict_scan(data, operating_point="standard"):
    if operating_point not in {"high_sensitivity", "standard"}:
        raise ValueError("Choose the high_sensitivity or standard operating point.")
    model = artifact()
    if model.get("version") != 3:
        raise RuntimeError("This service requires version 3 imaging weights. Run data.train_imaging.")
    reference = np.asarray(model["reference"]).reshape(SIDE, SIDE)
    modality = "image" if is_raster(data) else "volume"
    classifier = model["classifiers"][modality]
    benchmark = model["modalities"][modality]
    cutoff = classifier["decision_threshold"]
    if operating_point == "standard":
        standard = model["standard_classifiers"][modality]
        if not standard.get("use_default_weights"):
            classifier = standard
        cutoff = standard["decision_threshold"]
        benchmark = benchmark["standard_operating_point"]
    kind = classifier["representation"]
    detail = cube = None
    if modality == "image":
        input_format = "png" if data.startswith(b"\x89PNG") else "jpeg"
        view = raster_view(data)
        orientation = slice_orientation(view, reference)
        views = orient_slice(view, orientation)[None]
        if kind == "foreground_gradient" or kind in RANK_SLICE_KINDS:
            detail = orient_slice(raster_view(data, 48), orientation)
    else:
        input_format = "nifti"
        volume = decode_volume(data)
        views = volume_views(volume)
        if kind in VOLUME_GRID_SIDES:
            cube = volume_cube(volume)
    if reference_similarity(views[0], reference) < model["minimum_similarity"]:
        raise ValueError("The image differs from the central T1 slices in the training set. " + INPUT_GUIDE)
    features = classifier_features(kind, views, detail, cube)
    margin = features @ classifier["weights"] + classifier["intercept"]
    score = float(1 / (1 + np.exp(-np.clip(margin, -40, 40))))
    return {"modality": modality, "input_format": input_format,
            "predicted_group": "bipolar" if score >= cutoff else "control",
            "model_score": score, "decision_threshold": cutoff,
            "input_grid": input_grid(kind, features),
            "operating_point": operating_point, "benchmark": benchmark, "limitation": LIMITATION}
