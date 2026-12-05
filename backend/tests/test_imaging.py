import io
import json
from hashlib import sha256
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from backend.app.ml.imaging import artifact, classifier_features, orient_slice, raster_view, slice_orientation, volume_cube
from backend.app.routers.imaging import router

app = FastAPI()
app.include_router(router, prefix="/api")
client = TestClient(app)
dataset = Path(__file__).resolve().parents[2] / "mindscreen_imaging" / "mindscreen_imaging"


def encode(image, fmt="PNG"):
    with io.BytesIO() as output:
        image.save(output, format=fmt)
        return output.getvalue()


def assert_scored_features(result, features):
    model, modality = artifact(), result["modality"]
    standard = model["standard_classifiers"][modality]
    weights = standard if result["operating_point"] == "standard" and not standard.get("use_default_weights") else model["classifiers"][modality]
    margin = np.asarray(features).ravel() @ weights["weights"] + weights["intercept"]
    expected = 1 / (1 + np.exp(-np.clip(margin, -40, 40)))
    assert result["model_score"] == pytest.approx(expected, abs=1e-12)
    assert result["predicted_group"] == ("bipolar" if expected >= result["decision_threshold"] else "control")


def test_benchmark_includes_patient_holdout_and_cohort_baseline():
    response = client.get("/api/imaging/benchmark")
    assert response.status_code == 200
    for kind, measurements in response.json()["modalities"].items():
        assert measurements["train_subjects"] + measurements["test_subjects"] == measurements["subjects"]
        assert sum(measurements["confusion"].values()) + measurements["rejected"] == measurements["test_subjects"]
        assert measurements["correct"] == measurements["confusion"]["tp"] + measurements["confusion"]["tn"]
        assert measurements["baseline_balanced_accuracy"] == 0.5
        assert measurements["model_baseline"]["test_subjects"] == measurements["test_subjects"]
        assert measurements["model_baseline"]["regularization_C"] == 1
        standard = measurements["standard_operating_point"]
        assert standard["decision_threshold"] == artifact()["standard_classifiers"][kind]["decision_threshold"]
        assert standard["test_subjects"] == measurements["test_subjects"]


def test_image_rejects_invalid_non_scan_and_large_dimensions():
    for data in [b"", b"not an image", b"\x1f\x8btruncated",
                 encode(Image.new("RGB", (200, 200), "red")),
                 encode(Image.new("L", (200, 200), 90)),
                 encode(Image.effect_noise((200, 200), 55)),
                 encode(Image.new("L", (2500, 2000)))]:
        response = client.post("/api/imaging/predict", content=data)
        assert response.status_code == 422, response.text


def test_external_benchmark_belongs_to_loaded_weights(tmp_path, monkeypatch):
    from backend.app.routers import imaging

    report = tmp_path / "external.json"
    monkeypatch.setattr(imaging, "EXTERNAL_REPORT", report)
    assert client.get("/api/imaging/benchmark").json()["external_validation"] is None
    current = {"model_sha256": artifact()["artifact_sha256"], "study": "test"}
    report.write_text(json.dumps(current), encoding="utf-8")
    assert client.get("/api/imaging/benchmark").json()["external_validation"] == current
    report.write_text('{"model_sha256":"older weights"}', encoding="utf-8")
    assert client.get("/api/imaging/benchmark").json()["external_validation"] is None


def test_candidate_replay_loads_exact_weights_without_changing_the_served_model(tmp_path):
    from backend.app.ml import imaging
    from data.verify_imaging import post_scan, verification_client

    incumbent = imaging.artifact()["artifact_sha256"]
    candidate = json.loads(imaging.ARTIFACT.read_bytes())
    candidate["standard_classifiers"]["image"]["decision_threshold"] = 0.0
    candidate["modalities"]["image"]["standard_operating_point"]["decision_threshold"] = 0.0
    path = tmp_path / "candidate.json"
    body = json.dumps(candidate).encode()
    path.write_bytes(body)
    sample = (dataset.parents[1] / "frontend/public/images/example-t1.png").read_bytes()
    with verification_client(path) as (local_client, digest):
        assert digest == sha256(body).hexdigest() and digest != incumbent
        benchmark = local_client.get("/api/imaging/benchmark").json()
        assert benchmark["modalities"]["image"]["standard_operating_point"]["decision_threshold"] == 0.0
        assert benchmark["external_validation"] is None
        assert post_scan(local_client, sample, "standard")[0] == "bipolar"
    assert imaging.artifact()["artifact_sha256"] == incumbent


def test_rejects_too_large_image_and_nonfinite_volume():
    response = client.post("/api/imaging/predict", content=b"\xff\xd8\xff" + b"\0" * 8_388_608)
    assert response.status_code == 413
    voxels = np.zeros((96, 96, 96), dtype=np.float32)
    voxels[0, 0, 0] = np.nan
    volume = nib.Nifti1Image(voxels, np.eye(4))
    volume.header.set_xyzt_units("mm")
    response = client.post("/api/imaging/predict", content=volume.to_bytes())
    assert response.status_code == 422 and "non-finite" in response.json()["detail"]


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
@pytest.mark.parametrize("mode", ["standard", "high_sensitivity"])
def test_prediction_returns_the_scored_slice_grid(fmt, mode):
    example = Path(__file__).resolve().parents[2] / "frontend/public/images/example-t1.png"
    with Image.open(example) as image:
        payload = encode(image, fmt)
    view = raster_view(payload)
    reference = np.array(artifact()["reference"]).reshape(view.shape)
    orientation = slice_orientation(view, reference)
    aligned = orient_slice(view, orientation)
    expected = aligned.reshape(8, 2, 8, 2).mean(axis=(1, 3))
    response = client.post("/api/imaging/predict", params={"operating_point": mode}, content=payload,
                           headers={"Content-Disposition": 'attachment; filename="example.nii"'})
    assert response.status_code == 200
    result = response.json()
    assert result["input_format"] == fmt.lower()
    kind = result["benchmark"]["representation"]
    detail = orient_slice(raster_view(payload, 48), orientation)
    assert_scored_features(result, classifier_features(kind, aligned[None], detail))
    np.testing.assert_array_equal(result["input_grid"]["pixels"], np.rint(expected.T[::-1] * 255))
    assert ("edge directions" in result["input_grid"]["description"]) == (mode == "high_sensitivity")


def test_single_subject_preview_omits_caption_and_accepts_jpeg():
    preview = dataset / "preview" / "control_sub-10159.png"
    if not preview.is_file():
        pytest.skip("Supplied imaging dataset not present")
    image = Image.open(preview).convert("RGB")
    alternate = image.copy()
    alternate.paste("black", (5, 186, 190, 210))
    np.testing.assert_array_equal(raster_view(encode(alternate)), raster_view(encode(image)))
    bigger = image.resize((400, 428), Image.Resampling.NEAREST)
    np.testing.assert_allclose(raster_view(encode(bigger)), raster_view(encode(image)), atol=0.035)
    gray16 = Image.fromarray(np.asarray(image.convert("L").crop((10, 5, 190, 185)), dtype=np.uint16) * 257)
    np.testing.assert_allclose(raster_view(encode(gray16)), raster_view(encode(image)), atol=0.002)
    for fmt in ("PNG", "JPEG"):
        response = client.post("/api/imaging/predict?operating_point=high_sensitivity", content=encode(image, fmt))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["modality"] == "image" and 0 < result["model_score"] < 1
        assert result["predicted_group"] in {"bipolar", "control"}
        assert result["benchmark"] == artifact()["modalities"]["image"]
    fake_label = PngImagePlugin.PngInfo()
    fake_label.add_text("Label", "Participant with opposite diagnosis")
    encoded = io.BytesIO()
    alternate.save(encoded, format="PNG", pnginfo=fake_label)
    altered = client.post("/api/imaging/predict", content=encoded.getvalue(),
                          headers={"Content-Disposition": 'attachment; filename="another-group.png"'})
    unchanged = client.post("/api/imaging/predict", content=preview.read_bytes())
    assert altered.json()["model_score"] == unchanged.json()["model_score"]
    standard = client.post("/api/imaging/predict?operating_point=standard", content=preview.read_bytes())
    assert standard.status_code == 200
    assert standard.json()["operating_point"] == "standard"
    assert standard.json()["decision_threshold"] == artifact()["standard_classifiers"]["image"]["decision_threshold"]
    assert standard.json()["benchmark"] == artifact()["modalities"]["image"]["standard_operating_point"]
    assert unchanged.json()["operating_point"] == "standard"
    assert unchanged.json() == standard.json()
    sheet = dataset / "preview" / "dataset_contact_sheet.png"
    assert client.post("/api/imaging/predict", content=sheet.read_bytes()).status_code == 422


def test_single_subject_raw_t1_prediction():
    scan = dataset / "raw" / "control" / "sub-10159_T1w.nii.gz"
    if not scan.is_file():
        pytest.skip("Supplied imaging dataset not present")
    response = client.post("/api/imaging/predict?operating_point=high_sensitivity", content=scan.read_bytes())
    assert response.status_code == 200, response.text
    assert response.json()["modality"] == "volume"
    assert response.json()["input_format"] == "nifti"
    cube = volume_cube(np.asanyarray(nib.as_closest_canonical(nib.load(scan)).dataobj)).reshape(32, 32, 32)
    expected = np.rint(cube[:, :, 16].T[::-1] * 255)
    np.testing.assert_array_equal(response.json()["input_grid"]["pixels"], expected)
    assert "central axial slice" in response.json()["input_grid"]["description"]
    assert response.json()["benchmark"] == artifact()["modalities"]["volume"]
    standard = client.post("/api/imaging/predict?operating_point=standard", content=scan.read_bytes())
    assert standard.status_code == 200
    for scored in (standard.json(), response.json()):
        assert_scored_features(scored, cube)
    assert standard.json()["input_grid"] == response.json()["input_grid"]
    assert standard.json()["decision_threshold"] == artifact()["standard_classifiers"]["volume"]["decision_threshold"]
    assert standard.json()["benchmark"] == artifact()["modalities"]["volume"]["standard_operating_point"]
    # Shift only a descriptive NIfTI header field; image data stay bit-identical.
    import gzip
    raw = bytearray(gzip.decompress(scan.read_bytes()))
    raw[148:228] = b"An unrelated person and diagnosis".ljust(80, b"\0")
    altered = client.post("/api/imaging/predict", content=bytes(raw))
    assert altered.status_code == 200 and altered.json()["model_score"] == standard.json()["model_score"]


def test_frozen_holdout_is_identical_across_formats_and_disjoint():
    from data.verify_imaging import frozen_split
    if not (dataset / "metadata_all_t1.csv").is_file():
        pytest.skip("Supplied imaging dataset not present")
    train, test = frozen_split(dataset)
    assert len(train) == 130 and len(test) == 44
    assert len({s for s, _ in train} & {s for s, _ in test}) == 0
    assert sum(group == "bipolar" for _, group in test) == 12


def test_replay_counts_rejections_in_accuracy_and_class_rates():
    from data.verify_imaging import summarize
    result = summarize(["bipolar", "bipolar", "control", "control"],
                       [("bipolar", .8), (None, None), ("bipolar", .7), ("control", .1)])
    assert result["confusion"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 0}
    assert result["rejected_bipolar"] == 1 and result["accepted"] == 3
    assert result["sensitivity"] == result["specificity"] == result["accuracy"] == .5
    with pytest.raises(ValueError, match="Every selected participant"):
        summarize(["bipolar", "control"], [("bipolar", .8)])


@pytest.mark.parametrize("mode,table", [("standard", "standard_classifiers"), ("high_sensitivity", "classifiers")])
def test_serving_uses_the_selected_cutoff(monkeypatch, mode, table):
    from backend.app.ml import imaging
    preview = dataset / "preview" / "control_sub-10159.png"
    if not preview.is_file():
        pytest.skip("Supplied imaging dataset not present")
    base = imaging.artifact()
    for cutoff, expected in ((0.0, "bipolar"), (1.0, "control")):
        classifiers = {**base[table], "image": {**base[table]["image"], "decision_threshold": cutoff}}
        monkeypatch.setattr(imaging, "artifact", lambda: {**base, table: classifiers})
        response = client.post("/api/imaging/predict", params={"operating_point": mode}, content=preview.read_bytes())
        assert response.status_code == 200
        assert response.json()["predicted_group"] == expected
        assert response.json()["decision_threshold"] == cutoff


def test_unsupported_operating_point_rejected_before_scan_decoding():
    res = client.post("/api/imaging/predict", params={"operating_point": "arbitrary"}, content=b"")
    assert res.status_code == 422
    assert any(err["loc"] == ["query", "operating_point"] for err in res.json()["detail"])


def test_selection_keeps_sensitivity_primary_when_specificity_goal_cannot_be_met():
    from data.train_imaging import operating_point
    labels = np.array([1] * 5 + [0] * 5)
    scores = np.array([.2, .2, .2, .2, .9, .1, .4, .5, .6, .7])
    accepted = np.ones(len(scores), dtype=bool)
    _, sensitive = operating_point(labels, scores, accepted)
    _, first_trial = operating_point(labels, scores, accepted, sensitivity_first=False)
    assert np.mean(scores[labels == 1] >= sensitive) >= .8
    assert np.mean(scores[labels == 0] < sensitive) < .6
    assert np.mean(scores[labels == 1] >= first_trial) < .8
    assert np.mean(scores[labels == 0] < first_trial) >= .6

def test_replay_counts_transport_and_input_limits_as_rejections():
    from data.verify_imaging import post_scan
    assert post_scan(client, b"", "standard") == (None, None)
    assert post_scan(client, b"\xff\xd8\xff" + bytes(8_388_608), "standard") == (None, None)


def test_trial_comparison_rejects_unaccounted_patients_and_mismatched_weight_files(tmp_path):
    from data.compare_imaging_trials import compare, counts
    metrics = {"confusion": {"tp": 1, "tn": 1, "fp": 0, "fn": 0}, "correct": 2,
               "total": 4, "rejected": 2, "accuracy": .5, "balanced_accuracy": .5}
    assert counts(metrics, 2, 2)["rejected"] == 2
    with pytest.raises(ValueError, match="denominators"):
        counts({**metrics, "rejected": 0}, 2, 2)
    model = tmp_path / "model"
    model.write_bytes(b"weights")
    dev = tmp_path / "dev.json"
    dev.write_text('{"base_artifact_sha256":"stale","candidate_sha256":"stale"}', encoding="utf-8")
    with pytest.raises(ValueError, match="artifact bytes"):
        compare([model, model], dev, [], [])
