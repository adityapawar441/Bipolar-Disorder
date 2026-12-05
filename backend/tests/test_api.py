from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from backend.app.main import app
from backend.app.database import Base, engine, init_db, SessionLocal
from backend.app.ml.mdq_data import MDQ_FEATURE_KEYS, evaluate_clinical_mdq
from backend.app.ml.sentiment import analyze_journal_sentiment
from backend.app.models import Assessment, User


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


def register(client, name):
    data = {"email": f"{name}+test@example.com", "password": "sample-password"}
    response = client.post("/api/auth/register", json=data)
    assert response.status_code == 201, response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}, data


def questionnaire():
    return {"responses": {key: (2 if key == "impairment_level" else 1) for key in MDQ_FEATURE_KEYS},
            "model_key": "decision_tree", "journal_text": "Not tired today."}


def test_root_and_catalog(client):
    assert "screening/research tool" in client.get("/").json()["disclaimer"]
    catalog = client.get("/api/ml/questions").json()
    assert [q["id"] for q in catalog["questions"]] == MDQ_FEATURE_KEYS
    assert all(q["time_frame"] == "Lifetime" for q in catalog["questions"])
    metrics = client.get("/api/ml/models").json()
    assert set(metrics["models"]) == {"decision_tree", "random_forest", "svm", "logistic_regression", "xgboost"}
    assert all(0 <= model[key] <= 1 for model in metrics["models"].values()
               for key in ("accuracy", "precision", "recall", "f1", "roc_auc"))


def test_auth_workflow(client):
    auth, data = register(client, "research")
    assert client.post("/api/auth/register", json=data).status_code == 400
    assert client.post("/api/auth/register", json={**data, "password": "é" * 37}).status_code == 422
    assert client.post("/api/auth/login", json=data).status_code == 200
    assert client.get("/api/auth/me", headers=auth).json()["email"] == data["email"]
    assert client.get("/api/auth/me").status_code == 401


def test_required_answers_and_models(client):
    payload = questionnaire()
    for path in ("/api/ml/explain", "/api/ml/predict"):
        assert client.post(path, json={**payload, "model_key": "unknown"}).status_code == 422
        assert client.post(path, json={**payload, "responses": {}}).status_code == 422
        assert client.post(path, json={**payload, "responses": {**payload["responses"], "q99": 1}}).status_code == 422
        assert client.post(path, json={**payload, "responses": {**payload["responses"], "q1_hyper": 2}}).status_code == 422


def test_mdq_boundary_and_journal():
    answers = {key: int(i < 7) for i, key in enumerate(MDQ_FEATURE_KEYS)}
    answers.update(co_occurrence=1, impairment_level=2)
    assert evaluate_clinical_mdq(answers)["is_positive_screen"]
    for changed in ({"q1_hyper": 0}, {"co_occurrence": 0}, {"impairment_level": 1}):
        assert not evaluate_clinical_mdq({**answers, **changed})["is_positive_screen"]
    text = analyze_journal_sentiment("I wasn't tired.")
    assert text["matched_keywords"] == ["tired"] and "Word matches" in text["summary"]


def test_prediction_save_and_history(client):
    auth, _ = register(client, "first")
    other, _ = register(client, "second")
    res = client.post("/api/ml/predict", json=questionnaire())
    assert res.status_code == 200, res.text
    assert "Your answers met all three MDQ screening criteria." in res.json()["indicator_reasons"]
    result = res.json()
    assert "screening/research tool" in result["disclaimer"]
    assert result["symptom_count"] == 13 and result["clinical_mdq_status"]["is_positive_screen"]
    assert result["explanation"]["shap_available"] and len(result["explanation"]["shap_explanations"]) == 16
    assert result["explanation"]["lime_available"] and result["explanation"]["shap_unit"] == "probability"
    assert result["sentiment_analysis"]["matched_keywords"] == ["tired"]
    body = {"save_token": result["save_token"]}
    assert client.post("/api/assessments/", json=body).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer " + result["save_token"]}).status_code == 401
    assert client.post("/api/assessments/", json={"save_token": auth["Authorization"][7:]}, headers=auth).status_code == 422
    assert client.post("/api/assessments/", json={**body, "risk_score": 5}, headers=auth).status_code == 422
    assert client.post("/api/assessments/", json={"save_token": "invalid"}, headers=auth).status_code == 422
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent = list(pool.map(lambda _: client.post("/api/assessments/", json=body, headers=auth), range(2)))
    assert [r.status_code for r in concurrent] == [201, 201]
    assert concurrent[0].json()["id"] == concurrent[1].json()["id"]
    saved = concurrent[0]
    assert saved.status_code == 201, saved.text
    record = saved.json()
    assert record["risk_score"] == result["risk_score"]
    assert record["responses"] == questionnaire()["responses"]
    assert client.post("/api/assessments/", json=body, headers=auth).json()["id"] == record["id"]
    summaries = client.get("/api/assessments/", headers=auth).json()
    assert [entry["id"] for entry in summaries] == [record["id"]]
    assert "journal_text" not in summaries[0]
    detail = "/api/assessments/" + str(record["id"])
    assert client.get(detail, headers=auth).json()["journal_text"] == "Not tired today."
    assert client.get(detail, headers=other).status_code == 404
    assert client.get("/api/assessments/", headers=other).json() == []
    assert client.get("/api/assessments/history/trend", headers=other).json() == []
    stamp = client.get("/api/assessments/history/trend", headers=auth).json()[0]["timestamp"]
    assert datetime.fromisoformat(stamp).tzinfo == timezone.utc


def test_legacy_database_gain_receipts_without_losing_rows(client):
    with SessionLocal() as db:
        user = User(email="legacy@example.com", hashed_password="unused")
        db.add(user)
        db.flush()
        old = Assessment(user_id=user.id, prediction_label=0, risk_score=.25, risk_indicator="Low Risk",
                         symptom_count=0, responses_json="{}", created_at=datetime(2020, 1, 1, 23))
        db.add(old)
        db.commit()
        old_id = old.id
    Base.metadata.tables["assessment_receipts"].drop(engine)
    init_db()
    assert "assessment_receipts" in inspect(engine).get_table_names()
    with SessionLocal() as db:
        assert db.get(Assessment, old_id).risk_score == .25


def test_failed_explanations_are_unavailable(monkeypatch, client):
    from backend.app.ml import explainers
    class Broken:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("unavailable")
    monkeypatch.setattr(explainers.shap, "TreeExplainer", Broken)
    response = client.post("/api/ml/explain", json=questionnaire())
    assert response.status_code == 200
    result = response.json()
    assert not result["shap_available"] and result["shap_explanations"] == []
    assert result["lime_available"]


def test_missing_scaler_rejects_scaled_prediction(monkeypatch, tmp_path, client):
    from backend.app.ml import explainers
    monkeypatch.setattr(explainers, "ARTIFACTS_DIR", str(tmp_path))
    (tmp_path / "benchmark_metrics.json").write_text("{}")
    original_load = explainers.load_artifact
    monkeypatch.setattr(explainers, "load_artifact", lambda path: object() if path.name == "model_svm.joblib" else original_load(path))
    response = client.post("/api/ml/predict", json={**questionnaire(), "model_key": "svm"})
    assert response.status_code == 503


def test_local_installation_keys_are_private_and_stable(tmp_path, monkeypatch):
    from backend.app import config
    monkeypatch.delenv("SECRET_KEY", raising=False)
    key_dirs = [tmp_path / "one", tmp_path / "two"]
    monkeypatch.setattr(config, "DATA_DIR", key_dirs[0])
    with ThreadPoolExecutor(max_workers=2) as pool:
        keys = list(pool.map(config.get_signing_key, ["sqlite://", "sqlite://"]))
    assert keys[0] == keys[1] and len(keys[0]) >= 32
    monkeypatch.setattr(config, "DATA_DIR", key_dirs[1])
    assert config.get_signing_key("sqlite://") != keys[0]
    with pytest.raises(ValueError, match="SECRET_KEY"):
        config.get_signing_key("postgresql://localhost/test")

def test_interrupted_training_preserves_active_bundle(tmp_path, monkeypatch):
    from backend.app.ml import train_pipeline
    monkeypatch.setattr(train_pipeline, "ARTIFACTS_DIR", str(tmp_path))
    old_manifest = tmp_path / "benchmark_metrics.json"
    old_manifest.write_text('{"existing": true}')
    def fail(*args, **kwargs):
        raise OSError("simulated incomplete write")
    monkeypatch.setattr(train_pipeline.joblib, "dump", fail)
    with pytest.raises(OSError, match="incomplete write"):
        train_pipeline.train_and_evaluate_all()
    assert old_manifest.read_text() == '{"existing": true}'
    assert list(tmp_path.iterdir()) == [old_manifest]


def test_artifact_compatibility_is_checked_before_loading(tmp_path, monkeypatch, client):
    import json
    from backend.app.ml import explainers
    monkeypatch.setattr(explainers, "ARTIFACTS_DIR", str(tmp_path))
    manifest = {"artifact_generation": "models-" + "1" * 32, "library_versions": {"scikit-learn": "old"}}
    (tmp_path / "benchmark_metrics.json").write_text(json.dumps(manifest))
    def unexpected_load(path):
        pytest.fail("Incompatible artifacts should be rejected before loading.")
    monkeypatch.setattr(explainers, "load_artifact", unexpected_load)
    assert client.post("/api/ml/predict", json=questionnaire()).status_code == 503


def test_maximum_journal_receipt_can_be_saved(monkeypatch, client):
    from backend.app.routers import ml
    monkeypatch.setattr(ml, "analyze_journal_sentiment", lambda text: {"has_journal": True})
    auth, _ = register(client, "longjournal")
    journal = "🌞" * 10000
    received = client.post("/api/ml/predict", json={**questionnaire(), "journal_text": journal})
    assert received.status_code == 200
    saved = client.post("/api/assessments/", headers=auth, json={"save_token": received.json()["save_token"]})
    assert saved.status_code == 201 and saved.json()["journal_text"] == journal
