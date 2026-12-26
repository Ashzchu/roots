"""Isolated tests for the lightweight ML cultural story classifier and fallback."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import categorise, db, main, ml_classifier


@pytest.fixture(autouse=True)
def _reset_ml_env(monkeypatch):
    monkeypatch.delenv("ROOTS_ML_CLASSIFIER", raising=False)
    monkeypatch.delenv("ROOTS_ML_MODEL_PATH", raising=False)
    monkeypatch.delenv("ROOTS_ML_CONFIDENCE_THRESHOLD", raising=False)
    ml_classifier.reset_cache()
    yield
    ml_classifier.reset_cache()


def test_model_artifact_metadata_and_contract():
    meta_path = Path(ml_classifier.DEFAULT_METADATA_PATH)
    model_path = Path(ml_classifier.DEFAULT_MODEL_PATH)
    assert model_path.is_file()
    assert meta_path.is_file()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["dataset"]["synthetic_records_used"] == 0
    assert meta["dataset"]["total_records"] == 291
    assert set(meta["classes"]).issubset(set(categorise.TAXONOMY.keys()))
    assert meta["confidence_threshold"] == 0.4
    assert meta["held_out_test_metrics"]["accuracy"] > meta["baselines_on_held_out_test"]["majority_class"]["accuracy"]
    assert meta["held_out_test_metrics"]["macro_f1"] > meta["baselines_on_held_out_test"]["lexical_classifier"]["macro_f1_over_true_labels"]

    result = categorise.predict(
        "Lantern Harvest Festival",
        "Every autumn the village gathers for an annual harvest festival with street processions, drums, and painted lanterns.",
    )
    assert set(result.keys()) == {"category", "confidence", "requires_review", "scores"}
    assert result["category"] == "festivals"
    assert isinstance(result["confidence"], float)
    assert 0.4 <= result["confidence"] <= 1.0
    assert result["requires_review"] is False


def test_edge_cases_empty_short_unrelated_and_multilingual():
    # Empty and single-word inputs must not invoke ML predictions.
    assert ml_classifier.predict("", "") is None
    assert ml_classifier.predict("River", "") is None
    empty_res = categorise.predict("", "")
    assert empty_res["category"] == categorise.UNCATEGORISED
    assert empty_res["requires_review"] is True

    # Unrelated non-heritage text should fall below threshold -> lexical fallback -> uncategorised.
    assert ml_classifier.predict("Laptop Battery", "My USB charger stopped working after updating the graphics driver on Windows.") is None
    tech_res = categorise.predict("Laptop Battery", "My USB charger stopped working after updating the graphics driver on Windows.")
    assert tech_res["category"] == categorise.UNCATEGORISED

    # Ambiguous short text falls back cleanly instead of guessing.
    ambig = categorise.predict("Village night", "People gather together at night when the season changes.")
    assert ambig["category"] == categorise.UNCATEGORISED

    # Unseen non-Latin scripts must return None (zero known n-grams or below threshold) rather than prior bias.
    assert ml_classifier.predict("दीपावली उत्सव", "हर साल गाँव में दीपों का त्योहार मनाया जाता है।") is None
    assert ml_classifier.predict("昔話と狐", "昔々、山の中に不思議な狐が住んでいて、村人たちにいたずらをしていたという物語です。") is None
    assert ml_classifier.predict("حكاية شعبية", "تروي جدتي هذه الحكاية الشعبية القديمة في كل شتاء حول النار.") is None


def test_confidence_threshold_and_lexical_fallback(monkeypatch):
    # High threshold forces fallback to existing lexical classifier.
    monkeypatch.setenv("ROOTS_ML_CONFIDENCE_THRESHOLD", "0.99")
    ml_result = ml_classifier.predict(
        "Grandmother recalls 1947",
        "My grandmother told this first-hand oral history testimony about what elders witnessed during the migration.",
    )
    assert ml_result is None
    fallback = categorise.predict(
        "Grandmother recalls 1947",
        "My grandmother told this first-hand oral history testimony about what elders witnessed during the migration.",
    )
    assert fallback == categorise.lexical_predict(
        "Grandmother recalls 1947",
        "My grandmother told this first-hand oral history testimony about what elders witnessed during the migration.",
    )
    assert fallback["category"] == "oral-histories"


def test_disabled_missing_and_corrupt_model_fallback(tmp_path, monkeypatch):
    title = "Lantern Harvest Festival"
    text = "Every autumn the whole village gathers for an annual harvest festival with street processions and drums."

    # 1. Explicit kill switch
    monkeypatch.setenv("ROOTS_ML_CLASSIFIER", "0")
    assert ml_classifier.predict(title, text) is None
    assert categorise.predict(title, text) == categorise.lexical_predict(title, text)
    monkeypatch.delenv("ROOTS_ML_CLASSIFIER")

    # 2. Missing artifact path
    monkeypatch.setenv("ROOTS_ML_MODEL_PATH", str(tmp_path / "does_not_exist.joblib"))
    ml_classifier.reset_cache()
    assert ml_classifier.predict(title, text) is None
    assert categorise.predict(title, text) == categorise.lexical_predict(title, text)

    # 3. Corrupt artifact file
    bad_file = tmp_path / "corrupt.joblib"
    bad_file.write_bytes(b"not a valid joblib artifact")
    monkeypatch.setenv("ROOTS_ML_MODEL_PATH", str(bad_file))
    ml_classifier.reset_cache()
    assert ml_classifier.predict(title, text) is None
    assert categorise.predict(title, text) == categorise.lexical_predict(title, text)

    # 4. Runtime exception inside predict()
    ml_classifier.reset_cache()
    monkeypatch.delenv("ROOTS_ML_MODEL_PATH")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated inference error")

    monkeypatch.setattr(ml_classifier, "predict", _boom)
    assert categorise.predict(title, text) == categorise.lexical_predict(title, text)


def test_manual_category_preserved_and_analyze_similarity_intact(tmp_path, monkeypatch):
    db_path = tmp_path / "ml_api.sqlite3"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("ROOTS_DEMO", "1")
    monkeypatch.setenv("ROOTS_SECURE_COOKIE", "0")
    db._engine = None
    db._Session = None
    importlib.reload(main)
    db.init_db()
    client = TestClient(main.app)
    main._RATE_BUCKETS.clear()

    signup = client.post(
        "/api/auth/signup",
        json={"name": "ML Tester", "email": "mltester@example.org", "password": "strong-password-555"},
    )
    assert signup.status_code == 200

    # Manual category selection MUST always override auto-classification.
    manual_res = client.post(
        "/api/contributions",
        json={
            "location": {"name": "Jaipur", "district": "Jaipur", "state": "Rajasthan", "country": "India"},
            "title": "Lantern Harvest Festival",
            "text": "Every autumn the whole village gathers for an annual harvest festival with street processions, drums, and painted lanterns.",
            "category": "rituals",
            "language": "en",
            "sourceType": "oral",
            "accountBasis": "community",
            "sourceLabel": "Village elders",
            "consent": True,
            "visibility": "public",
            "sensitive": False,
        },
    )
    assert manual_res.status_code == 201
    manual_data = manual_res.json()
    assert manual_data["category"] == "rituals"
    assert manual_data["categorySource"] == "manual"
    assert manual_data["categoryConfidence"] is None

    # Auto classification when category is omitted uses ML model when confident.
    auto_res = client.post(
        "/api/contributions",
        json={
            "location": {"name": "Jaipur", "district": "Jaipur", "state": "Rajasthan", "country": "India"},
            "title": "Woodblock Mask Carving",
            "text": "Artisans carve painted wooden masks and weave indigo handloom embroidery motifs passed down by craft guilds.",
            "category": None,
            "language": "en",
            "sourceType": "oral",
            "accountBasis": "generational",
            "sourceLabel": "Craft guild notes",
            "consent": True,
            "visibility": "public",
            "sensitive": False,
        },
    )
    assert auto_res.status_code == 201
    auto_data = auto_res.json()
    assert auto_data["category"] == "folk-art"
    assert auto_data["categorySource"] == "auto"
    assert isinstance(auto_data["categoryConfidence"], float)

    # backfill() never overwrites manual records.
    manual_rec = SimpleNamespace(
        title="Lantern Harvest Festival",
        text="Every autumn the village gathers for an annual harvest festival with drums.",
        category="rituals",
        category_source="manual",
        category_confidence=None,
    )
    auto_rec = SimpleNamespace(
        title="Woodblock Mask Carving",
        text="Artisans carve painted wooden masks and weave indigo handloom embroidery motifs.",
        category=categorise.UNCATEGORISED,
        category_source="auto",
        category_confidence=0.0,
    )
    report = categorise.backfill([manual_rec], [auto_rec])
    assert report["skipped_manual"] == 1
    assert manual_rec.category == "rituals"
    assert auto_rec.category == "folk-art"

    # Existing lexical similarity & analyze() output structure remain untouched.
    sim = categorise.similarity("lantern festival drums", "lantern festival drums parade")
    assert 0.5 < sim <= 1.0
    analysis = categorise.analyze(
        "Lantern Harvest Festival",
        "Every autumn the village gathers for an annual harvest festival with drums.",
        source_type="oral",
        published=[{"id": "s1", "title": "Lantern Harvest Festival", "text": "Annual harvest festival with drums and lanterns.", "category": "festivals"}],
    )
    assert set(analysis.keys()) == {"prediction", "flags", "candidates", "related"}
    assert set(analysis["prediction"].keys()) == {"category", "confidence"}
    assert analysis["candidates"] and analysis["candidates"][0]["storyId"] == "s1"


def test_training_split_has_zero_exact_leakage():
    from ml import train_classifier
    from sklearn.model_selection import train_test_split

    texts, labels, meta = train_classifier.load_real_dataset()
    assert meta["total_records"] == 291
    assert meta["dropped_invalid_or_duplicate"] == 0
    X_train, X_test = train_test_split(
        texts, test_size=train_classifier.TEST_SIZE, random_state=train_classifier.RANDOM_STATE, stratify=labels
    )
    assert not (set(X_train) & set(X_test))
