"""Lightweight offline-trained scikit-learn classifier for ROOTS categories.

Strictly additive helper called only by ``categorise.predict`` when automatic
category classification is triggered. Never trains during API requests, never
calls external APIs, and returns ``None`` whenever ML inference is disabled,
unavailable, fails, or falls below the confidence threshold so the existing
lexical classifier can handle the record seamlessly.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "category_classifier.joblib"
DEFAULT_METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Evidence-calibrated default; overridden by model_metadata.json or env var.
DEFAULT_CONFIDENCE_THRESHOLD = 0.40

_DISABLED_VALUES = {"0", "false", "no", "off"}
_LOCK = threading.Lock()
_CACHED_PATH: str | None = None
_CACHED_MODEL: Any = None
_CACHED_THRESHOLD: float = DEFAULT_CONFIDENCE_THRESHOLD
_LOAD_FAILED_PATH: str | None = None


def normalize_text(title: str, text: str) -> str:
    """Unicode-normalized input text (title repeated twice to mirror lexical weighting)."""
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()
    combined = " ".join(part for part in (clean_title, clean_title, clean_text) if part)
    normalized = unicodedata.normalize("NFKC", combined).casefold()
    # Collapse excess whitespace while preserving all Unicode letters/scripts.
    return re.sub(r"\s+", " ", normalized).strip()


def is_enabled() -> bool:
    """True unless explicitly disabled via ``ROOTS_ML_CLASSIFIER`` env var."""
    return os.environ.get("ROOTS_ML_CLASSIFIER", "1").strip().lower() not in _DISABLED_VALUES


def model_path() -> Path:
    custom = os.environ.get("ROOTS_ML_MODEL_PATH", "").strip()
    return Path(custom) if custom else DEFAULT_MODEL_PATH


def confidence_threshold() -> float:
    raw = os.environ.get("ROOTS_ML_CONFIDENCE_THRESHOLD", "").strip()
    if raw:
        try:
            value = float(raw)
            if 0.0 <= value <= 1.0:
                return value
        except ValueError:
            LOGGER.warning("Ignoring invalid ROOTS_ML_CONFIDENCE_THRESHOLD=%r", raw)
    return _CACHED_THRESHOLD


def reset_cache() -> None:
    """Clear the cached model handle (used by tests or after retraining)."""
    global _CACHED_PATH, _CACHED_MODEL, _CACHED_THRESHOLD, _LOAD_FAILED_PATH
    with _LOCK:
        _CACHED_PATH = None
        _CACHED_MODEL = None
        _CACHED_THRESHOLD = DEFAULT_CONFIDENCE_THRESHOLD
        _LOAD_FAILED_PATH = None


def _load_metadata_threshold(path: Path) -> float:
    meta_path = path.with_name("model_metadata.json")
    if not meta_path.is_file():
        return DEFAULT_CONFIDENCE_THRESHOLD
    try:
        import json

        data = json.loads(meta_path.read_text(encoding="utf-8"))
        value = float(data.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        if 0.0 <= value <= 1.0:
            return value
    except Exception:
        LOGGER.warning("Could not read ML metadata threshold from %s", meta_path, exc_info=True)
    return DEFAULT_CONFIDENCE_THRESHOLD


def _load_model() -> Any | None:
    global _CACHED_PATH, _CACHED_MODEL, _CACHED_THRESHOLD, _LOAD_FAILED_PATH
    target = model_path()
    target_key = str(target)
    if _CACHED_PATH == target_key and _CACHED_MODEL is not None:
        return _CACHED_MODEL
    if _LOAD_FAILED_PATH == target_key:
        return None
    with _LOCK:
        if _CACHED_PATH == target_key and _CACHED_MODEL is not None:
            return _CACHED_MODEL
        if _LOAD_FAILED_PATH == target_key:
            return None
        if not target.is_file():
            LOGGER.warning("ML category model not found at %s; using lexical fallback.", target)
            _LOAD_FAILED_PATH = target_key
            return None
        try:
            import joblib

            model = joblib.load(target)
            if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
                raise TypeError("Loaded artifact does not implement predict_proba/classes_.")
            _CACHED_MODEL = model
            _CACHED_PATH = target_key
            _CACHED_THRESHOLD = _load_metadata_threshold(target)
            _LOAD_FAILED_PATH = None
            return model
        except Exception:
            LOGGER.warning(
                "Failed to load ML category model from %s; using lexical fallback.",
                target,
                exc_info=True,
            )
            _LOAD_FAILED_PATH = target_key
            return None


def predict(title: str, text: str, *, threshold: float | None = None) -> dict | None:
    """Return a categorisation dict if ML inference is confident, else ``None``.

    Output contract matches ``categorise.predict``:
    ``{"category": slug, "confidence": float, "requires_review": bool, "scores": {slug: float}}``.
    """
    if not is_enabled():
        return None
    raw_combined = f"{title or ''} {text or ''}"
    if len(re.findall(r"[^\W\d_]+", raw_combined, re.UNICODE)) < 2:
        return None
    sample = normalize_text(title, text)
    if not sample:
        return None
    model = _load_model()
    if model is None:
        return None
    try:
        # Never classify purely from intercept priors when zero known n-grams appear
        # (e.g. unseen scripts/languages or gibberish).
        named = getattr(model, "named_steps", None)
        if named and "vec" in named and named["vec"].transform([sample]).nnz == 0:
            return None
        probs = model.predict_proba([sample])[0]
        classes = [str(c) for c in model.classes_]
        ranked = sorted(
            ((slug, float(prob)) for slug, prob in zip(classes, probs)),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if not ranked:
            return None
        top_slug, top_prob = ranked[0]
        cutoff = confidence_threshold() if threshold is None else threshold
        if top_prob < cutoff:
            return None
        return {
            "category": top_slug,
            "confidence": round(top_prob, 3),
            "requires_review": False,
            "scores": {slug: round(prob, 4) for slug, prob in ranked if prob > 0},
        }
    except Exception:
        LOGGER.warning("ML category inference failed; falling back to lexical classifier.", exc_info=True)
        return None
