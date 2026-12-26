"""Offline training, evaluation, and model export for ROOTS category classifier.

Usage (from uploads/):
    python -m ml.train_classifier

Reads ONLY the existing bundled labelled cultural records:
  - backend/library_entries.json + backend/library.json (250 editorial records)
  - backend/seed_atlas.json (41 bundled stories mapped via FRONTEND_TO_BACKEND_CATEGORY)

Does NOT write to the database, does NOT insert synthetic records into the
archive, and splits train/test BEFORE fitting vectorizers or tuning models
to guarantee zero training-test leakage.

Saves:
  - backend/models/category_classifier.joblib
  - backend/models/model_metadata.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

UPLOADS_DIR = Path(__file__).resolve().parent.parent
if str(UPLOADS_DIR) not in sys.path:
    sys.path.insert(0, str(UPLOADS_DIR))

from backend import categorise, library_entries, ml_classifier  # noqa: E402

RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_DIR = UPLOADS_DIR / "backend" / "models"
MODEL_PATH = MODEL_DIR / "category_classifier.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


def load_real_dataset() -> tuple[list[str], list[str], dict[str, Any]]:
    """Load the 291 real archive records without modifying any source files."""
    texts: list[str] = []
    labels: list[str] = []
    sources: Counter[str] = Counter()
    dropped = 0
    seen_keys: set[tuple[str, str]] = set()

    # 1. Editorial Library edition (250 records, already labelled with backend slugs).
    entries = library_entries.edition()
    for row in entries.values():
        cat = (row.get("category") or "").strip()
        title = (row.get("title") or "").strip()
        body = f"{(row.get('summary') or '').strip()}\n\n{(row.get('body') or '').strip()}".strip()
        if not cat or cat not in categorise.TAXONOMY or not title or not body:
            dropped += 1
            continue
        norm = ml_classifier.normalize_text(title, body)
        dedup_key = (title.casefold(), norm[:200])
        if dedup_key in seen_keys:
            dropped += 1
            continue
        seen_keys.add(dedup_key)
        texts.append(norm)
        labels.append(cat)
        sources["library_entries"] += 1

    # 2. Seed atlas stories (41 records, mapped identically to backend/seed.py).
    seed_path = UPLOADS_DIR / "backend" / "seed_atlas.json"
    seed_stories = json.loads(seed_path.read_text(encoding="utf-8"))["stories"]
    for story in seed_stories:
        fe_cat = (story.get("category") or "").strip()
        cat = categorise.FRONTEND_TO_BACKEND_CATEGORY.get(fe_cat, "")
        title = (story.get("title") or "").strip()
        entry_parts = story.get("entry") or []
        summary = (story.get("summary") or "").strip()
        body = "\n\n".join(p.strip() for p in [summary, *entry_parts] if p and p.strip())
        if not cat or cat not in categorise.TAXONOMY or not title or not body:
            dropped += 1
            continue
        norm = ml_classifier.normalize_text(title, body)
        dedup_key = (title.casefold(), norm[:200])
        if dedup_key in seen_keys:
            dropped += 1
            continue
        seen_keys.add(dedup_key)
        texts.append(norm)
        labels.append(cat)
        sources["seed_atlas"] += 1

    counts = dict(sorted(Counter(labels).items()))
    missing_slugs = [slug for slug in categorise.TAXONOMY if slug not in counts]
    meta = {
        "total_records": len(texts),
        "dropped_invalid_or_duplicate": dropped,
        "source_composition": dict(sources),
        "class_distribution": counts,
        "taxonomy_slugs_without_labelled_examples": missing_slugs,
        "synthetic_records_used": 0,
    }
    return texts, labels, meta


def _word_vec(min_df: int = 1, max_features: int = 12000) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
        min_df=min_df,
        max_features=max_features,
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
    )


def _hybrid_vec(min_df: int = 2) -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
            min_df=min_df,
            max_features=12000,
            token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            strip_accents="unicode",
            min_df=3,
            max_features=20000,
        )),
    ])


def candidate_models() -> list[tuple[str, Pipeline]]:
    return [
        ("dummy_majority", Pipeline([("vec", _word_vec()), ("clf", DummyClassifier(strategy="most_frequent"))])),
        ("mnb_word_a0.3", Pipeline([("vec", _word_vec(min_df=1)), ("clf", MultinomialNB(alpha=0.3))])),
        ("mnb_word_a0.1", Pipeline([("vec", _word_vec(min_df=1)), ("clf", MultinomialNB(alpha=0.1))])),
        ("cnb_word_a0.5", Pipeline([("vec", _word_vec(min_df=1)), ("clf", ComplementNB(alpha=0.5))])),
        ("cnb_word_a0.3", Pipeline([("vec", _word_vec(min_df=1)), ("clf", ComplementNB(alpha=0.3))])),
        ("cnb_hybrid_a0.5", Pipeline([("vec", _hybrid_vec(min_df=2)), ("clf", ComplementNB(alpha=0.5))])),
        ("lr_word_balanced_a0.5", Pipeline([
            ("vec", _word_vec(min_df=1)),
            ("clf", LogisticRegression(alpha=0.5, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])),
        ("lr_word_balanced_a0.25", Pipeline([
            ("vec", _word_vec(min_df=1)),
            ("clf", LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])),
        ("lr_word_balanced_a0.125", Pipeline([
            ("vec", _word_vec(min_df=1)),
            ("clf", LogisticRegression(alpha=0.125, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])),
        ("lr_word_unweighted_a0.25", Pipeline([
            ("vec", _word_vec(min_df=1)),
            ("clf", LogisticRegression(alpha=0.25, max_iter=2000, random_state=RANDOM_STATE)),
        ])),
        ("lr_hybrid_balanced_a0.5", Pipeline([
            ("vec", _hybrid_vec(min_df=2)),
            ("clf", LogisticRegression(alpha=0.5, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])),
        ("lr_hybrid_balanced_a0.25", Pipeline([
            ("vec", _hybrid_vec(min_df=2)),
            ("clf", LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])),
        ("lr_hybrid_unweighted_a0.25", Pipeline([
            ("vec", _hybrid_vec(min_df=2)),
            ("clf", LogisticRegression(alpha=0.25, max_iter=2000, random_state=RANDOM_STATE)),
        ])),
    ]


def eval_lexical_on_split(raw_records: list[tuple[str, str]], y_true: list[str]) -> dict[str, Any]:
    preds = [categorise.lexical_predict(title, text)["category"] for title, text in raw_records]
    acc = accuracy_score(y_true, preds)
    present_labels = sorted(set(y_true))
    macro_f1 = f1_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)
    covered = sum(p != categorise.UNCATEGORISED for p in preds)
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1_over_true_labels": round(float(macro_f1), 4),
        "coverage": round(covered / len(preds), 4) if preds else 0.0,
        "uncategorised_count": sum(p == categorise.UNCATEGORISED for p in preds),
    }


def load_raw_title_body_pairs() -> list[tuple[str, str]]:
    """Parallel raw (title, body) pairs in exact same order as load_real_dataset()."""
    pairs: list[tuple[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for row in library_entries.edition().values():
        cat = (row.get("category") or "").strip()
        title = (row.get("title") or "").strip()
        body = f"{(row.get('summary') or '').strip()}\n\n{(row.get('body') or '').strip()}".strip()
        if not cat or cat not in categorise.TAXONOMY or not title or not body:
            continue
        norm = ml_classifier.normalize_text(title, body)
        k = (title.casefold(), norm[:200])
        if k in seen_keys:
            continue
        seen_keys.add(k)
        pairs.append((title, body))
    seed_path = UPLOADS_DIR / "backend" / "seed_atlas.json"
    for story in json.loads(seed_path.read_text(encoding="utf-8"))["stories"]:
        cat = categorise.FRONTEND_TO_BACKEND_CATEGORY.get((story.get("category") or "").strip(), "")
        title = (story.get("title") or "").strip()
        summary = (story.get("summary") or "").strip()
        body = "\n\n".join(p.strip() for p in [summary, *(story.get("entry") or [])] if p and p.strip())
        if not cat or cat not in categorise.TAXONOMY or not title or not body:
            continue
        norm = ml_classifier.normalize_text(title, body)
        k = (title.casefold(), norm[:200])
        if k in seen_keys:
            continue
        seen_keys.add(k)
        pairs.append((title, body))
    return pairs


def calibrate_threshold(y_true: np.ndarray, oof_probs: np.ndarray, classes: list[str]) -> tuple[float, list[dict[str, float]]]:
    """Evaluate precision/accuracy vs coverage on CV out-of-fold probabilities."""
    pred_idx = np.argmax(oof_probs, axis=1)
    top_prob = np.max(oof_probs, axis=1)
    preds = np.array([classes[i] for i in pred_idx])
    sweep: list[dict[str, float]] = []
    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        mask = top_prob >= t
        cov = float(mask.mean())
        acc_cov = float((preds[mask] == y_true[mask]).mean()) if mask.any() else 0.0
        sweep.append({"threshold": t, "coverage": round(cov, 4), "accuracy_on_covered": round(acc_cov, 4)})
    # Choose the lowest threshold that keeps precision >= 0.90 on CV OOF predictions
    # so uncertain, unrelated, and unseen-language text falls back cleanly to lexical rules.
    chosen = 0.40
    for row in sweep:
        if row["coverage"] >= 0.35 and row["accuracy_on_covered"] >= 0.90:
            chosen = row["threshold"]
            break
    return chosen, sweep


def main() -> None:
    texts, labels, data_meta = load_real_dataset()
    raw_pairs = load_raw_title_body_pairs()
    assert len(texts) == len(raw_pairs) == len(labels)

    # Strict featurization ordering: split BEFORE fitting vectorizers or selecting models.
    idx = np.arange(len(texts))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    X_train = [texts[i] for i in train_idx]
    y_train = np.array([labels[i] for i in train_idx])
    X_test = [texts[i] for i in test_idx]
    y_test = np.array([labels[i] for i in test_idx])
    raw_test = [raw_pairs[i] for i in test_idx]

    # Assert zero exact text overlap between train and held-out test sets.
    assert not (set(X_train) & set(X_test)), "Train/test leakage detected!"

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results: list[dict[str, Any]] = []
    best_name = ""
    best_score = -1.0
    best_oof: np.ndarray | None = None
    best_classes: list[str] = []

    print(f"Dataset: {data_meta['total_records']} real records "
          f"(train={len(X_train)}, held-out test={len(X_test)})")
    print(f"Classes ({len(data_meta['class_distribution'])} populated): {data_meta['class_distribution']}")
    print(f"Taxonomy slugs with 0 labelled examples: {data_meta['taxonomy_slugs_without_labelled_examples']}\n")
    print("=== 5-Fold Stratified CV on Training Set (selecting by Macro F1) ===")

    for name, pipe in candidate_models():
        oof_preds = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict")
        cv_acc = accuracy_score(y_train, oof_preds)
        cv_macro_f1 = f1_score(y_train, oof_preds, average="macro", zero_division=0)
        cv_weighted_f1 = f1_score(y_train, oof_preds, average="weighted", zero_division=0)
        entry = {
            "model": name,
            "cv_accuracy": round(float(cv_acc), 4),
            "cv_macro_f1": round(float(cv_macro_f1), 4),
            "cv_weighted_f1": round(float(cv_weighted_f1), 4),
        }
        cv_results.append(entry)
        print(f"  {name:26s} acc={cv_acc:.4f}  macro_f1={cv_macro_f1:.4f}  weighted_f1={cv_weighted_f1:.4f}")
        if name != "dummy_majority" and cv_macro_f1 > best_score:
            best_score = cv_macro_f1
            best_name = name
            # Compute out-of-fold probabilities on training set for threshold calibration.
            best_oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")
            fit_tmp = pipe.fit(X_train, y_train)
            best_classes = [str(c) for c in fit_tmp.classes_]

    # Build a fresh instance of the winning model, fit ONLY on X_train, and evaluate once on X_test.
    chosen_pipe = dict(candidate_models())[best_name]
    chosen_pipe.fit(X_train, y_train)
    test_preds = chosen_pipe.predict(X_test)
    test_probs = chosen_pipe.predict_proba(X_test)
    classes = [str(c) for c in chosen_pipe.classes_]

    test_acc = accuracy_score(y_test, test_preds)
    test_macro_f1 = f1_score(y_test, test_preds, labels=classes, average="macro", zero_division=0)
    test_weighted_f1 = f1_score(y_test, test_preds, labels=classes, average="weighted", zero_division=0)
    per_class = classification_report(
        y_test, test_preds, labels=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, test_preds, labels=classes).tolist()

    # Baselines evaluated on the EXACT same held-out test set.
    majority_label = Counter(y_train.tolist()).most_common(1)[0][0]
    maj_preds = [majority_label] * len(y_test)
    majority_baseline = {
        "predicted_class": majority_label,
        "accuracy": round(float(accuracy_score(y_test, maj_preds)), 4),
        "macro_f1": round(float(f1_score(y_test, maj_preds, labels=classes, average="macro", zero_division=0)), 4),
    }
    lexical_baseline = eval_lexical_on_split(raw_test, y_test.tolist())

    assert best_oof is not None
    threshold, threshold_sweep = calibrate_threshold(y_train, best_oof, best_classes)

    # Also evaluate the combined ML (at calibrated threshold) + lexical fallback pipeline on X_test!
    top_test_prob = np.max(test_probs, axis=1)
    combined_preds = []
    ml_used = 0
    for i, prob in enumerate(top_test_prob):
        if prob >= threshold:
            combined_preds.append(str(test_preds[i]))
            ml_used += 1
        else:
            combined_preds.append(categorise.lexical_predict(raw_test[i][0], raw_test[i][1])["category"])
    combined_eval = {
        "threshold": threshold,
        "ml_used_count": ml_used,
        "lexical_fallback_count": len(y_test) - ml_used,
        "ml_coverage": round(ml_used / len(y_test), 4),
        "accuracy": round(float(accuracy_score(y_test, combined_preds)), 4),
        "macro_f1_over_true_labels": round(
            float(f1_score(y_test, combined_preds, labels=classes, average="macro", zero_division=0)), 4
        ),
        "uncategorised_count": sum(p == categorise.UNCATEGORISED for p in combined_preds),
    }

    print(f"\n=== Selected Model: {best_name} (held-out test, n={len(y_test)}) ===")
    print(f"Held-out accuracy={test_acc:.4f}  macro_f1={test_macro_f1:.4f}  weighted_f1={test_weighted_f1:.4f}")
    print(f"Majority baseline: {majority_baseline}")
    print(f"Lexical baseline : {lexical_baseline}")
    print(f"Calibrated threshold (CV OOF): {threshold}")
    print(f"Combined ML+lexical on held-out test: {combined_eval}")
    print("\nPer-category report (held-out test, ML standalone):")
    print(classification_report(y_test, test_preds, labels=classes, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):", classes)
    for row_label, row in zip(classes, cm):
        print(f"  {row_label:24s}: {row}")

    # Refit the exact winning pipeline configuration on all 291 real archive records for inference.
    final_pipe = dict(candidate_models())[best_name]
    final_pipe.fit(texts, labels)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_PATH, compress=3)
    size_bytes = MODEL_PATH.stat().st_size

    metadata = {
        "model_name": best_name,
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_count": len(X_train),
        "test_count": len(X_test),
        "refit_on_full_dataset_count": len(texts),
        "classes": classes,
        "confidence_threshold": threshold,
        "artifact_bytes": size_bytes,
        "dataset": data_meta,
        "cv_comparison": cv_results,
        "held_out_test_metrics": {
            "accuracy": round(float(test_acc), 4),
            "macro_f1": round(float(test_macro_f1), 4),
            "weighted_f1": round(float(test_weighted_f1), 4),
            "per_class": {
                c: {
                    "precision": round(float(per_class[c]["precision"]), 4),
                    "recall": round(float(per_class[c]["recall"]), 4),
                    "f1": round(float(per_class[c]["f1-score"]), 4),
                    "support": int(per_class[c]["support"]),
                }
                for c in classes
            },
            "confusion_matrix": {"labels": classes, "matrix": cm},
        },
        "baselines_on_held_out_test": {
            "majority_class": majority_baseline,
            "lexical_classifier": lexical_baseline,
        },
        "threshold_sweep_cv_oof": threshold_sweep,
        "combined_ml_plus_lexical_held_out_test": combined_eval,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved model to {MODEL_PATH} ({size_bytes:,} bytes)")
    print(f"Saved metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
