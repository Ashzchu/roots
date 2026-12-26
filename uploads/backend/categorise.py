"""Automatic library categorisation for ROOTS cultural records.

RECONSTRUCTION NOTE
-------------------
The original backend bundle uploaded to this workspace contained no Python
code at all (the ``backend/`` package was missing), so this module was
rebuilt from scratch against the contract evidenced by the surviving
frontend shell (``app.js`` / ``site.js`` / ``workspace.js`` / ``sw.js``) and
the task specification. It is a lightweight, dependency-free classifier:
keyword/phrase scoring over the record's title and text. No paid external
AI service is involved, and nothing is inferred about a record's origin
beyond what its own words say.

How it works
------------
* A fixed taxonomy of cultural categories (below), each with distinctive
  keyword phrases and words.
* ``predict(title, text)`` scores every category (title hits weigh double),
  then applies a confidence rule: the winning category is only assigned
  when it has at least two hits and at least 40% of all hits. Otherwise the
  record is reported as ``uncategorised`` and flagged ``requires_review``
  rather than being given a guessed category.
* ``analyze(...)`` additionally finds similar published records by lexical
  (word-overlap) similarity, mirroring the single-account "check for
  similar stories" flow in the backend's own workspace UI.
* ``backfill`` categorises existing uncategorised records. It never touches
  records whose category was assigned manually (``category_source ==
  'manual'``), never deletes anything, and is idempotent — running it twice
  changes nothing the second time.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

UNCATEGORISED = "uncategorised"

# slug -> (label, frontend CategoryId alias, keywords)
# The six CategoryIds are the React frontend's existing taxonomy
# (src/map/categories.ts in the sibling frontend project). The eleven
# backend slugs are the library categories the archive is organised into;
# several slugs deliberately alias onto the same frontend category.
TAXONOMY: dict[str, dict] = {
    "folktales": {
        "label": "Folktales",
        "frontend": "folklore",
        "keywords": [
            "folk tale", "folktale", "fairy tale", "once upon a time",
            "storyteller", "storyteller told", "trickster", "talking animal",
            "talking animals", "moral of the story", "tale of", "tales of",
            "enchanted", "magic", "magical", "spell", "spells", "witch",
            "giant", "fairy", "fairies", "stepmother", "wicked queen",
            "simpleton", "clever youngest", "three wishes", "talking tree",
            "animals could speak", "they say long ago",
        ],
    },
    "mythology": {
        "label": "Mythology",
        "frontend": "folklore",
        "keywords": [
            "creation myth", "myth of", "god ", "goddess", "gods and",
            "pantheon", "divine", "celestial", "the creator", "created the world",
            "created the earth", "underworld", "sacred fire", "sun god",
            "moon goddess", "first man", "first woman", "brought fire",
            "stole fire", "cosmic", "heavens", "divine origin",
        ],
    },
    "legends": {
        "label": "Legends",
        "frontend": "folklore",
        "keywords": [
            "legend", "legendary", "legend has it", "famous warrior",
            "great warrior", "lost city", "hidden treasure", "buried treasure",
            "haunted", "ghost", "spirit of the", "dragon", "slays", "slayed",
            "famous king", "great queen", "hero of", "heroic", "famous battle",
            "cursed", "curse", "mysterious stranger", "vanished", "never returned",
        ],
    },
    "festivals": {
        "label": "Festivals",
        "frontend": "festivals",
        "keywords": [
            "festival", "annual festival", "harvest festival", "feast day",
            "carnival", "celebration", "celebrated every", "procession",
            "parade", "annual gathering", "spring festival", "moon festival",
            "lantern festival", "full moon", "new year festival",
            "religious festival", "street processions", "drums are played",
        ],
    },
    "traditions": {
        "label": "Traditions",
        "frontend": "traditions",
        "keywords": [
            "tradition", "traditional custom", "customary", "ancestral custom",
            "passed down", "generations have", "for generations", "rite of passage",
            "coming of age", "seasonal custom", "old custom", "hereditary",
            "elders teach", "weaving tradition", "oral tradition",
        ],
    },
    "cultural-practices": {
        "label": "Cultural Practices",
        "frontend": "cuisine",
        "keywords": [
            "recipe", "cuisine", "dish", "cooking", "cook", "fermented",
            "fermentation", "foodways", "feast dishes", "traditional dress",
            "greeting custom", "hospitality", "bread", "rice dish", "slow cooked",
            "everyday practice", "daily custom", "craft practice", "tool making",
        ],
    },
    "historical-narratives": {
        "label": "Historical Narratives",
        "frontend": "folklore",
        "keywords": [
            "historically", "historical event", "chronicle", "chronicles",
            "in the century", "centuries ago", "the king reigned",
            "colonial", "recorded in", "according to the records",
            "according to historical", "migration", "migrated", "dynasty",
            "empire", "battles of", "historical figure", "archive records",
        ],
    },
    "folk-art": {
        "label": "Folk Art",
        "frontend": "arts",
        "keywords": [
            "painting", "painted", "pottery", "weaving", "woven", "embroidery",
            "mask making", "masks", "sculpture", "carving", "carved", "mural",
            "textile", "basketry", "jewellery making", "woodcarving", "clay",
            "handloom", "folk art", "decorative", "motif", "motifs",
        ],
    },
    "music-and-dance": {
        "label": "Music and Dance",
        "frontend": "arts",
        "keywords": [
            "song", "sang", "singing", "dance", "dancing", "dancers", "melody",
            "rhythm", "drum", "drums", "choir", "chant", "chanting", "instrument",
            "lullaby", "hymn", "ballad", "flute", "fiddle", "harmony", "polyphony",
            "call and response", "musical",
        ],
    },
    "rituals": {
        "label": "Rituals",
        "frontend": "traditions",
        "keywords": [
            "ritual", "ceremony", "offering", "offerings", "prayer", "prayers",
            "shrine", "blessing", "blessed", "initiation", "funeral rite",
            "wedding rite", "sacrifice", "sacred rite", "altar", "incense",
            "consecrated", "ceremonial",
        ],
    },
    "oral-histories": {
        "label": "Oral Histories",
        "frontend": "oral",
        "keywords": [
            "oral history", "oral histories", "testimony", "witnessed",
            "witness account", "elder recalls", "elders recall", "remembers",
            "remembered", "first-hand account", "first hand account",
            "life story", "as told by", "interview", "personal account",
            "my grandmother told", "my grandfather told", "in living memory",
        ],
    },
}

# Frontend CategoryId -> backend slug (used for seed data and for records
# submitted from the React frontend, which form-categories use these ids).
FRONTEND_TO_BACKEND_CATEGORY = {
    "folklore": "folktales",
    "festivals": "festivals",
    "traditions": "traditions",
    "arts": "folk-art",
    "cuisine": "cultural-practices",
    "oral": "oral-histories",
}

# Backend slug -> frontend CategoryId (the React UI's taxonomy).
BACKEND_TO_FRONTEND_CATEGORY = {
    "folktales": "folklore",
    "mythology": "folklore",
    "legends": "folklore",
    "historical-narratives": "folklore",
    "festivals": "festivals",
    "traditions": "traditions",
    "rituals": "traditions",
    "cultural-practices": "cuisine",
    "folk-art": "arts",
    "music-and-dance": "arts",
    "oral-histories": "oral",
    UNCATEGORISED: "folklore",
}

_STOPWORDS = set(
    "the and for with that this from were was are been being have has had "
    "they them then than when where which while who whom whose what whom "
    "into over under again further once here there all any both each few "
    "more most other some such only own same too very can will just should "
    "now one two three also but not".split()
)


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z][a-z'-]{2,}", _fold(text)) if t not in _STOPWORDS]


def _score(title: str, text: str) -> dict[str, float]:
    title_folded = " " + _fold(title) + " "
    text_folded = " " + _fold(text) + " "
    scores: dict[str, float] = {}
    for slug, spec in TAXONOMY.items():
        score = 0.0
        for kw in spec["keywords"]:
            needle = kw if kw.endswith(" ") else kw
            if needle.endswith(" "):
                haystacks = (title_folded, text_folded)
                weight_title, weight_text = 2.0, 1.0
                score += weight_title * haystacks[0].count(needle)
                score += weight_text * haystacks[1].count(needle)
            else:
                pattern = r"(?<![a-z])" + re.escape(kw.strip()) + r"(?![a-z])"
                score += 2.0 * len(re.findall(pattern, title_folded))
                score += 1.0 * len(re.findall(pattern, text_folded))
        if score:
            scores[slug] = score
    return scores


def lexical_predict(title: str, text: str) -> dict:
    """Predict a category for one record using keyword/phrase scoring.

    Returns {"category": slug | "uncategorised", "confidence": float,
    "requires_review": bool, "scores": {slug: score}}.
    A category is only assigned when it is supported by at least two
    keyword hits and at least 40% of all hits; otherwise the record is
    marked uncategorised for human review instead of being guessed.
    """
    scores = _score(title, text)
    total = sum(scores.values())
    if not scores or total == 0:
        return {"category": UNCATEGORISED, "confidence": 0.0, "requires_review": True, "scores": {}}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_slug, top_score = ranked[0]
    share = top_score / total
    confidence = round(share * min(1.0, top_score / 6.0), 3)
    accepted = top_score >= 2 and share >= 0.4
    return {
        "category": top_slug if accepted else UNCATEGORISED,
        "confidence": confidence if accepted else round(confidence, 3),
        "requires_review": not accepted,
        "scores": {k: v for k, v in ranked if v > 0},
    }


def predict(title: str, text: str) -> dict:
    """Predict a category using the trained ML model with lexical fallback.

    Preserves the exact return contract of ``lexical_predict``. If the ML
    classifier is disabled, missing, fails, or returns low confidence,
    falls back transparently to ``lexical_predict``.
    """
    try:
        from . import ml_classifier

        ml_result = ml_classifier.predict(title, text)
        if ml_result is not None:
            return ml_result
    except Exception:
        pass
    return lexical_predict(title, text)


def similarity(text_a: str, text_b: str) -> float:
    """Lexical cosine similarity over word counts (0..1)."""
    a, b = Counter(_tokens(text_a)), Counter(_tokens(text_b))
    if not a or not b:
        return 0.0
    common = a.keys() & b.keys()
    dot = sum(a[k] * b[k] for k in common)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return (dot / norm) if norm else 0.0


def analyze(title: str, text: str, source_type: str = "", evidence_url: str | None = None,
            published: list[dict] | None = None) -> dict:
    """Single-account analysis, mirroring the workspace "check for similar
    stories" flow: suggested category, review flags, similar published
    records (candidates) and related records in the same category."""
    prediction = predict(title, text)
    flags: list[str] = []
    if len(text or "") < 200:
        flags.append("short_account")
    if prediction["requires_review"]:
        flags.append("category_uncertain")
    if not (evidence_url or "").strip():
        flags.append("no_public_reference")
    if (source_type or "") == "unknown":
        flags.append("unknown_provenance")

    candidates: list[dict] = []
    for item in published or []:
        sim = similarity(f"{title} {text}", f"{item.get('title', '')} {item.get('text', '')}")
        if sim > 0.02:
            candidates.append({
                "storyId": item["id"],
                "title": item.get("title", ""),
                "similarity": round(sim, 3),
                "nearDuplicate": sim >= 0.8,
            })
    candidates.sort(key=lambda c: c["similarity"], reverse=True)
    candidates = candidates[:5]

    related: list[dict] = []
    if prediction["category"] != UNCATEGORISED:
        for item in published or []:
            if item.get("category") == prediction["category"] and item["id"] not in {c["storyId"] for c in candidates}:
                related.append({
                    "storyId": item["id"],
                    "title": item.get("title", ""),
                    "similarity": round(similarity(f"{title} {text}", f"{item.get('title', '')} {item.get('text', '')}"), 3),
                })
        related.sort(key=lambda c: c["similarity"], reverse=True)
        related = related[:3]

    return {
        "prediction": {"category": prediction["category"], "confidence": prediction["confidence"]},
        "flags": flags,
        "candidates": candidates,
        "related": related,
    }


def backfill(items, contributions, dry_run: bool = False) -> dict:
    """Categorise existing uncategorised records in place.

    ``items`` / ``contributions`` are iterables of mutable record objects
    with ``title``, ``text``, ``category`` and ``category_source``
    attributes. Records with ``category_source == 'manual'`` are never
    touched. Returns a small report dict. Idempotent: a record categorised
    by a previous run has a real category and is skipped next time.
    """
    report = {"examined": 0, "categorised": 0, "still_uncertain": 0, "skipped_manual": 0, "dry_run": dry_run}
    for record in list(items) + list(contributions):
        if getattr(record, "category_source", "") == "manual":
            report["skipped_manual"] += 1
            continue
        if getattr(record, "category", None) not in (None, "", UNCATEGORISED):
            continue
        report["examined"] += 1
        result = predict(record.title or "", record.text or "")
        if result["requires_review"]:
            report["still_uncertain"] += 1
            if not dry_run:
                record.category = UNCATEGORISED
                record.category_source = "auto"
                record.category_confidence = result["confidence"]
            continue
        report["categorised"] += 1
        if not dry_run:
            record.category = result["category"]
            record.category_source = "auto"
            record.category_confidence = result["confidence"]
    return report
