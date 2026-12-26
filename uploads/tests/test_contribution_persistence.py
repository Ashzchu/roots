"""End-to-end contribution persistence, auth lifecycle, and deduplication tests.

Run from uploads/ with: python -m pytest tests/test_contribution_persistence.py
"""
from __future__ import annotations

import importlib
from contextlib import closing
import sqlite3

from fastapi.testclient import TestClient

from backend import db, main


def _make_app_client(monkeypatch, db_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("ROOTS_DEMO", "1")
    monkeypatch.setenv("ROOTS_SECURE_COOKIE", "0")
    db._engine = None
    db._Session = None
    importlib.reload(main)
    db.init_db()
    return TestClient(main.app)


def _valid_payload(
    title: str,
    text: str,
    *,
    category: str = "folktales",
    location: dict | None = None,
    source_label: str = "Told directly by my grandmother during harvest in our village courtyard, 2024.",
    account_basis: str = "generational",
    source_type: str = "oral",
    client_request_id: str | None = None,
    attribution: str | None = "Test Storyteller",
):
    payload = {
        "location": location
        or {
            "name": "Jaipur",
            "district": "Jaipur",
            "state": "Rajasthan",
            "country": "India",
        },
        "title": title,
        "text": text,
        "category": category,
        "language": "en",
        "sourceType": source_type,
        "accountBasis": account_basis,
        "sourceLabel": source_label,
        "attribution": attribution,
        "attributionConsent": bool(attribution),
        "visibility": "public",
        "sensitive": False,
        "consent": True,
    }
    if client_request_id:
        payload["clientRequestId"] = client_request_id
    return payload


def _count_rows(db_path, table: str) -> int:
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_full_contribution_lifecycle_and_restart_persistence(tmp_path, monkeypatch):
    db_path = tmp_path / "persistence.sqlite3"
    client = _make_app_client(monkeypatch, db_path)

    # Unauthenticated submission must fail cleanly and write nothing.
    story_text = (
        "When the monsoon clouds gather above the sandstone stepwell, elders recite the water "
        "riddle that names every cistern from top ledge to deepest spring so younger builders "
        "remember how the channel breathes through dry summers."
    )
    unauth = client.post(
        "/api/contributions",
        json=_valid_payload("The Stepwell Riddle", story_text, client_request_id="req-unauth-0001"),
    )
    assert unauth.status_code == 401
    assert _count_rows(db_path, "contributions") == 0

    # Sign up User A.
    u_a = client.post(
        "/api/auth/signup",
        json={"name": "Asha Rao", "email": "asha@example.org", "password": "strong-password-123"},
    )
    assert u_a.status_code == 200
    user_a_id = u_a.json()["id"]

    # 1. Submit valid contribution -> persisted & published atomically.
    first_payload = _valid_payload(
        "The Stepwell Riddle",
        story_text,
        category="folktales",
        client_request_id="req-asha-0001",
    )
    res1 = client.post("/api/contributions", json=first_payload)
    assert res1.status_code == 201
    body1 = res1.json()
    assert body1["status"] == "approved"
    assert body1["storyId"]
    assert body1["location"]["country"] == "India"
    cid1 = body1["id"]
    sid1 = body1["storyId"]

    # Verify raw database rows directly (not just API response).
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT author_id, status, category, story_id, attribution FROM contributions WHERE id=?",
            (cid1,),
        ).fetchone()
        assert row == (user_a_id, "approved", "folktales", sid1, "Test Storyteller")
        item_row = conn.execute(
            "SELECT title, category FROM items WHERE id=?", (sid1,)
        ).fetchone()
        assert item_row == ("The Stepwell Riddle", "folktales")
        assert conn.execute(
            "SELECT count(*) FROM submission_keys WHERE contribution_id=?", (cid1,)
        ).fetchone()[0] == 1

    # 2. Duplicate prevention: same clientRequestId -> HTTP 200, duplicate=True, zero extra rows.
    dup1 = client.post("/api/contributions", json=first_payload)
    assert dup1.status_code == 200
    assert dup1.json()["duplicate"] is True
    assert dup1.json()["id"] == cid1
    assert _count_rows(db_path, "contributions") == 1
    assert _count_rows(db_path, "items") == 1

    # 3. Duplicate prevention across refresh/re-login (new clientRequestId, identical content).
    dup2 = client.post(
        "/api/contributions",
        json=_valid_payload(
            "The Stepwell Riddle",
            story_text,
            category="folktales",
            client_request_id="req-asha-retry-0002",
        ),
    )
    assert dup2.status_code == 200
    assert dup2.json()["duplicate"] is True
    assert dup2.json()["id"] == cid1
    assert _count_rows(db_path, "contributions") == 1

    # 4. Multiple contributions by the same user across categories.
    cuisine_text = (
        "During winter harvests in Kochi, cooks simmer red rice in earthen vessels alongside "
        "crushed peppercorn, curry leaves, and fresh grated coconut before serving neighbors "
        "on warm banana leaves across the courtyard at dusk."
    )
    res2 = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Harbour Harvest Rice",
            cuisine_text,
            category="cultural-practices",
            location={"name": "Kochi", "district": "Ernakulam", "state": "Kerala", "country": "India"},
            client_request_id="req-asha-0003",
        ),
    )
    assert res2.status_code == 201
    assert res2.json()["category"] == "cultural-practices"

    # 5. Logout clears only session cookie/row; DB records remain intact.
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/me").status_code == 401
    assert _count_rows(db_path, "sessions") == 0
    assert _count_rows(db_path, "contributions") == 2

    # 6. Log in as a DIFFERENT user -> cannot see User A's private /mine list, can contribute independently.
    u_b = client.post(
        "/api/auth/signup",
        json={"name": "Bikram Sen", "email": "bikram@example.org", "password": "another-password-456"},
    )
    assert u_b.status_code == 200
    assert client.get("/api/contributions/mine").json()["total"] == 0
    assert client.get(f"/api/contributions/{cid1}").status_code == 404

    res_b = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Canal Boat Lanterns",
            (
                "At the close of autumn, wooden canal boats carry woven paper lanterns past "
                "the stone bridge while rowers sing slow call-and-response verses remembered "
                "from their elders along the quiet riverbanks."
            ),
            category="festivals",
            client_request_id="req-bikram-0001",
        ),
    )
    assert res_b.status_code == 201
    assert res_b.json()["status"] == "approved"
    assert client.get("/api/contributions/mine").json()["total"] == 1
    assert client.post("/api/auth/logout").status_code == 200

    # 7. Simulate full server restart with fresh engine + fresh session factory.
    client_restarted = _make_app_client(monkeypatch, db_path)
    login_a = client_restarted.post(
        "/api/auth/login",
        json={"email": "asha@example.org", "password": "strong-password-123"},
    )
    assert login_a.status_code == 200
    mine = client_restarted.get("/api/contributions/mine").json()
    assert mine["total"] == 2
    assert {item["title"] for item in mine["items"]} == {"The Stepwell Riddle", "Harbour Harvest Rice"}
    assert all(item["location"] is not None for item in mine["items"])
    assert all(item["storyId"] is not None for item in mine["items"])

    # Fast detail read with analysis=false works cleanly.
    detail = client_restarted.get(f"/api/contributions/{cid1}?analysis=false")
    assert detail.status_code == 200
    assert "candidates" not in detail.json()

    # Re-submitting after logout + restart still returns existing record without duplicating.
    relogin_dup = client_restarted.post("/api/contributions", json=first_payload)
    assert relogin_dup.status_code == 200
    assert relogin_dup.json()["duplicate"] is True
    assert relogin_dup.json()["id"] == cid1

    # Public archive/items endpoint returns all 3 newly published contributions cleanly.
    pub_items = client_restarted.get("/api/items?libraryOnly=false&limit=100").json()
    assert pub_items["total"] == 3
    assert {i["category"] for i in pub_items["items"]} == {
        "folktales",
        "cultural-practices",
        "festivals",
    }

    # 8. Short source / community basis without HTTPS URL is now accepted & published immediately.
    draft_text = (
        "Each spring the weavers gather beneath the banyan tree to compare natural indigo "
        "vats, test water alkalinity with ashes, and teach apprentices the knot patterns "
        "that mark each family loom across the hillside."
    )
    direct_pub = client_restarted.post(
        "/api/contributions",
        json=_valid_payload(
            "Heinzelmannchen Short Source Check",
            draft_text,
            category="folktales",
            source_label="Short note",
            account_basis="community",
            client_request_id="req-asha-direct-0001",
        ),
    )
    assert direct_pub.status_code == 201
    assert direct_pub.json()["status"] == "approved"

    # Sensitive contribution still holds as request_changes and can be revised cleanly via PATCH.
    sensitive_payload = _valid_payload(
        "Banyan Indigo Gatherings",
        draft_text,
        category="folk-art",
        source_label="Short note",
        client_request_id="req-asha-rev-0001",
    )
    sensitive_payload["sensitive"] = True
    needs_changes = client_restarted.post("/api/contributions", json=sensitive_payload)
    assert needs_changes.status_code == 201
    nc = needs_changes.json()
    assert nc["status"] == "request_changes"
    old_id = nc["id"]
    assert nc["location"]["country"] == "India"

    revised_payload = _valid_payload(
        "Banyan Indigo Gatherings",
        draft_text,
        category="folk-art",
        source_label="Shared personally by master weaver Mohanlal during my visit to Jaipur workshop in March 2025.",
        client_request_id="req-asha-rev-0002",
    )
    revised = client_restarted.patch(f"/api/contributions/{old_id}", json=revised_payload)
    assert revised.status_code == 200
    assert revised.json()["status"] == "approved"
    new_id = revised.json()["id"]
    assert new_id != old_id

    # Retrying the same PATCH is idempotent.
    revised_retry = client_restarted.patch(f"/api/contributions/{old_id}", json=revised_payload)
    assert revised_retry.status_code == 200
    assert revised_retry.json()["duplicate"] is True
    assert revised_retry.json()["id"] == new_id

    # Old row is withdrawn; only 1 active approved row exists for the revised contribution.
    with closing(sqlite3.connect(db_path)) as conn:
        old_status = conn.execute("SELECT status FROM contributions WHERE id=?", (old_id,)).fetchone()[0]
        assert old_status == "withdrawn"
        active_cnt = conn.execute(
            "SELECT count(*) FROM contributions WHERE title='Banyan Indigo Gatherings' AND status='approved'"
        ).fetchone()[0]
        assert active_cnt == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchone() is None


def test_auto_category_and_library_coexistence(tmp_path, monkeypatch):
    from backend import library_entries
    db_path = tmp_path / "coexist.sqlite3"
    client = _make_app_client(monkeypatch, db_path)
    library_entries.publish.cache_clear()

    # Load unified catalogue (publishes 250 editorial Library entries once).
    initial = client.get("/api/items?limit=100").json()
    assert initial["total"] == 250

    signup = client.post(
        "/api/auth/signup",
        json={"name": "Meera Das", "email": "meera@example.org", "password": "strong-password-789"},
    )
    assert signup.status_code == 200

    # Submit with category omitted -> automatic categorisation assigns 'festivals'.
    res = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Lantern Harvest Festival",
            (
                "Every autumn our annual harvest festival begins with a street procession where "
                "drums are played through the courtyard and painted lanterns guide families to "
                "the riverfront celebration until midnight."
            ),
            category=None,
            client_request_id="req-meera-auto-0001",
        ),
    )
    assert res.status_code == 201
    created = res.json()
    assert created["status"] == "approved"
    assert created["category"] == "festivals"
    assert created["categorySource"] == "auto"

    # Existing 250 editorial entries remain untouched; new entry joins them cleanly.
    after_all = client.get("/api/items?limit=100").json()
    assert after_all["total"] == 251
    after_lib = client.get("/api/items?libraryOnly=true&limit=100").json()
    assert after_lib["total"] == 250
    after_community = client.get("/api/items?libraryOnly=false&limit=100").json()
    assert after_community["total"] == 1
    assert after_community["items"][0]["id"] == created["storyId"]

    # Direct single-item lookup works for the new community UUID.
    single = client.get(f"/api/items/{created['storyId']}")
    assert single.status_code == 200
    assert single.json()["title"] == "Lantern Harvest Festival"
    assert single.json()["accounts"][0]["attribution"] == "Test Storyteller"

    # Library randomised 6-per-shelf API stays intact.
    shelves = client.get("/api/library/shelves")
    assert shelves.status_code == 200
    for shelf in shelves.json()["shelves"]:
        assert len(shelf["items"]) == min(6, shelf["total"])


def test_withdraw_unpublishes_and_security_guards(tmp_path, monkeypatch):
    db_path = tmp_path / "guards.sqlite3"
    client = _make_app_client(monkeypatch, db_path)
    main._RATE_BUCKETS.clear()

    signup = client.post(
        "/api/auth/signup",
        json={"name": "Priya Nair", "email": "priya@example.org", "password": "strong-password-999"},
    )
    assert signup.status_code == 200

    story_text = (
        "Along the backwater embankment, boatmakers carve seasonal timber hulls by hand "
        "and chant old rhythm verses that help each apprentice align ribs without iron nails."
    )
    created = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Backwater Timber Verses",
            story_text,
            category="oral-histories",
            client_request_id="req-priya-withdraw-1",
        ),
    )
    assert created.status_code == 201
    cid = created.json()["id"]
    sid = created.json()["storyId"]
    assert created.json()["status"] == "approved"

    # LIKE wildcard escaping: '%%%' must not match arbitrary stories.
    wild = client.get("/api/items?libraryOnly=false&q=%25%25%25")
    assert wild.status_code == 200
    assert wild.json()["total"] == 0

    # Withdrawing an approved contribution unpublishes its public account & clears excerpt.
    wd = client.post(f"/api/contributions/{cid}/withdraw")
    assert wd.status_code == 200
    item_after = client.get(f"/api/items/{sid}").json()
    assert item_after["accounts"] == []
    assert item_after["excerpt"] == ""
    versions = client.get(f"/api/items/{sid}/versions").json()
    assert len(versions) == 2

    # Attempting to PATCH a withdrawn contribution must fail with 409.
    resurrect = client.patch(
        f"/api/contributions/{cid}",
        json=_valid_payload(
            "Backwater Timber Verses",
            story_text,
            category="oral-histories",
            client_request_id="req-priya-resurrect-1",
        ),
    )
    assert resurrect.status_code == 409

    # _sql_dump works cleanly with managed connection context and omits sessions.
    sql_dump = main._sql_dump()
    assert "CREATE TABLE" in sql_dump
    assert "INSERT INTO sessions" not in sql_dump
    assert 'INSERT INTO "sessions"' not in sql_dump

    # Rate limiting triggers 429 cleanly after threshold.
    main._RATE_BUCKETS.clear()
    statuses = [
        client.post(
            "/api/auth/login",
            json={"email": "nobody@example.org", "password": "wrong-password-123"},
        ).status_code
        for _ in range(31)
    ]
    assert statuses[-1] == 429


def test_filter_consistency_and_submission_contract(tmp_path, monkeypatch):
    db_path = tmp_path / "filters.sqlite3"
    client = _make_app_client(monkeypatch, db_path)
    main._RATE_BUCKETS.clear()

    signup = client.post(
        "/api/auth/signup",
        json={"name": "Rohan Verma", "email": "rohan@example.org", "password": "strong-password-321"},
    )
    assert signup.status_code == 200

    res = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Riverbank Folktale of Dawn",
            (
                "Long before the stone bridge crossed the river, boatmen recited a folktale about "
                "a talking crane that guided lost rafts safely to the willow bank each misty dawn."
            ),
            category="folktales",
            client_request_id="req-rohan-contract-1",
        ),
    )
    assert res.status_code == 201
    data = res.json()
    # Explicit contract fields required by roots/src/services/contributionService.ts
    assert isinstance(data["id"], str) and data["id"]
    assert isinstance(data["status"], str) and data["status"] == "approved"
    assert isinstance(data["storyId"], str) and data["storyId"]
    assert isinstance(data["createdAt"], str) and data["createdAt"]
    assert isinstance(data["updatedAt"], str) and data["updatedAt"]
    assert isinstance(data["reviews"], list) and len(data["reviews"]) >= 1

    # Duplicate response carries duplicate=True and same id/status/storyId
    dup = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Riverbank Folktale of Dawn",
            (
                "Long before the stone bridge crossed the river, boatmen recited a folktale about "
                "a talking crane that guided lost rafts safely to the willow bank each misty dawn."
            ),
            category="folktales",
            client_request_id="req-rohan-contract-1",
        ),
    )
    assert dup.status_code == 200
    assert dup.json()["duplicate"] is True
    assert dup.json()["id"] == data["id"]
    assert dup.json()["status"] == "approved"

    # Country filtering: case-insensitive + whitespace-trimmed
    for q_country in ("india", "India", "INDIA", "  india  "):
        r = client.get("/api/items", params={"libraryOnly": "false", "country": q_country})
        assert r.status_code == 200, q_country
        assert r.json()["total"] == 1, q_country

    # Unknown country returns 200 / 0 items (archive gap)
    gap = client.get("/api/items", params={"libraryOnly": "false", "country": "NoSuchLand"})
    assert gap.status_code == 200 and gap.json()["total"] == 0

    # Category aliases: folklore / Folklore / folktales all match
    for q_cat in ("folklore", "Folklore", "FOLKLORE", "folktales"):
        r = client.get("/api/items", params={"libraryOnly": "false", "category": q_cat})
        assert r.status_code == 200, q_cat
        assert r.json()["total"] == 1, q_cat

    # Unsupported category returns HTTP 422
    bad_cat = client.get("/api/items", params={"libraryOnly": "false", "category": "invalidcat"})
    assert bad_cat.status_code == 422

    # Combined filters + pagination + /mine single-page total optimization
    combined = client.get(
        "/api/items",
        params={"libraryOnly": "false", "country": "india", "category": "folklore", "limit": 10, "offset": 0},
    )
    assert combined.status_code == 200 and combined.json()["total"] == 1
    mine = client.get("/api/contributions/mine")
    assert mine.status_code == 200 and mine.json()["total"] == 1

    # Issue #18: frontend 'traditions' alias includes both 'traditions' and 'rituals'
    # while canonical 'rituals' still returns only 'rituals'.
    trad = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Village Lamp Tradition",
            (
                "Each evening families hang brass oil lamps along the stone veranda steps and "
                "sing a short blessing handed down through four generations in our hill town."
            ),
            category="traditions",
            client_request_id="req-rohan-trad-1",
        ),
    )
    rit = client.post(
        "/api/contributions",
        json=_valid_payload(
            "Solstice River Ritual",
            (
                "At first light during the winter solstice, elders gather reeds by the riverbank "
                "and release woven floats with turmeric and rice before the morning bell rings."
            ),
            category="rituals",
            client_request_id="req-rohan-rit-1",
        ),
    )
    assert trad.status_code == 201 and rit.status_code == 201
    assert client.get("/api/items", params={"libraryOnly": "false", "category": "traditions"}).json()["total"] == 2
    assert client.get("/api/items", params={"libraryOnly": "false", "category": "Traditions"}).json()["total"] == 2
    assert client.get("/api/items", params={"libraryOnly": "false", "category": "rituals"}).json()["total"] == 1
    assert client.get("/api/items", params={"libraryOnly": "false", "category": "rituals"}).json()["items"][0]["category"] == "rituals"



