# ROOTS — Contributory Cultural Archive

ROOTS is a bilingual-field cultural heritage application: a complete React
frontend (“sketchbook” editorial design, interactive 2D atlas, contributory
library) connected to a FastAPI backend that stores cultural records,
authenticates contributors/stewards/programmers, runs a review workflow,
and **automatically categorises** new cultural records into library
categories.

> Status: integration is complete and both servers run locally. The
> backend in `uploads/` is a reconstruction (see “A note on provenance”
> below) seeded with demo data derived from the frontend's bundled
> dataset — it is **not** the original production archive.

## Features

- **Contributory Library** — cultural records browsed/grouped by category,
  with search, filters, story detail pages and full metadata, all served
  from the backend database; new submissions appear after steward approval.
- **Automatic categorisation** — on submission (when no category is chosen
  manually) the backend classifies the record using an offline-trained
  scikit-learn model (`uploads/backend/ml_classifier.py`) with the existing
  lexical keyword classifier as fallback; manual categories are never
  overwritten. See [ML Category Classifier](#ml-category-classifier) below.
- **Interactive Cultural Atlas** — 2D map (world → country → state →
  district → place) with location pins, category filters, unified search
  and story dossiers.
- **Contribution workflow** — signed-in contributors submit accounts;
  stewards approve/reject/request changes/restrict; approved accounts are
  published into stories with version history; correction/removal request
  tickets; Witness Lens (exclude source groups to see how support changes).
- **Accounts & roles** — cookie-session auth (Argon2 password hashing),
  roles `contributor` / `steward` / `programmer`; public sign-up creates
  contributors only.
- **Programmer console** — database status, user management, SQL backup
  export (sessions excluded), categorisation backfill.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 18 + TypeScript (strict) + Vite 6, React Router 6, Leaflet (2D atlas), custom CSS (no UI framework) |
| Backend | Python 3.13 + FastAPI, SQLAlchemy 2, Pydantic 2, uvicorn, Argon2, scikit-learn + joblib (offline-trained category classifier) |
| Database | SQLite demo (`.runtime/demo.sqlite3`, seeded automatically) by default; `DATABASE_URL` supported for Postgres/Turso-style deployments |
| Tooling | Docker Compose (`uploads/compose.yaml`), esbuild (seed regeneration), Node smoke test |

## Repository structure

```
roots/                  React frontend (Vite app)
  src/
    pages/              Home, Explore, Search, Inventory, StoryEntry,
                        Libraries, Contribute, Corroborate, Auth
    components/         layout, map, library, contribute, corroboration, auth
    services/           API layer: backendClient (central client),
                        auth/contribution/user/folklore/atlas/library/
                        corroboration services, apiClient, apiConfig
    mock/               bundled fallback dataset (also the backend seed source)
    styles/, data/, explore/, inventory/, library/, map/, types/
  public/geo/           Natural Earth boundary GeoJSON (world/country/state)
  public/library-covers/, public/fonts/, public/sketchbook/
  BACKEND_INTEGRATION.md  Full integration + endpoint documentation

uploads/                FastAPI backend (project root for the API service)
  backend/              main.py (API + serves the shell UI), db.py (models),
                        categorise.py, seed.py, security.py, seed_atlas.json,
                        Dockerfile, db.Dockerfile, requirements.lock
  integration/          roots-api.mjs (browser client), world-map.mjs (map)
  assets/               SVGs, fonts, map CSS stub used by the shell UI
  app.js / site.js / workspace.js / sw.js
                        The backend's own static web shell (archive, explore,
                        workspace, programmer pages)
  scripts/atlas.mjs     Regenerates backend/seed_atlas.json from roots/src/mock
  tests/smoke.mjs       API smoke test
  compose.yaml, pyproject.toml, requirements.txt, vercel.json
```

## Prerequisites

- Node.js 18+ and npm (frontend)
- Python 3.13 (backend) — see `uploads/.python-version`

## Quickstart

### 1. Backend (terminal 1)

```bash
cd uploads
pip install -r backend/requirements.lock   # core runtime subset
# optional full original requirements (incl. ML extras): pip install -r requirements.txt

# create a steward and a programmer account (operator CLI; choose your own passwords)
python -m backend.seed make-user --name "Your Name" --email you@example.com --password "change-me-please" --role steward
python -m backend.seed make-user --name "Operator"  --email ops@example.com --password "change-me-too-please" --role programmer

python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

First start creates `.runtime/demo.sqlite3` and seeds it (41 stories /
37 places) from `backend/seed_atlas.json`. Verify with:

```bash
node tests/smoke.mjs http://127.0.0.1:8000
```

Interactive API docs: http://127.0.0.1:8000/docs

### 2. Frontend (terminal 2)

```bash
cd roots
cp .env.example .env.local    # then edit: see Configuration below
npm install
npm run dev                   # http://localhost:5173
```

Without `VITE_API_BASE_URL` the frontend runs standalone on its bundled
dataset and reports auth/contribution features as unavailable — set the
variable (below) to connect it to the backend.

## Configuration

Copy the examples and fill in locally — **never commit filled-in `.env`
files** (they are git-ignored).

`roots/.env.local` (frontend):

| Variable | Value |
|---|---|
| `VITE_API_BASE_URL` | Backend base URL, e.g. `http://127.0.0.1:8000` |

`uploads/.env` (backend):

| Variable | Value |
|---|---|
| `DATABASE_URL` | Empty = demo SQLite; or a SQLAlchemy URL (Postgres/Turso) |
| `ROOTS_ORIGINS` | Comma-separated browser origins allowed with credentials (5173 dev origins included by default) |
| `ROOTS_SECURE_COOKIE` | `1` when served over HTTPS |
| `ROOTS_DEMO` | `1` demo dataset mode (default), `0` otherwise |

See the root `.env.example` for a combined quick reference. Authentication
uses the backend's session cookie — the frontend stores no tokens or secrets.

## Deployment

Import the GitHub repository into Vercel with the repository root as
the project root. The root `vercel.json` builds the React frontend and
the FastAPI backend as separate services. Requests to `/api/` stay on the
frontend origin so session cookies work without cross-origin settings.

Set `VITE_API_BASE_URL=/` for the frontend build. Set `TURSO_DATABASE_URL`
and `TURSO_AUTH_TOKEN` as server-side environment variables for the production
deployment. Use a separate database if you enable the API on preview
deployments. The backend checks the Turso schema before creating missing tables.
The original archive schema requires its original backend or a data migration.
For an empty database, import archive records and provision privileged accounts
separately. Verify the deployment with `/api/health` and `/api/items?limit=3`.

For a demo of the bundled archive, set the Vercel root directory to `roots/`
and leave `VITE_API_BASE_URL` unset.

For separate hosts, run `uvicorn backend.main:app` from `uploads/` and
serve the Vite build from `roots/dist/`. Set `VITE_API_BASE_URL` at build
time and allow the frontend origin in the backend's `ROOTS_ORIGINS`.

## Scripts

| Command | Where | Purpose |
|---|---|---|
| `npm run dev` / `npm run build` | `roots/` | Frontend dev server / production build |
| `npx tsc --noEmit` | `roots/` | Frontend typecheck |
| `python -m uvicorn backend.main:app --port 8000` | `uploads/` | Backend server |
| `python -m backend.seed make-user …` | `uploads/` | Create steward/programmer/contributor accounts |
| `node tests/smoke.mjs` | `uploads/` | Backend smoke checks |
| `node scripts/atlas.mjs` | `uploads/` | Regenerate seed data from the frontend dataset |

## A note on provenance

The backend under `uploads/` was reconstructed from the surviving shell
frontend and configs after the original Python package was found missing
from the source bundle; the demo database is seeded from the frontend's
bundled records and is labelled `demo` by `/api/health`. Details, endpoint
inventory and mapping tables: `roots/BACKEND_INTEGRATION.md`.

## ML Category Classifier

Automatic cultural category assignment (`categorise.predict`) is enhanced with
a lightweight, CPU-only, offline-trained scikit-learn classifier while keeping
the existing lexical keyword classifier as fallback. No external LLM APIs,
API keys, or online training during requests are used.

- **Architecture:** `FeatureUnion` of word TF-IDF `(1, 2)` and `char_wb`
  TF-IDF `(3, 5)` (with Unicode accent folding and sublinear TF) into balanced
  `LogisticRegression(alpha=0.5, class_weight="balanced")`, serialized with
  `joblib` (`uploads/backend/models/category_classifier.joblib`, 607 KB).
- **Training data:** 291 real bundled archive records only (250 from
  `library_entries.json` + 41 from `seed_atlas.json`, zero synthetic data,
  zero database writes), split 80/20 stratified (`232` train / `59` held-out
  test) before fitting vectorizers or running 5-fold stratified CV.
- **Inference & fallback (`uploads/backend/ml_classifier.py`):** Applies NFKC
  Unicode normalization, title ×2 weighting, minimum 2-word check on raw input,
  and a zero-vocabulary guard for unseen scripts/languages. Manual category
  selections (`category_source == "manual"`) are never overridden. If
  `ROOTS_ML_CLASSIFIER=0`, the model file is missing/corrupt, inference raises,
  or top probability is below the CV-calibrated threshold (`0.40`),
  `categorise.predict` falls back transparently to `categorise.lexical_predict`.
  Text-similarity and duplicate detection remain strictly lexical.

### Evaluation (held-out real archive test set, `n=59`, zero leakage)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Majority baseline (`folktales`) | `0.5763` | `0.1045` | — |
| Lexical classifier baseline (`38/59` `uncategorised`) | `0.1525` | `0.2648` | — |
| Selected ML standalone (`lr_hybrid_balanced_a0.5`) | **`0.8475`** | **`0.6881`** | **`0.8412`** |
| Combined ML (`threshold=0.40`) + lexical fallback (`35` ML / `24` fallback / `17` `uncategorised`) | `0.5932` | `0.4474` | — |

Per-category held-out F1 (ML standalone): `cultural-practices` `1.00` (n=3),
`folktales` `0.92` (n=34), `traditions` `0.83` (n=6), `festivals` `0.80` (n=6),
`oral-histories` `0.67` (n=4), `folk-art` `0.60` (n=5),
`historical-narratives` `0.00` (n=1). Full confusion matrix and CV model
comparison: `uploads/backend/models/model_metadata.json`.

### Known limitations

- **Class imbalance & zero-shot slugs:** Only 7 of 11 backend taxonomy slugs
  have labelled archive records (`folktales` 167, `festivals` 31, `traditions`
  29, `folk-art` 23, `oral-histories` 20, `cultural-practices` 13,
  `historical-narratives` 8). `mythology`, `legends`, `music-and-dance`, and
  `rituals` have `0` examples (because the bundled Library edition maps myths,
  legends, rituals, and folk music into the 7 active slugs).
- **Multilingual scope:** Training records are written in English (covering
  global cultures). Non-Latin unseen scripts (e.g., Devanagari, Japanese,
  Arabic) trigger the zero-vocabulary/low-confidence fallback rather than
  guessing. Multilingual accuracy is not claimed.
- **Small test set:** With `n=59` held-out examples (`historical-narratives`
  has only 1 test item), minority-class F1 scores carry high variance.

### Reproducible training & rollback

```bash
cd uploads
python -m ml.train_classifier      # retrains & writes joblib + metadata
python -m pytest tests/test_ml_classifier.py -v
```

To disable ML classification without code changes, set `ROOTS_ML_CLASSIFIER=0`
(or remove `uploads/backend/models/category_classifier.joblib`); the backend
automatically uses `categorise.lexical_predict`.

## Limitations

- Demo seed data (41 records) is not the original archive contents.
- Similarity analysis is lexical (keyword overlap); the `minilm` encoder
  from the original design is not rebuilt.
- Contribution file attachments and multi-account AI comparison are not
  supported by the backend API (the UI reports this honestly).
- Postgres/Turso profiles and Docker builds are provided but were verified
  only for the local SQLite demo profile.
