# hiring-bazaar-api

Backend and ML service of the **AI Recruitment Intelligence Platform**
(Hiring Bazaar AI). FastAPI + the intelligence layer:

- **Resume parser:** pdfplumber, section segmentation, hybrid skill extraction
  (vocabulary patterns with ambiguity rules + all-MiniLM-L6-v2 semantic
  matching), projects/internships (spaCy NER for companies), CP ratings.
- **Two-stage matching:** bi-encoder retrieval over 384-dim pgvector HNSW
  embeddings → cross-encoder rerank (ms-marco-MiniLM-L-6-v2) → hard
  constraints (CGPA, branch, backlogs, college) applied after ranking.
- **Placement readiness:** three XGBoost sub-models (shortlisting, technical
  round, offer) with monotone constraints, explained per candidate with SHAP
  TreeExplainer; overall score = geometric mean of the stage probabilities.

The frontend is a separate service and repo: `hiring-bazaar-web` (Next.js).

## Run locally

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # or create .env (see below)
python tests/test_synthetic_data_manual.py      # synthetic training data
python app/ml/train_shortlisting_model.py
python app/ml/train_technical_model.py
python app/ml/train_offer_model.py
uvicorn app.main:app --reload                   # http://127.0.0.1:8000/docs
```

`.env`:

| Variable | Notes |
|---|---|
| `SUPABASE_URL` | project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | **secret**; backend only, bypasses RLS |
| `SUPABASE_ANON_KEY` | public key |
| `CORS_ALLOWED_ORIGINS` | comma-separated URLs (a JSON list also works), default `http://localhost:3000` |
| `ENVIRONMENT` | `production` hides `/docs` and internal error details |
| `WARM_UP_MODELS` | `true` (default) loads all models at startup in the background |

Database setup: the Section 7 schema, then
`supabase/migrations/20261121_auth_roles_and_rls.sql` (signup trigger, RLS,
anon lock-down) in the Supabase SQL editor.

## Tests

| Script | What it checks |
|---|---|
| `tests/test_api_endpoints_manual.py` | auth (real ES256 tokens) and core endpoints, in memory |
| `tests/test_pipeline_endpoints_manual.py` | JD feed, shortlist, stages, TPO analytics/pipeline |
| `tests/test_profile_endpoint_manual.py` | profile save → re-embed → readiness |
| `tests/test_readiness_manual.py` | SHAP invariants on contrasting profiles |
| `tests/test_api_live_manual.py` | the same flows against the live Supabase project |
| `app/ml/evaluate_matching.py` | offline matching evaluation (NDCG, bootstrap CIs) |
| `tests/eval_skill_extraction.py` | parser precision/recall against hand labels |

## Deploy (Railway)

The `Dockerfile` bakes everything in at build time: CPU-only PyTorch, the
spaCy model, the transformer weights, and the three readiness models
(trained from the seeded synthetic data, deterministic). `railway.json`
points Railway at it and health-checks `/health`.

1. Railway → New Project → Deploy from GitHub repo → `hiring-bazaar-api`.
2. Variables: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_ANON_KEY`,
   `ENVIRONMENT=production`,
   `CORS_ALLOWED_ORIGINS=https://<your-vercel-domain>` (comma-separate several).
3. Settings → Networking → Generate Domain. Use it as the frontend's
   `NEXT_PUBLIC_API_URL`.
4. Memory: the models need about 1.5–2 GB RAM; the service runs one worker.

Then deploy `hiring-bazaar-web` on Vercel (see its README) and add the
Vercel domain to Supabase → Authentication → URL Configuration (Site URL
and `https://<vercel-domain>/auth/callback` as a redirect URL).

## Staff accounts

Only candidates self-register. Invite TPOs and recruiters:

```powershell
python scripts/create_staff_user.py --email tpo@college.edu --role tpo --college "IIT Roorkee"
python scripts/create_staff_user.py --email hr@company.com --role recruiter --company "Acme" --company-tier 2
```
