# Zavo — backend (FastAPI)

Separate git repo from the Next.js frontend, which sits one level up (or
alongside, depending on how the repos were cloned). Deployed on **Render**,
auto-deploying `main`.

Entrypoint `main.py`. Supabase (Postgres, service-role key) as datastore,
Qdrant for vectors, OpenAI (`gpt-4o-mini`, `text-embedding-3-small`).
APScheduler runs hourly appointment reminders and a 2-minute sweep that
releases expired payment holds.

## Before calling any backend work done
```
venv/Scripts/python.exe -c "import main"
```
It must print a route count. **This is the acceptance test, not a nicety.**

There is no CI, and `main.py` imports every module at module scope, so one bad
import fails the whole deploy — Render keeps serving the last good build while
every later commit silently never goes live. This has already cost two days and
two sets of security fixes that were never actually running. `py_compile` and
`pyflakes` both pass on a module that raises ImportError at import time.

Run the tests too: `venv/Scripts/python.exe -m unittest discover -s tests`.

## Authorization
`require_project_access(user_id, project_id, tab=None, min_role=None)` in
`auth.py` is the real gate. Roles: owner(3) > admin(2) > agent(1).
- `tab` enforces the per-member permission grid.
- `min_role="admin"` gates destructive/config operations.
- `_ALWAYS_ALLOWED_TABS = {leads, conversations}`; `_OWNER_ADMIN_ONLY_TABS = {team}`.

Before this existed, `permissions` was never read anywhere and tab access was
frontend decoration — an agent could curl any endpoint an owner could. When
adding an endpoint, decide the `tab` **and** whether it needs `min_role`.

## Config gotchas that fail silently
- **`FRONTEND_URL`** (`config.py`) must be `https://askzavo.com` on Render (it now
  also defaults to that, but set it explicitly). The backend itself is served as
  `https://api.askzavo.com` (Render custom domain; the old
  `ragby-backend.onrender.com` host still works for embeds/webhooks set up
  earlier). `FRONTEND_URL`
  builds every customer-facing link the bot sends on WhatsApp — booking, shop,
  event registration — plus the CORS allowlist and the Google OAuth popup origin
  check. Unset means stale links go to real customers with no error.
- **Resend quota**: an exhausted SMTP quota looks exactly like success (see the
  comment in the frontend's `api/auth/reset/request/route.js`). If mail stops
  arriving, check Resend usage before debugging code.

## Indexing runs elsewhere
Indexing (docs, sheets, Excel, websites) goes: `jobs.py` → Google Cloud Tasks
queue `indexing` → Cloud Run service `zavo-indexer` (GCP project `askzavo-prod`,
asia-south1, 2GB). Render's 512MB instance OOM'd on Playwright crawls and large
sheets, hence the split. Playwright exists only in the worker image.

**Changes to `sources/*`, `ingest.py`, `job_runner.py` or `vector_sync.py` must be
deployed to BOTH Render (git push) and the worker:**
```
gcloud run deploy zavo-indexer --source . --region asia-south1 --memory 2Gi \
  --cpu 1 --concurrency 1 --max-instances 10 --timeout 1800 \
  --allow-unauthenticated --env-vars-file worker.env.yaml --project askzavo-prod
```
`worker.env.yaml` is git-ignored and holds secrets — never commit it.

## Hard rules
- **Never run Supabase queries directly**, even reads. Write the SQL and hand it
  to the user to run in the Supabase SQL editor.
- Migrations live in the **frontend** repo under `supabase/migrations/`, and the
  user applies them manually. When a change needs one, say so explicitly and
  state whether it must run before or after the backend deploy.
