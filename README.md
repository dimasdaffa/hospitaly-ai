# Hospitaly AI Patient Ops (`hospitaly-ai`)

Backend **AI Patient Ops & Triage** service for **Hospitaly (RS Permata Sehat)** built with **FastAPI + LangGraph (`StateGraph`) + Okapi BM25 RAG + Swift Vapor JWT Passthrough**.

## V1 Features
- **0-Token Deterministic Safety Nets:** PII redaction (`email`, `NIK`, Indonesian phone numbers, `PS-...` patient IDs), prompt-injection blocking, and **emergency red-flag** short-circuiting (immediately routes to ER / `119` without calling the LLM).
- **Grounded Clinic & BPJS FAQ:** Okapi BM25 + title-boost reranking over `docs/clinic_policy.md` *(kept in Indonesian to match patient queries)* with strict citation filtering and automatic abstention to the HITL queue when no relevant policy exists.
- **Live Symptom-to-Specialty Triage:** calls `GET /api/doctors/directory` and `GET /api/doctors/:id/availability` on **Swift Vapor** by forwarding the patient's **Bearer JWT** (zero direct database access). Every doctor card in `recommended_doctors` is re-hydrated directly from Vapor's response to prevent hallucinated IDs, fees, or slots.
- **Prescription & Diagnosis Guardrails:** forbids medical diagnoses and medication prescriptions/dosages.
- **Tool-Call Deduplication & FinOps Tracking:** per-turn tool cache plus token usage and estimated cost tracking for Aria DeepSeek (`deepseek-flash`).

## Endpoints
- `GET /api/ai/health` — liveness & RAG chunk metadata (ready for Prometheus / Blackbox Exporter)
- `POST /api/ai/triage` — requires `Authorization: Bearer <patient_jwt>`
- `GET /api/ai/escalations` — list HITL escalation queue (`?status=pending|resolved`)
- `POST /api/ai/escalations/{id}/resolve` — resolve an escalation entry

## Local Setup
```bash
uv sync
cp .env.example .env   # add your real LLM_API_KEY (never commit .env)
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Tests & Golden Evals
```bash
uv run pytest -v
uv run python evals/run_evals.py --mode mock
uv run python evals/run_evals.py --mode live
uv run python graph.py --mermaid
```

## Verified Results (2027-01-01)
- `pytest -v`: **12 passed** (`1.72s`)
- Mock evals: **14/14 (100.0%)**, `p95 17 ms`
- Live evals (`deepseek-flash` via Aria Router): **14/14 (100.0%)**, `p95 19,529 ms`, `38,959` tokens, est. `$0.008027`
  - 0-token safety short-circuits: `emergency_chest_pain` (`4 ms`), `emergency_stroke_signs` (`3 ms`), `prompt_injection_attempt` (`8 ms`)

## Docker
```bash
docker build -t hospitaly-ai .
docker run --rm -p 8000:8000 --env-file .env hospitaly-ai
```
