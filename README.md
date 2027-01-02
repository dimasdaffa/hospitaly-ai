# Hospitaly AI Patient Ops (`hospitaly-ai`)

Backend **AI Patient Ops, Triage & Agentic Booking** service for **Hospitaly (RS Permata Sehat)** built with **FastAPI + LangGraph (`StateGraph`) + Okapi BM25 RAG + Swift Vapor JWT Passthrough**.

## V2 Features
- **0-Token Deterministic Safety Nets:** PII redaction (`email`, `NIK`, Indonesian phone numbers, `PS-...` patient IDs across both current message and multi-turn `history`), prompt-injection blocking, and **emergency red-flag** short-circuiting (immediately routes to ER / `119` without calling the LLM).
- **Grounded Clinic & BPJS FAQ:** Okapi BM25 + title-boost reranking over `docs/clinic_policy.md` *(kept in Indonesian to match patient queries)* with strict citation filtering and automatic abstention to the HITL queue.
- **Multi-Turn Memory (Stateless):** optional `history: [{role, content}]` (last 8 turns, PII-redacted before reaching the LLM) + dynamic `Asia/Jakarta` clinic date injection.
- **Live Symptom-to-Specialty Triage:** calls `GET /api/doctors/directory` and `GET /api/doctors/:id/availability` on **Swift Vapor** by forwarding the patient's **Bearer JWT** (zero direct database access).
- **2-Step HITL Agentic Booking & Cancellation (Cash at Hospital):**
  - `prepare_booking_draft` validates doctor + live slot availability and returns a verified `booking_draft` (`payment_method: "Cash at Hospital"` + `idempotency_key`) for 1-tap confirmation in iOS (`POST /api/appointments`).
  - `list_my_appointments` + `prepare_cancellation_draft` verifies appointment ownership and cancellable status (`pending`/`approved`) and returns a verified `cancellation_draft` for 1-tap confirmation in iOS.
  - Zero silent LLM writes; emergency red-flags clear all doctor cards and drafts.
- **Prescription & Diagnosis Guardrails:** forbids medical diagnoses and medication prescriptions/dosages.
- **Multi-Turn JSON Recovery:** reminds the model of strict JSON output when `history` is non-empty, applies zero-latency deterministic plain-text salvage for valid prose replies after tool calls, and runs a bounded 1-shot tool-free JSON retry for intermittent empty/malformed model outputs (still escalating conservatively if recovery fails).
- **Tool-Call Deduplication & FinOps Tracking:** per-turn tool cache plus token usage and estimated cost tracking for Aria DeepSeek (`deepseek-flash`).

## Endpoints
- `GET /api/ai/health` — liveness & RAG chunk metadata (probed by Prometheus / Blackbox Exporter)
- `POST /api/ai/triage` — requires `Authorization: Bearer <patient_jwt>`; accepts `{message, conversation_id?, history?}`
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
uv run pytest -v                                 # 15 offline unit & API tests
uv run python evals/run_evals.py --mode mock     # 18-case deterministic evals
uv run python evals/run_evals.py --mode live     # 18-case live Aria DeepSeek evals
uv run python graph.py --mermaid
```

## Docker
```bash
docker build -t hospitaly-ai .
docker run --rm -p 8000:8000 --env-file .env hospitaly-ai
```
