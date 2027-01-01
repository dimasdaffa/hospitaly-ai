# Hospitaly AI Patient Ops (`hospitaly-ai`)

Layanan backend **AI Patient Ops & CS Triage** untuk **Hospitaly (RS Permata Sehat)** berbasis **FastAPI + LangGraph (`StateGraph`) + Okapi BM25 RAG + Vapor JWT Passthrough**.

## Fitur V1
- **0-Token Deterministic Safety Nets:** redaksi PII (`email`, `NIK`, `HP`, `PS-...`), deteksi *prompt injection*, dan deteksi gejala **red-flag gawat darurat** (langsung arahkan ke IGD / 119 tanpa memanggil LLM).
- **Grounded Clinic & BPJS FAQ:** Okapi BM25 + *title-match rerank* atas `docs/clinic_policy.md` dengan filter sitasi ketat & *abstention* otomatis ke antrean HITL.
- **Live Symptom-to-Specialty Triage:** memanggil `GET /api/doctors/directory` dan `/api/doctors/:id/availability` di **Swift Vapor** dengan meneruskan **Bearer JWT pasien** (zero direct DB access). Semua kartu dokter (`recommended_doctors`) dihidrasi ulang dari output API Vapor agar bebas halusinasi ID/tarif/jadwal.
- **Prescription Refusal Guardrail:** melarang diagnosis dan resep/dosis obat.
- **Tool-Call Deduplication & Cost Tracking:** cache per-turn + estimasi token/biaya Aria DeepSeek (`deepseek-flash`).

## Endpoints
- `GET /api/ai/health` — liveness & metadata RAG (siap untuk Prometheus/Blackbox)
- `POST /api/ai/triage` — wajib `Authorization: Bearer <patient_jwt>`
- `GET /api/ai/escalations` — daftar antrean eskalasi HITL (`?status=pending|resolved`)
- `POST /api/ai/escalations/{id}/resolve` — selesaikan eskalasi HITL

## Jalankan Lokal
```bash
uv sync
cp .env.example .env   # isi LLM_API_KEY
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Pengujian & Golden Evals
```bash
uv run pytest -v
uv run python evals/run_evals.py --mode mock
uv run python evals/run_evals.py --mode live
uv run python graph.py --mermaid
```

## Docker
```bash
docker build -t hospitaly-ai .
docker run --rm -p 8000:8000 --env-file .env hospitaly-ai
```
