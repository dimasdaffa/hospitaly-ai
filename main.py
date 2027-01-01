"""FastAPI entrypoint for Hospitaly AI Patient Ops & Triage Service."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from graph import ChatTurn, TriageResponse, run_triage
from guardrails import redact_pii
from rag import load_chunks
from store import EscalationStore
from vapor_client import DoctorDirectoryClient, VaporDoctorClient

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("hospitaly_ai")

app = FastAPI(title="Hospitaly AI Patient Ops", version="0.1.0")

# Module-level defaults so tests can swap them cleanly via monkeypatch or dependency injection
escalation_store = EscalationStore()
vapor_client: DoctorDirectoryClient = VaporDoctorClient()


class TriageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=128)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


class ResolveEscalationRequest(BaseModel):
    resolution_note: str = Field(..., min_length=1, max_length=500)


def _require_bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer token")
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing Bearer token value")
    return authorization


def _verify_admin_key(x_admin_key: str | None) -> None:
    # ponytail: optional static X-Admin-Key keeps local dev frictionless while allowing
    # locked-down demo deployments; upgrade to Vapor admin JWT verification for production.
    expected = os.getenv("ADMIN_API_KEY", "").strip()
    if expected and x_admin_key != expected:
        raise HTTPException(status_code=403, detail="Invalid admin key")


@app.get("/api/ai/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "service": "hospitaly-ai",
        "rag_chunks": len(load_chunks()),
        "model": os.getenv("LLM_MODEL_FAST") or os.getenv("LLM_MODEL", "deepseek-flash"),
    }


@app.post("/api/ai/triage", response_model=TriageResponse)
def triage(
    body: TriageRequest,
    authorization: str | None = Header(default=None),
) -> TriageResponse:
    auth_header = _require_bearer_token(authorization)
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message must not be empty")

    response = run_triage(
        message,
        history=[turn.model_dump() for turn in body.history],
        auth_header=auth_header,
        conversation_id=body.conversation_id,
        vapor_client=vapor_client,
        store=escalation_store,
    )

    # Structured JSON log with PII strictly redacted and zero JWTs
    redacted_msg, _ = redact_pii(message)
    logger.info(
        json.dumps(
            {
                "event": "ai_triage",
                "intent": response.intent,
                "triage_level": response.triage_level,
                "needs_human": response.needs_human,
                "escalation_id": response.escalation_id,
                "doctor_count": len(response.recommended_doctors),
                "has_booking_draft": response.booking_draft is not None,
                "has_cancellation_draft": response.cancellation_draft is not None,
                "citation_count": len(response.citations),
                "flags": response.guardrail_flags,
                "tools": response.used_tools,
                "model": response.model,
                "latency_ms": response.latency_ms,
                "total_tokens": response.total_tokens,
                "estimated_cost_usd": response.estimated_cost_usd,
                "message_preview": redacted_msg[:80],
            },
            ensure_ascii=False,
        )
    )
    return response


@app.get("/api/ai/escalations")
def list_escalations(
    status: str | None = Query(default=None, pattern="^(pending|resolved)$"),
    x_admin_key: str | None = Header(default=None),
) -> list[dict[str, Any]]:
    _verify_admin_key(x_admin_key)
    return escalation_store.list_all(status=status)


@app.post("/api/ai/escalations/{escalation_id}/resolve")
def resolve_escalation(
    escalation_id: int,
    body: ResolveEscalationRequest,
    x_admin_key: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_admin_key(x_admin_key)
    updated = escalation_store.resolve(escalation_id, body.resolution_note.strip())
    if updated is None:
        raise HTTPException(status_code=404, detail="Escalation not found")
    return updated
