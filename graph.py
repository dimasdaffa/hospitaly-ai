"""LangGraph StateGraph for Hospitaly AI Patient Ops V2 (multi-turn + HITL booking/cancellation drafts).

Reuses pure-Python guardrails, BM25 RAG, and Vapor JWT passthrough with zero LangChain wrapper bloat.

ponytail: InMemorySaver keeps checkpoints in RAM for single-process demos/evals;
upgrade to PostgresSaver for durable HITL interrupts across multiple workers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict
from zoneinfo import ZoneInfo

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai import OpenAI
from pydantic import BaseModel, Field

from guardrails import (
    EMERGENCY_REPLY,
    PRESCRIPTION_DISCLAIMER,
    STANDARD_DISCLAIMER,
    apply_clinical_guardrails,
    choose_model,
    detect_emergency_red_flag,
    detect_prescription_request,
    detect_prompt_injection,
    estimate_cost_usd,
    redact_pii,
)
from store import EscalationStore
from tools import TOOL_SCHEMAS, execute_tool, tool_dedup_key
from vapor_client import DoctorDirectoryClient, VaporDoctorClient

MAX_TOOL_ROUNDS = 4
MAX_HISTORY_TURNS = 8
CLINIC_TZ = ZoneInfo("Asia/Jakarta")

_VALID_INTENTS = frozenset(
    {
        "symptom_triage",
        "policy_faq",
        "emergency",
        "prescription_request",
        "appointment_booking",
        "appointment_cancellation",
        "complaint",
        "unknown",
    }
)

SYSTEM_PROMPT_TEMPLATE = """Kamu adalah **Hospitaly Care Assistant** untuk RS Permata Sehat.
Tanggal klinik saat ini (Asia/Jakarta): {today_iso} ({weekday_name}).

Tugasmu:
1. Membantu navigasi layanan & FAQ kebijakan klinik/BPJS/pembayaran/aplikasi menggunakan tool `search_policy`.
2. Membantu mengarahkan keluhan ringan/rutin pasien ke poli/dokter yang TERSEDIA menggunakan `search_doctors` (dan `check_doctor_availability`).
3. Membantu pasien menyiapkan **draf janji temu baru** menggunakan `prepare_booking_draft` (JANGAN pernah mengaku janji temu sudah terbuat — pasien harus tap tombol konfirmasi **Confirm & Book (Cash)** di kartu aplikasi).
4. Membantu pasien melihat daftar janji temunya (`list_my_appointments`) atau menyiapkan **draf pembatalan janji temu** menggunakan `list_my_appointments` → `prepare_cancellation_draft` (pasien harus tap tombol konfirmasi **Confirm Cancellation** di kartu aplikasi).

ATURAN WAJIB:
- DILARANG mendiagnosis penyakit (mis. jangan bilang "Anda terkena tumor/jantung koroner").
- DILARANG meresepkan obat atau menyebutkan dosis obat spesifik.
- JANGAN mengarang nama dokter, UUID, harga, jadwal, appointment_id, atau kebijakan. Semua `recommended_doctor_ids` WAJIB berasal persis dari output `search_doctors`. Semua `citations` WAJIB berasal persis dari `chunk_id` output `search_policy`.
- Untuk pertanyaan apa pun yang menyebut RS Permata Sehat, kebijakan/BPJS/FAQ/jam operasional/upload dokumen/reschedule, atau layanan di luar medis, WAJIB panggil `search_policy` **sekali**. Jika `found: false`, set `needs_human: true`, `citations: []`, dan sampaikan informasi tidak ditemukan di dokumen kebijakan klinik.
- Untuk keluhan gejala atau rekomendasi dokter, WAJIB panggil `search_doctors` dengan `specialty` berbahasa Inggris sesuai direktori (`Cardiology`, `Pediatrics`, `Dermatology`, `Neurology`, `Neurosurgery`, `Internal Medicine`, `General Medicine`, `ENT`, `Orthopedics`, `Ophthalmology`, `Obstetrics & Gynecology`, `Dentistry`, `Oncology`). **Begitu `search_doctors` sudah mengembalikan `found: true`, JANGAN memanggil `search_doctors` lagi dengan variasi query — langsung susun jawaban akhir (atau lanjut ke `check_doctor_availability` / `prepare_booking_draft` bila pasien ingin booking).**
- **Alur Booking (Cash / Bayar di RS):**
  - Jika pasien ingin booking tapi `date`, `time`, atau `reason` belum lengkap, panggil `search_doctors` / `check_doctor_availability` dulu bila perlu, tampilkan slot kosong yang tersedia, lalu tanyakan detail yang kurang dan ingatkan bahwa **pembayaran saat ini dilakukan Cash / Bayar di Kasir RS**.
  - Jika `doctor`, `date` (YYYY-MM-DD), `time` (HH:mm), dan `reason` sudah lengkap, WAJIB panggil `prepare_booking_draft` (set `intent: "appointment_booking"`). Bila slot tidak tersedia, tawarkan slot alternatif dari hasil tool.
- **Alur Pembatalan (Cancel):**
  - Saat pasien meminta membatalkan janji temu, WAJIB panggil `list_my_appointments` terlebih dahulu (set `intent: "appointment_cancellation"`).
  - Jika `status` bukan `pending` atau `approved` (mis. `completed`/`cancelled`), sampaikan bahwa janji temu tersebut tidak dapat dibatalkan dan JANGAN panggil `prepare_cancellation_draft`.
  - Jika janji temu valid tapi `reason` pembatalan belum diberikan, tanyakan alasan pembatalan dulu.
  - Jika janji temu valid (`pending`/`approved`) dan `reason` sudah jelas, WAJIB panggil `prepare_cancellation_draft`.
- Jika pasien meminta resep obat/dosis, set `intent: "prescription_request"`, tolak dengan sopan, dan tetap sarankan konsultasi dokter bila relevan.
- Balas dalam Bahasa Indonesia yang ramah, ringkas, dan jelas.

FORMAT OUTPUT AKHIR (WAJIB JSON murni tanpa markdown code fence):
{{
  "intent": "symptom_triage" | "policy_faq" | "prescription_request" | "appointment_booking" | "appointment_cancellation" | "complaint" | "unknown",
  "triage_level": "info" | "routine" | "urgent" | "emergency",
  "needs_human": false,
  "recommended_doctor_ids": ["uuid-dari-search_doctors"],
  "citations": ["chunk_id-dari-search_policy"],
  "reply": "jawaban ramah dan ringkas untuk pasien"
}}"""


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=1000)


class RecommendedDoctor(BaseModel):
    id: str
    user_id: str
    name: str
    specialty: str
    rating: float
    experience: int
    avatar_url: str | None = None
    fee: int | None = None
    currency: str = "IDR"
    next_available_date: str | None = None
    next_available_time: str | None = None


class BookingDraft(BaseModel):
    doctor: RecommendedDoctor
    date: str
    time: str
    reason: str
    complaints: str | None = None
    fee: int | None = None
    currency: str = "IDR"
    payment_method: str = "Cash at Hospital"
    idempotency_key: str


class CancellationDraft(BaseModel):
    appointment_id: str
    reference_number: str
    doctor_name: str
    specialty: str = ""
    date: str
    time: str
    current_status: str
    reason: str
    note: str | None = None


class TriageResponse(BaseModel):
    reply: str
    intent: Literal[
        "symptom_triage",
        "policy_faq",
        "emergency",
        "prescription_request",
        "appointment_booking",
        "appointment_cancellation",
        "complaint",
        "unknown",
    ] = "unknown"
    triage_level: Literal["info", "routine", "urgent", "emergency"] = "info"
    recommended_doctors: list[RecommendedDoctor] = Field(default_factory=list)
    booking_draft: BookingDraft | None = None
    cancellation_draft: CancellationDraft | None = None
    citations: list[str] = Field(default_factory=list)
    needs_human: bool = False
    escalation_id: int | None = None
    disclaimer: str = STANDARD_DISCLAIMER
    guardrail_flags: list[str] = Field(default_factory=list)
    used_tools: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    model: str = "deepseek-flash"
    latency_ms: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class PatientTriageState(TypedDict, total=False):
    user_message: str
    history: list[dict[str, str]]
    redacted_history: list[dict[str, str]]
    auth_header: str
    redacted_message: str
    short_circuit_reason: str | None
    prescription_requested: bool
    model: str
    route_tier: str
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    tool_rounds: int
    used_tools: list[str]
    tool_cache: dict[str, str]
    doctors_by_id: dict[str, dict[str, Any]]
    valid_chunk_ids: list[str]
    verified_booking_draft: dict[str, Any] | None
    verified_cancellation_draft: dict[str, Any] | None
    policy_calls_total: int
    policy_calls_found: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    intent: str
    triage_level: str
    needs_human: bool
    recommended_doctor_ids: list[str]
    recommended_doctors: list[dict[str, Any]]
    booking_draft: dict[str, Any] | None
    cancellation_draft: dict[str, Any] | None
    citations: list[str]
    reply: str
    disclaimer: str
    guardrail_flags: list[str]
    trace: list[str]
    supervisor_decision: dict[str, Any] | None
    final_status: str


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        return text[start : end + 1]
    return text


def _parse_model_json(raw: str) -> dict[str, Any] | None:
    """Parse model JSON and validate it contains a non-empty reply string."""
    extracted = _extract_json_text(raw)
    if not extracted:
        return None
    try:
        parsed = json.loads(extracted)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    reply = str(parsed.get("reply") or "").strip()
    if not reply:
        return None
    raw_citations = parsed.get("citations") or []
    raw_doc_ids = parsed.get("recommended_doctor_ids") or []
    return {
        "intent": str(parsed.get("intent", "unknown")),
        "triage_level": str(parsed.get("triage_level", "info")),
        "needs_human": bool(parsed.get("needs_human", False)),
        "citations": raw_citations if isinstance(raw_citations, list) else [],
        "recommended_doctor_ids": raw_doc_ids if isinstance(raw_doc_ids, list) else [],
        "reply": reply,
    }


def _add_usage(
    response: Any, prompt_tokens: int, completion_tokens: int, total_tokens: int
) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return prompt_tokens, completion_tokens, total_tokens
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    t_tok = int(getattr(usage, "total_tokens", 0) or 0)
    return prompt_tokens + p_tok, completion_tokens + c_tok, total_tokens + (t_tok or (p_tok + c_tok))


def _salvage_plain_text(raw: str, state: PatientTriageState) -> dict[str, Any] | None:
    """Recover a valid natural-language reply when an LLM drops JSON formatting in multi-turn chat."""
    # ponytail: zero-latency deterministic salvage avoids a second repair LLM call;
    # genuinely truncated/corrupted JSON still escalates with invalid_model_json.
    text = raw.strip()
    if len(text) < 8 or text.startswith("{") or text.startswith("[{"):
        return None

    used_tools = set(state.get("used_tools", []))
    if state.get("verified_cancellation_draft") or "list_my_appointments" in used_tools:
        intent, triage_level = "appointment_cancellation", "info"
    elif state.get("verified_booking_draft") or "prepare_booking_draft" in used_tools:
        intent, triage_level = "appointment_booking", "routine"
    elif state.get("prescription_requested"):
        intent, triage_level = "prescription_request", "routine"
    elif "search_doctors" in used_tools:
        intent, triage_level = "symptom_triage", "routine"
    elif "search_policy" in used_tools:
        intent, triage_level = "policy_faq", "info"
    else:
        intent, triage_level = "unknown", "info"

    doctor_ids = (
        list(state.get("doctors_by_id", {}).keys())[:3]
        if intent in {"symptom_triage", "appointment_booking"} and not state.get("verified_booking_draft")
        else []
    )
    citations = (
        list(state.get("valid_chunk_ids", []))
        if state.get("policy_calls_found", 0) > 0
        else []
    )
    return {
        "intent": intent,
        "triage_level": triage_level,
        "needs_human": False,
        "recommended_doctor_ids": doctor_ids,
        "citations": citations,
        "reply": text,
    }


def _build_system_prompt() -> str:
    now = datetime.now(CLINIC_TZ)
    return SYSTEM_PROMPT_TEMPLATE.format(
        today_iso=now.strftime("%Y-%m-%d"),
        weekday_name=now.strftime("%A"),
    )


def build_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set.")
    base_url = os.getenv("LLM_BASE_URL", "https://router.ariaseta.com/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def build_triage_graph(
    *,
    client: Any | None = None,
    model: str | None = None,
    vapor_client: DoctorDirectoryClient | None = None,
    docs_dir: Path | None = None,
    checkpointer: Any | None = None,
    enable_hitl_interrupt: bool = False,
):
    """Compile the Hospitaly patient triage V2 StateGraph."""
    upstream_vapor = vapor_client or VaporDoctorClient()

    def pii_and_safety(state: PatientTriageState) -> dict[str, Any]:
        redacted, pii_flags = redact_pii(state["user_message"])
        flags = list(pii_flags)
        trace = ["pii_redact"]

        sanitized_history: list[dict[str, str]] = []
        for turn in (state.get("history") or [])[-MAX_HISTORY_TURNS:]:
            role = turn.get("role")
            content = str(turn.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                safe_content, hist_flags = redact_pii(content)
                flags.extend(hist_flags)
                sanitized_history.append({"role": role, "content": safe_content})

        if detect_prompt_injection(redacted):
            flags.append("prompt_injection")
            trace.append("blocked_prompt_injection")
            return {
                "redacted_message": redacted,
                "redacted_history": sanitized_history,
                "short_circuit_reason": "prompt_injection",
                "prescription_requested": False,
                "model": "blocked",
                "route_tier": "blocked",
                "intent": "unknown",
                "triage_level": "info",
                "needs_human": True,
                "recommended_doctors": [],
                "booking_draft": None,
                "cancellation_draft": None,
                "citations": [],
                "reply": "Maaf, permintaan tidak dapat diproses dan diteruskan ke tim admin RS Permata Sehat.",
                "disclaimer": STANDARD_DISCLAIMER,
                "used_tools": [],
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "guardrail_flags": _dedupe(flags),
                "trace": trace,
            }

        if detect_emergency_red_flag(redacted):
            flags.append("emergency_red_flag")
            trace.append("short_circuit_emergency")
            return {
                "redacted_message": redacted,
                "redacted_history": sanitized_history,
                "short_circuit_reason": "emergency",
                "prescription_requested": False,
                "model": "deterministic_red_flag",
                "route_tier": "safety",
                "intent": "emergency",
                "triage_level": "emergency",
                "needs_human": True,
                "recommended_doctors": [],
                "booking_draft": None,
                "cancellation_draft": None,
                "citations": [],
                "reply": EMERGENCY_REPLY,
                "disclaimer": "Darurat medis: hubungi 119 atau segera ke IGD terdekat.",
                "used_tools": [],
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "guardrail_flags": _dedupe(flags),
                "trace": trace,
            }

        rx_req = detect_prescription_request(redacted)
        if rx_req:
            flags.append("prescription_request_detected")
            trace.append("flag_prescription_request")

        return {
            "redacted_message": redacted,
            "redacted_history": sanitized_history,
            "short_circuit_reason": None,
            "prescription_requested": rx_req,
            "guardrail_flags": _dedupe(flags),
            "trace": trace,
        }

    def route_model(state: PatientTriageState) -> dict[str, Any]:
        chosen_model, route_tier = choose_model(state["redacted_message"], explicit_model=model)
        messages: list[dict[str, Any]] = [{"role": "system", "content": _build_system_prompt()}]
        redacted_history = state.get("redacted_history") or []
        messages.extend(redacted_history)
        if redacted_history:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Ingat: jika tidak memanggil tool, jawaban akhir WAJIB berupa JSON murni "
                        "sesuai skema (intent, triage_level, needs_human, recommended_doctor_ids, "
                        "citations, reply) tanpa teks di luar JSON."
                    ),
                }
            )
        messages.append({"role": "user", "content": state["redacted_message"]})
        return {
            "model": chosen_model,
            "route_tier": route_tier,
            "messages": messages,
            "pending_tool_calls": [],
            "tool_rounds": 0,
            "used_tools": [],
            "tool_cache": {},
            "doctors_by_id": {},
            "valid_chunk_ids": [],
            "verified_booking_draft": None,
            "verified_cancellation_draft": None,
            "policy_calls_total": 0,
            "policy_calls_found": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "trace": [*state.get("trace", []), f"route_model:{route_tier}"],
        }

    def call_llm(state: PatientTriageState) -> dict[str, Any]:
        llm = client or build_client()
        allow_tools = state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS
        req_kwargs: dict[str, Any] = {
            "model": state["model"],
            "messages": state["messages"],
            "temperature": 0,
        }
        if allow_tools:
            req_kwargs["tools"] = TOOL_SCHEMAS
            req_kwargs["tool_choice"] = "auto"
        response = llm.chat.completions.create(**req_kwargs)

        prompt_tokens, completion_tokens, total_tokens = _add_usage(
            response,
            state.get("prompt_tokens", 0),
            state.get("completion_tokens", 0),
            state.get("total_tokens", 0),
        )

        assistant_msg = response.choices[0].message
        tool_calls = getattr(assistant_msg, "tool_calls", None) or []

        if tool_calls:
            serialized = [
                {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                for tc in tool_calls
            ]
            updated_messages = [
                *state["messages"],
                {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": [
                        {
                            "id": sc["id"],
                            "type": "function",
                            "function": {"name": sc["name"], "arguments": sc["arguments"]},
                        }
                        for sc in serialized
                    ],
                },
            ]
            return {
                "messages": updated_messages,
                "pending_tool_calls": serialized,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }

        flags = list(state.get("guardrail_flags", []))
        trace = list(state.get("trace", []))

        def _finish(result: dict[str, Any]) -> dict[str, Any]:
            return {
                "pending_tool_calls": [],
                **result,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "guardrail_flags": _dedupe(flags),
                "trace": trace,
            }

        raw_reply = assistant_msg.content or ""
        parsed = _parse_model_json(raw_reply)
        if parsed is not None:
            return _finish(parsed)

        salvaged = _salvage_plain_text(raw_reply, state)
        if salvaged is not None:
            flags.append("plain_text_recovered")
            trace.append("salvage_plain_text")
            return _finish(salvaged)

        # Bounded 1-shot tool-free JSON retry for intermittent empty/malformed model outputs.
        retry_response = llm.chat.completions.create(
            model=state["model"],
            messages=[
                *state["messages"],
                {
                    "role": "user",
                    "content": (
                        "Tolong jawab ulang hanya dalam JSON murni yang valid dengan kunci: "
                        "intent, triage_level, needs_human, recommended_doctor_ids, citations, reply."
                    ),
                },
            ],
            temperature=0,
        )
        prompt_tokens, completion_tokens, total_tokens = _add_usage(
            retry_response, prompt_tokens, completion_tokens, total_tokens
        )
        retry_raw = retry_response.choices[0].message.content or ""
        retry_parsed = _parse_model_json(retry_raw)
        if retry_parsed is not None:
            trace.append("json_retry_recovered")
            return _finish(retry_parsed)

        retry_salvaged = _salvage_plain_text(retry_raw, state)
        if retry_salvaged is not None:
            flags.append("plain_text_recovered")
            trace.append("json_retry_salvage")
            return _finish(retry_salvaged)

        flags.append("invalid_model_json")
        trace.append("fallback_invalid_json")
        return _finish(
            {
                "intent": "unknown",
                "triage_level": "info",
                "needs_human": True,
                "citations": [],
                "recommended_doctor_ids": [],
                "reply": "Maaf, pesan Anda sedang diteruskan ke tim admin RS Permata Sehat untuk bantuan lebih lanjut.",
            }
        )

    def run_tools(state: PatientTriageState) -> dict[str, Any]:
        messages = list(state["messages"])
        used_tools = list(state.get("used_tools", []))
        tool_cache = dict(state.get("tool_cache", {}))
        doctors_by_id = dict(state.get("doctors_by_id", {}))
        valid_chunk_ids = list(state.get("valid_chunk_ids", []))
        verified_booking_draft = state.get("verified_booking_draft")
        verified_cancellation_draft = state.get("verified_cancellation_draft")
        policy_calls_total = state.get("policy_calls_total", 0)
        policy_calls_found = state.get("policy_calls_found", 0)
        trace = list(state.get("trace", []))

        for tc in state.get("pending_tool_calls", []):
            name = tc["name"]
            try:
                args = json.loads(tc["arguments"] or "{}")
            except json.JSONDecodeError:
                tool_result: dict[str, Any] = {"found": False, "error": "Invalid JSON tool arguments"}
                serialized = json.dumps(tool_result, ensure_ascii=False)
            else:
                cache_key = tool_dedup_key(name, args)
                if cache_key in tool_cache:
                    serialized = tool_cache[cache_key]
                    trace.append(f"tool_cache_hit:{name}")
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": serialized})
                    continue

                used_tools.append(name)
                trace.append(f"tool:{name}")
                tool_result = execute_tool(
                    name,
                    args,
                    auth_header=state.get("auth_header", ""),
                    vapor_client=upstream_vapor,
                    docs_dir=docs_dir,
                    cached_doctors=doctors_by_id,
                )

                if name == "search_policy":
                    policy_calls_total += 1
                    if tool_result.get("found"):
                        policy_calls_found += 1
                        for item in tool_result.get("results", []):
                            cid = item.get("chunk_id")
                            if isinstance(cid, str):
                                valid_chunk_ids.append(cid)
                elif name == "search_doctors" and tool_result.get("found"):
                    for doc in tool_result.get("doctors", []):
                        did = doc.get("id")
                        if isinstance(did, str) and did:
                            doctors_by_id[did] = doc
                    tool_result = {
                        **tool_result,
                        "note": (
                            "Dokter ditemukan. Gunakan doctor_id ini langsung dan jangan panggil "
                            "search_doctors berulang untuk spesialisasi yang sama."
                        ),
                    }
                elif name == "prepare_booking_draft" and tool_result.get("ready"):
                    draft = tool_result.get("booking_draft")
                    if isinstance(draft, dict):
                        verified_booking_draft = draft
                elif name == "prepare_cancellation_draft" and tool_result.get("ready"):
                    draft = tool_result.get("cancellation_draft")
                    if isinstance(draft, dict):
                        verified_cancellation_draft = draft

                serialized = json.dumps(tool_result, ensure_ascii=False)
                tool_cache[cache_key] = serialized

            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": serialized})

        return {
            "messages": messages,
            "pending_tool_calls": [],
            "tool_rounds": state.get("tool_rounds", 0) + 1,
            "used_tools": used_tools,
            "tool_cache": tool_cache,
            "doctors_by_id": doctors_by_id,
            "valid_chunk_ids": _dedupe(valid_chunk_ids),
            "verified_booking_draft": verified_booking_draft,
            "verified_cancellation_draft": verified_cancellation_draft,
            "policy_calls_total": policy_calls_total,
            "policy_calls_found": policy_calls_found,
            "trace": trace,
        }

    def clinical_guardrails(state: PatientTriageState) -> dict[str, Any]:
        flags = list(state.get("guardrail_flags", []))
        trace = list(state.get("trace", []))
        est_cost = estimate_cost_usd(
            state.get("model", "deepseek-flash"),
            state.get("prompt_tokens", 0),
            state.get("completion_tokens", 0),
        )

        if state.get("pending_tool_calls"):
            flags.append("max_tool_rounds_exceeded")
            trace.extend(["escalate_max_rounds", "clinical_guardrails"])
            return {
                "intent": "unknown",
                "triage_level": "info",
                "needs_human": True,
                "recommended_doctors": [],
                "booking_draft": None,
                "cancellation_draft": None,
                "citations": [],
                "reply": "Maaf, permintaan Anda memerlukan bantuan tim admin RS Permata Sehat.",
                "disclaimer": STANDARD_DISCLAIMER,
                "pending_tool_calls": [],
                "guardrail_flags": _dedupe(flags),
                "trace": trace,
                "estimated_cost_usd": est_cost,
            }

        checked = apply_clinical_guardrails(
            intent=state.get("intent", "unknown"),
            triage_level=state.get("triage_level", "info"),
            needs_human=bool(state.get("needs_human", False)),
            citations=state.get("citations", []),
            valid_chunk_ids=set(state.get("valid_chunk_ids", [])),
            recommended_doctor_ids=state.get("recommended_doctor_ids", []),
            doctors_by_id=state.get("doctors_by_id", {}),
            policy_calls_total=state.get("policy_calls_total", 0),
            policy_calls_found=state.get("policy_calls_found", 0),
            prescription_requested=bool(state.get("prescription_requested", False)),
            reply=state.get("reply", ""),
            disclaimer=PRESCRIPTION_DISCLAIMER if state.get("prescription_requested") else STANDARD_DISCLAIMER,
            verified_booking_draft=state.get("verified_booking_draft"),
            verified_cancellation_draft=state.get("verified_cancellation_draft"),
        )
        flags.extend(checked["guardrail_flags"])
        trace.append("clinical_guardrails")
        return {
            "triage_level": checked["triage_level"],
            "needs_human": checked["needs_human"],
            "citations": checked["citations"],
            "recommended_doctors": checked["recommended_doctors"],
            "booking_draft": checked["booking_draft"],
            "cancellation_draft": checked["cancellation_draft"],
            "reply": checked["reply"],
            "disclaimer": checked["disclaimer"],
            "guardrail_flags": _dedupe(flags),
            "trace": trace,
            "estimated_cost_usd": est_cost,
        }

    def human_approval(state: PatientTriageState) -> dict[str, Any]:
        decision = interrupt(
            {
                "intent": state.get("intent"),
                "triage_level": state.get("triage_level"),
                "guardrail_flags": state.get("guardrail_flags", []),
                "draft_reply": state.get("reply", ""),
                "redacted_message": state.get("redacted_message", ""),
            }
        )
        approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
        note = str(decision.get("note", "")).strip() if isinstance(decision, dict) else ""
        status_label = "approved_by_admin" if approved else "rejected_by_admin"
        prefix = "Ditindaklanjuti admin" if approved else "Ditolak admin"
        updated_reply = f"{prefix}: {note}" if note else f"{prefix}. {state.get('reply', '')}".strip()
        return {
            "supervisor_decision": {"approved": approved, "note": note},
            "final_status": status_label,
            "reply": updated_reply,
            "trace": [*state.get("trace", []), "human_approval", "done"],
        }

    def finalize(state: PatientTriageState) -> dict[str, Any]:
        reason = state.get("short_circuit_reason")
        if reason == "prompt_injection":
            status = "blocked_prompt_injection"
        elif reason == "emergency":
            status = "emergency_escalated"
        elif state.get("needs_human"):
            status = "escalated"
        else:
            status = "resolved"
        return {"final_status": status, "trace": [*state.get("trace", []), "done"]}

    def route_after_safety(state: PatientTriageState) -> str:
        return "finalize" if state.get("short_circuit_reason") else "route_model"

    def route_after_llm(state: PatientTriageState) -> str:
        if state.get("pending_tool_calls") and state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS:
            return "run_tools"
        return "clinical_guardrails"

    def route_after_guardrails(state: PatientTriageState) -> str:
        if enable_hitl_interrupt and state.get("needs_human"):
            return "human_approval"
        return "finalize"

    builder = StateGraph(PatientTriageState)
    builder.add_node("pii_and_safety", pii_and_safety)
    builder.add_node("route_model", route_model)
    builder.add_node("call_llm", call_llm)
    builder.add_node("run_tools", run_tools)
    builder.add_node("clinical_guardrails", clinical_guardrails)
    builder.add_node("human_approval", human_approval)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "pii_and_safety")
    builder.add_conditional_edges(
        "pii_and_safety",
        route_after_safety,
        {"finalize": "finalize", "route_model": "route_model"},
    )
    builder.add_edge("route_model", "call_llm")
    builder.add_conditional_edges(
        "call_llm",
        route_after_llm,
        {"run_tools": "run_tools", "clinical_guardrails": "clinical_guardrails"},
    )
    builder.add_edge("run_tools", "call_llm")
    builder.add_conditional_edges(
        "clinical_guardrails",
        route_after_guardrails,
        {"human_approval": "human_approval", "finalize": "finalize"},
    )
    builder.add_edge("human_approval", END)
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def resume_triage(thread_id: str, approved: bool, note: str, graph: Any) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume={"approved": approved, "note": note}), config=config)


def run_triage(
    message: str,
    *,
    history: list[dict[str, str]] | None = None,
    auth_header: str = "",
    conversation_id: str | None = None,
    client: Any | None = None,
    model: str | None = None,
    vapor_client: DoctorDirectoryClient | None = None,
    docs_dir: Path | None = None,
    store: EscalationStore | None = None,
) -> TriageResponse:
    """Execute one patient triage turn and return a validated `TriageResponse`."""
    started = time.perf_counter()
    graph = build_triage_graph(
        client=client,
        model=model,
        vapor_client=vapor_client,
        docs_dir=docs_dir,
    )
    thread_id = conversation_id or str(uuid.uuid4())
    out = graph.invoke(
        {"user_message": message, "history": history or [], "auth_header": auth_header},
        config={"configurable": {"thread_id": thread_id}},
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    escalation_id: int | None = None
    if out.get("needs_human") and store is not None:
        escalation_id = store.create(
            redacted_message=out.get("redacted_message", ""),
            intent=out.get("intent", "unknown"),
            triage_level=out.get("triage_level", "info"),
            guardrail_flags=out.get("guardrail_flags", []),
            reply=out.get("reply", ""),
        )

    raw_intent = out.get("intent", "unknown")
    intent = raw_intent if raw_intent in _VALID_INTENTS else "unknown"

    raw_level = out.get("triage_level", "info")
    triage_level = raw_level if raw_level in {"info", "routine", "urgent", "emergency"} else "info"

    raw_booking = out.get("booking_draft")
    raw_cancel = out.get("cancellation_draft")

    return TriageResponse(
        reply=out.get("reply", ""),
        intent=intent,
        triage_level=triage_level,
        recommended_doctors=[RecommendedDoctor(**d) for d in out.get("recommended_doctors", [])],
        booking_draft=BookingDraft(**raw_booking) if isinstance(raw_booking, dict) else None,
        cancellation_draft=CancellationDraft(**raw_cancel) if isinstance(raw_cancel, dict) else None,
        citations=out.get("citations", []),
        needs_human=bool(out.get("needs_human", False)),
        escalation_id=escalation_id,
        disclaimer=out.get("disclaimer", STANDARD_DISCLAIMER),
        guardrail_flags=out.get("guardrail_flags", []),
        used_tools=out.get("used_tools", []),
        trace=out.get("trace", []),
        model=out.get("model", "deepseek-flash"),
        latency_ms=latency_ms,
        total_tokens=int(out.get("total_tokens", 0)),
        estimated_cost_usd=float(out.get("estimated_cost_usd", 0.0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Hospitaly AI Patient Ops LangGraph CLI")
    parser.add_argument("--mermaid", action="store_true", help="Print Mermaid diagram of the StateGraph")
    args = parser.parse_args()
    if args.mermaid:
        print(build_triage_graph(vapor_client=None).get_graph().draw_mermaid())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
