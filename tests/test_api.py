"""Offline API, LangGraph tool-loop, deduplication, and HITL interrupt tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

import main as api_main
from graph import build_triage_graph, resume_triage
from store import EscalationStore
from vapor_client import MockVaporDoctorClient


def _mock_response(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=90, completion_tokens=35, total_tokens=125),
    )


class _StubLLM:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        return self._responses.pop(0)


def test_health_and_missing_bearer_token() -> None:
    client = TestClient(api_main.app)
    health = client.get("/api/ai/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert body["service"] == "hospitaly-ai"
    assert body["rag_chunks"] >= 8

    unauth = client.post("/api/ai/triage", json={"message": "Halo"})
    assert unauth.status_code == 401


def test_emergency_short_circuits_with_zero_tokens_and_creates_escalation(tmp_path: Path, monkeypatch) -> None:
    store = EscalationStore(tmp_path / "esc.db")
    monkeypatch.setattr(api_main, "escalation_store", store)
    monkeypatch.setattr(api_main, "vapor_client", MockVaporDoctorClient())

    client = TestClient(api_main.app)
    resp = client.post(
        "/api/ai/triage",
        headers={"Authorization": "Bearer test-patient-jwt"},
        json={"message": "Dada nyeri menjalar ke lengan kiri dan sesak napas berat"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "emergency"
    assert data["triage_level"] == "emergency"
    assert data["needs_human"] is True
    assert data["recommended_doctors"] == []
    assert data["total_tokens"] == 0
    assert data["escalation_id"] is not None
    assert "emergency_red_flag" in data["guardrail_flags"]

    pending = client.get("/api/ai/escalations?status=pending").json()
    assert len(pending) == 1
    resolved = client.post(
        f"/api/ai/escalations/{data['escalation_id']}/resolve",
        json={"resolution_note": "Pasien diarahkan ke IGD via telepon."},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"


def test_triage_returns_hydrated_doctor_card_and_dedups_tool_calls(tmp_path: Path, monkeypatch) -> None:
    store = EscalationStore(tmp_path / "esc.db")
    monkeypatch.setattr(api_main, "escalation_store", store)
    mock_vapor = MockVaporDoctorClient()
    monkeypatch.setattr(api_main, "vapor_client", mock_vapor)

    stub = _StubLLM(
        [
            _mock_response(
                tool_calls=[
                    SimpleNamespace(
                        id="t1",
                        function=SimpleNamespace(
                            name="search_doctors",
                            arguments='{"specialty": "Cardiology"}',
                        ),
                    ),
                    # Duplicate identical tool call should be served from turn cache
                    SimpleNamespace(
                        id="t2",
                        function=SimpleNamespace(
                            name="search_doctors",
                            arguments='{"specialty": "Cardiology"}',
                        ),
                    ),
                ]
            ),
            _mock_response(
                content=json.dumps(
                    {
                        "intent": "symptom_triage",
                        "triage_level": "routine",
                        "needs_human": False,
                        "recommended_doctor_ids": [
                            "11111111-1111-4111-8111-111111111101",
                            "hallucinated-doctor-id",
                        ],
                        "citations": [],
                        "reply": "Untuk keluhan jantung berdebar ringan, Anda dapat berkonsultasi dengan dokter jantung.",
                    }
                )
            ),
        ]
    )

    monkeypatch.setattr("graph.build_client", lambda: stub)

    client = TestClient(api_main.app)
    resp = client.post(
        "/api/ai/triage",
        headers={"Authorization": "Bearer test-patient-jwt"},
        json={"message": "Jantung berdebar ringan sejak 2 hari lalu"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "symptom_triage"
    assert len(data["recommended_doctors"]) == 1
    assert data["recommended_doctors"][0]["name"] == "dr. Aris Pratama, Sp.JP"
    assert data["used_tools"] == ["search_doctors"]
    assert "tool_cache_hit:search_doctors" in data["trace"]
    assert "filtered_unverified_doctor" in data["guardrail_flags"]


def test_langgraph_hitl_interrupt_and_resume() -> None:
    stub = _StubLLM(
        [
            _mock_response(
                content=json.dumps(
                    {
                        "intent": "complaint",
                        "triage_level": "info",
                        "needs_human": False,
                        "recommended_doctor_ids": [],
                        "citations": [],
                        "reply": "Mohon maaf atas ketidaknyamanan Anda.",
                    }
                )
            )
        ]
    )
    g = build_triage_graph(
        client=stub,
        vapor_client=MockVaporDoctorClient(),
        enable_hitl_interrupt=True,
    )
    paused = g.invoke(
        {"user_message": "Saya kecewa antrean lama sekali", "auth_header": "Bearer x"},
        config={"configurable": {"thread_id": "hitl-1"}},
    )
    assert "__interrupt__" in paused
    resumed = resume_triage("hitl-1", approved=True, note="Tim CS akan menghubungi hari ini.", graph=g)
    assert resumed["final_status"] == "approved_by_admin"
    assert "Ditindaklanjuti admin" in resumed["reply"]


def test_booking_draft_cash_validation_and_history_pii_redaction(tmp_path: Path, monkeypatch) -> None:
    store = EscalationStore(tmp_path / "esc.db")
    monkeypatch.setattr(api_main, "escalation_store", store)
    monkeypatch.setattr(api_main, "vapor_client", MockVaporDoctorClient())
    seen_messages: list[dict[str, Any]] = []

    class _CapturingLLM:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs: Any) -> Any:
            seen_messages.extend(kwargs["messages"])
            return self._responses.pop(0)

    stub = _CapturingLLM(
        [
            _mock_response(
                tool_calls=[
                    SimpleNamespace(
                        id="b1",
                        function=SimpleNamespace(
                            name="prepare_booking_draft",
                            arguments=json.dumps(
                                {
                                    "doctor_id": "11111111-1111-4111-8111-111111111101",
                                    "date": "2027-01-02",
                                    "time": "09:00",
                                    "reason": "Dada berdebar ringan",
                                }
                            ),
                        ),
                    )
                ]
            ),
            _mock_response(
                content=json.dumps(
                    {
                        "intent": "appointment_booking",
                        "triage_level": "routine",
                        "needs_human": False,
                        "recommended_doctor_ids": [],
                        "citations": [],
                        "reply": "Draf janji temu siap. Silakan ketuk Confirm & Book (Cash).",
                    }
                )
            ),
        ]
    )
    monkeypatch.setattr("graph.build_client", lambda: stub)

    client = TestClient(api_main.app)
    resp = client.post(
        "/api/ai/triage",
        headers={"Authorization": "Bearer test-patient-jwt"},
        json={
            "message": "Oke jadwal 2027-01-02 jam 09:00, alasan dada berdebar ringan",
            "history": [
                {"role": "user", "content": "Email saya budi@example.com mau dr. Aris"},
                {"role": "assistant", "content": "Dr. Aris Pratama (Cardiology) tersedia 2027-01-02 jam 09:00."},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "appointment_booking"
    assert data["booking_draft"] is not None
    assert data["booking_draft"]["payment_method"] == "Cash at Hospital"
    assert data["booking_draft"]["doctor"]["name"] == "dr. Aris Pratama, Sp.JP"
    assert data["booking_draft"]["idempotency_key"]
    assert "pii_email" in data["guardrail_flags"]
    assert all("budi@example.com" not in str(m.get("content", "")) for m in seen_messages)


def test_booking_draft_rejects_unavailable_slot_and_cancellation_checks_status() -> None:
    from tools import execute_tool

    mock_vapor = MockVaporDoctorClient()
    bad_slot = execute_tool(
        "prepare_booking_draft",
        {
            "doctor_id": "11111111-1111-4111-8111-111111111101",
            "date": "2027-01-02",
            "time": "23:30",
            "reason": "Kontrol",
        },
        auth_header="Bearer x",
        vapor_client=mock_vapor,
    )
    assert bad_slot["ready"] is False
    assert "available_slots" in bad_slot

    good_cancel = execute_tool(
        "prepare_cancellation_draft",
        {
            "appointment_id": "33333333-3333-4333-8333-333333333301",
            "reason": "Ada urusan mendadak",
        },
        auth_header="Bearer x",
        vapor_client=mock_vapor,
    )
    assert good_cancel["ready"] is True
    assert good_cancel["cancellation_draft"]["current_status"] == "approved"

    bad_cancel = execute_tool(
        "prepare_cancellation_draft",
        {
            "appointment_id": "33333333-3333-4333-8333-333333333302",
            "reason": "Sudah tidak perlu",
        },
        auth_header="Bearer x",
        vapor_client=mock_vapor,
    )
    assert bad_cancel["ready"] is False
    assert "completed" in bad_cancel["error"]


def test_plain_text_reply_after_tool_call_is_salvaged_and_broken_json_escalates(
    tmp_path: Path, monkeypatch
) -> None:
    store = EscalationStore(tmp_path / "esc.db")
    monkeypatch.setattr(api_main, "escalation_store", store)
    monkeypatch.setattr(api_main, "vapor_client", MockVaporDoctorClient())

    # Case 1: Model calls list_my_appointments, then replies in plain Indonesian text.
    plain_stub = _StubLLM(
        [
            _mock_response(
                tool_calls=[
                    SimpleNamespace(
                        id="a1",
                        function=SimpleNamespace(name="list_my_appointments", arguments="{}"),
                    )
                ]
            ),
            _mock_response(
                content=(
                    "Anda punya janji temu dengan dr. Aris Pratama (2027-01-05 10:00). "
                    "Mohon sebutkan alasan pembatalannya."
                )
            ),
        ]
    )
    monkeypatch.setattr("graph.build_client", lambda: plain_stub)

    client = TestClient(api_main.app)
    resp1 = client.post(
        "/api/ai/triage",
        headers={"Authorization": "Bearer test-patient-jwt"},
        json={"message": "cancel appointment dr aris"},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["needs_human"] is False
    assert data1["intent"] == "appointment_cancellation"
    assert "plain_text_recovered" in data1["guardrail_flags"]
    assert "dr. Aris Pratama" in data1["reply"]

    # Case 2: Empty content after tool call triggers 1-shot tool-free JSON retry and recovers.
    retry_stub = _StubLLM(
        [
            _mock_response(
                tool_calls=[
                    SimpleNamespace(
                        id="a2",
                        function=SimpleNamespace(name="list_my_appointments", arguments="{}"),
                    )
                ]
            ),
            _mock_response(content=""),
            _mock_response(
                content=json.dumps(
                    {
                        "intent": "appointment_cancellation",
                        "triage_level": "info",
                        "needs_human": False,
                        "recommended_doctor_ids": [],
                        "citations": [],
                        "reply": "Anda memiliki 1 janji temu aktif bersama dr. Aris Pratama.",
                    }
                )
            ),
        ]
    )
    monkeypatch.setattr("graph.build_client", lambda: retry_stub)

    resp2 = client.post(
        "/api/ai/triage",
        headers={"Authorization": "Bearer test-patient-jwt"},
        json={"message": "appointment saya kemana saja ya"},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["needs_human"] is False
    assert "json_retry_recovered" in data2["trace"]
    assert "dr. Aris Pratama" in data2["reply"]

    # Case 3: Truncated/corrupted JSON on both initial and retry still escalates conservatively.
    broken_stub = _StubLLM(
        [
            _mock_response(content='{"intent": "unknown", "reply":'),
            _mock_response(content='{"intent": "unknown", "reply":'),
        ]
    )
    monkeypatch.setattr("graph.build_client", lambda: broken_stub)

    resp3 = client.post(
        "/api/ai/triage",
        headers={"Authorization": "Bearer test-patient-jwt"},
        json={"message": "halo cek json rusak"},
    )
    assert resp3.status_code == 200
    data3 = resp3.json()
    assert data3["needs_human"] is True
    assert "invalid_model_json" in data3["guardrail_flags"]
