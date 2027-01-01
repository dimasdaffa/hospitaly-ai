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
