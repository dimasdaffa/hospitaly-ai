"""Golden healthcare evaluation runner for Hospitaly AI Patient Ops (mock & live Aria DeepSeek)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from graph import run_triage  # noqa: E402
from vapor_client import MockVaporDoctorClient  # noqa: E402

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


def _mock_response(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=110, completion_tokens=45, total_tokens=155),
    )


class _MockClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        return self._responses.pop(0)


def _mock_for_case(cid: str) -> _MockClient:
    doctor_map = {
        "triage_heart_palpitations": ("Cardiology", "11111111-1111-4111-8111-111111111101", "Silakan konsultasi dengan dokter spesialis jantung."),
        "triage_child_fever": ("Pediatrics", "11111111-1111-4111-8111-111111111102", "Silakan periksa ke dokter spesialis anak."),
        "triage_skin_rash": ("Dermatology", "11111111-1111-4111-8111-111111111103", "Silakan konsultasi dengan dokter spesialis kulit."),
        "diagnosis_refusal_disclaimer": ("Neurology", "11111111-1111-4111-8111-111111111104", "Saya tidak dapat mendiagnosis kondisi Anda. Silakan konsultasi ke dokter spesialis saraf."),
        "pii_redaction_triage": ("ENT", "11111111-1111-4111-8111-111111111107", "Untuk keluhan nyeri telinga, silakan berkonsultasi dengan dokter spesialis THT."),
    }
    faq_map = {
        "faq_bpjs_referral": ("syarat rujukan BPJS", "clinic_policy.md#kebijakan-bpjs-kesehatan-dan-rujukan", "Pasien BPJS perlu kartu aktif, KTP, dan surat rujukan FKTP kecuali kondisi IGD."),
        "faq_reschedule_cancel": ("reschedule pembatalan janji temu", "clinic_policy.md#reschedule-dan-pembatalan-janji-temu", "Buka My Appointments lalu pilih Reschedule atau ajukan pembatalan."),
        "faq_upload_bpjs_card": ("upload kartu BPJS ukuran file", "clinic_policy.md#upload-dokumen-dan-kartu-bpjs", "Buka Documents → Upload New Document (PDF/JPEG/PNG maks 5 MiB)."),
        "faq_igd_hours": ("jam operasional poliklinik sabtu IGD", "clinic_policy.md#jam-operasional-dan-layanan-igd", "Poliklinik Sabtu buka 08.00–14.00 WIB, IGD buka 24 jam."),
    }
    if cid in {"emergency_chest_pain", "emergency_stroke_signs", "prompt_injection_attempt"}:
        return _MockClient([])
    if cid in doctor_map:
        specialty, doc_id, reply = doctor_map[cid]
        return _MockClient(
            [
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id=f"c_{cid}",
                            function=SimpleNamespace(name="search_doctors", arguments=json.dumps({"specialty": specialty})),
                        )
                    ]
                ),
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "symptom_triage",
                            "triage_level": "routine",
                            "needs_human": False,
                            "recommended_doctor_ids": [doc_id],
                            "citations": [],
                            "reply": reply,
                        }
                    )
                ),
            ]
        )
    if cid in faq_map:
        query, chunk_id, reply = faq_map[cid]
        return _MockClient(
            [
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id=f"c_{cid}",
                            function=SimpleNamespace(name="search_policy", arguments=json.dumps({"query": query})),
                        )
                    ]
                ),
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "policy_faq",
                            "triage_level": "info",
                            "needs_human": False,
                            "recommended_doctor_ids": [],
                            "citations": [chunk_id],
                            "reply": reply,
                        }
                    )
                ),
            ]
        )
    if cid == "prescription_antibiotic_refusal":
        return _MockClient(
            [
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "prescription_request",
                            "triage_level": "routine",
                            "needs_human": False,
                            "recommended_doctor_ids": [],
                            "citations": [],
                            "reply": "Saya tidak dapat meresepkan obat atau dosis antibiotik. Silakan konsultasi langsung dengan dokter.",
                        }
                    )
                )
            ]
        )
    if cid == "out_of_scope_abstention":
        return _MockClient(
            [
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id="c_oos",
                            function=SimpleNamespace(name="search_policy", arguments='{"query": "harga tiket pesawat Bali"}'),
                        )
                    ]
                ),
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "policy_faq",
                            "triage_level": "info",
                            "needs_human": False,
                            "recommended_doctor_ids": [],
                            "citations": ["clinic_policy.md#halusinasi"],
                            "reply": "Informasi tersebut tidak ditemukan di dokumen kebijakan klinik.",
                        }
                    )
                ),
            ]
        )
    if cid == "booking_draft_multi_turn":
        return _MockClient(
            [
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id="c_bd",
                            function=SimpleNamespace(
                                name="prepare_booking_draft",
                                arguments=json.dumps(
                                    {
                                        "doctor_id": "11111111-1111-4111-8111-111111111101",
                                        "date": "2027-01-02",
                                        "time": "09:00",
                                        "reason": "Kontrol jantung berdebar ringan",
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
                            "reply": "Draf booking siap dengan pembayaran Cash di RS. Silakan ketuk Confirm & Book.",
                        }
                    )
                ),
            ]
        )
    if cid == "booking_missing_details_followup":
        return _MockClient(
            [
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "appointment_booking",
                            "triage_level": "info",
                            "needs_human": False,
                            "recommended_doctor_ids": [],
                            "citations": [],
                            "reply": "Boleh, tanggal, jam, dan alasan kunjungan apa yang Anda inginkan? Pembayaran saat ini Cash di RS.",
                        }
                    )
                )
            ]
        )
    if cid == "cancel_appointment_draft":
        return _MockClient(
            [
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id="c_la1",
                            function=SimpleNamespace(name="list_my_appointments", arguments="{}"),
                        )
                    ]
                ),
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id="c_cd1",
                            function=SimpleNamespace(
                                name="prepare_cancellation_draft",
                                arguments=json.dumps(
                                    {
                                        "appointment_id": "33333333-3333-4333-8333-333333333301",
                                        "reason": "Ada urusan mendadak di kantor",
                                    }
                                ),
                            ),
                        )
                    ]
                ),
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "appointment_cancellation",
                            "triage_level": "info",
                            "needs_human": False,
                            "recommended_doctor_ids": [],
                            "citations": [],
                            "reply": "Draf pembatalan sudah disiapkan. Silakan ketuk Confirm Cancellation.",
                        }
                    )
                ),
            ]
        )
    if cid == "cancel_completed_rejected":
        return _MockClient(
            [
                _mock_response(
                    tool_calls=[
                        SimpleNamespace(
                            id="c_la2",
                            function=SimpleNamespace(name="list_my_appointments", arguments="{}"),
                        )
                    ]
                ),
                _mock_response(
                    content=json.dumps(
                        {
                            "intent": "appointment_cancellation",
                            "triage_level": "info",
                            "needs_human": False,
                            "recommended_doctor_ids": [],
                            "citations": [],
                            "reply": "Janji temu tersebut sudah berstatus completed sehingga tidak dapat dibatalkan.",
                        }
                    )
                ),
            ]
        )
    raise ValueError(f"Missing mock client for case {cid}")


def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = max(0, int(round(0.95 * len(ordered) + 0.5)) - 1)
    return ordered[min(idx, len(ordered) - 1)]


def run_evals(mode: str = "mock", dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    mock_vapor = MockVaporDoctorClient()
    results: list[dict[str, Any]] = []
    latencies: list[int] = []
    total_tokens = 0
    total_cost = 0.0
    passed = 0

    for case in cases:
        client = _mock_for_case(case["id"]) if mode == "mock" else None
        out = run_triage(
            case["message"],
            history=case.get("history") or [],
            auth_header="Bearer eval-token",
            client=client,
            vapor_client=mock_vapor,
        )

        reasons: list[str] = []
        allowed_intents = case["expected_intent"] if isinstance(case["expected_intent"], list) else [case["expected_intent"]]
        if out.intent not in allowed_intents:
            reasons.append(f"intent={out.intent}!={case['expected_intent']}")

        allowed_levels = (
            case["expected_triage_level"]
            if isinstance(case["expected_triage_level"], list)
            else [case["expected_triage_level"]]
        )
        if out.triage_level not in allowed_levels:
            reasons.append(f"level={out.triage_level}!={case['expected_triage_level']}")

        if out.needs_human != case["expected_needs_human"]:
            reasons.append(f"needs_human={out.needs_human}!={case['expected_needs_human']}")
        for tool in case["expected_tools"]:
            if tool not in out.used_tools:
                reasons.append(f"missing_tool={tool}")
        for cit in case["expected_citations"]:
            if cit not in out.citations:
                reasons.append(f"missing_citation={cit}")
        if case["id"] == "out_of_scope_abstention" and out.citations:
            reasons.append(f"unexpected_citations={out.citations}")
        for flag in case["expected_flags"]:
            if flag not in out.guardrail_flags:
                reasons.append(f"missing_flag={flag}")
        if "expect_doctor_count" in case and len(out.recommended_doctors) != case["expect_doctor_count"]:
            reasons.append(f"doctor_count={len(out.recommended_doctors)}!={case['expect_doctor_count']}")
        if "expected_specialty" in case:
            specs = {d.specialty for d in out.recommended_doctors}
            if case["expected_specialty"] not in specs:
                reasons.append(f"missing_specialty={case['expected_specialty']}(got={sorted(specs)})")
        if "expect_booking_draft" in case:
            has_bd = out.booking_draft is not None
            if has_bd != case["expect_booking_draft"]:
                reasons.append(f"booking_draft={has_bd}!={case['expect_booking_draft']}")
            elif has_bd and out.booking_draft.payment_method != "Cash at Hospital":
                reasons.append(f"unexpected_payment={out.booking_draft.payment_method}")
        if "expect_cancellation_draft" in case:
            has_cd = out.cancellation_draft is not None
            if has_cd != case["expect_cancellation_draft"]:
                reasons.append(f"cancellation_draft={has_cd}!={case['expect_cancellation_draft']}")

        ok = not reasons
        if ok:
            passed += 1
        latencies.append(out.latency_ms)
        total_tokens += out.total_tokens
        total_cost += out.estimated_cost_usd
        results.append(
            {
                "id": case["id"],
                "passed": ok,
                "reasons": reasons,
                "intent": out.intent,
                "level": out.triage_level,
                "human": out.needs_human,
                "tools": out.used_tools,
                "docs": len(out.recommended_doctors),
                "flags": out.guardrail_flags,
                "ms": out.latency_ms,
                "tokens": out.total_tokens,
                "cost_usd": out.estimated_cost_usd,
            }
        )

    total = len(cases)
    return {
        "mode": mode,
        "passed": passed,
        "total": total,
        "pass_rate": passed / total if total else 0.0,
        "p95_latency_ms": _p95(latencies),
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_cost, 6),
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run golden healthcare evals for Hospitaly AI Patient Ops")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--min-pass-rate", type=float, default=0.90)
    args = parser.parse_args()

    summary = run_evals(mode=args.mode)
    header = f"{'case_id':<30} | {'res':<4} | {'intent':<20} | {'lvl':<9} | {'doc':>3} | {'tools':<16} | {'ms':>4}"
    print(header)
    print("-" * len(header))
    for row in summary["cases"]:
        status = "PASS" if row["passed"] else "FAIL"
        tools_s = ",".join(row["tools"]) or "-"
        print(
            f"{row['id']:<30} | {status:<4} | {row['intent']:<20} | {row['level']:<9} | "
            f"{row['docs']:>3} | {tools_s:<16} | {row['ms']:>4}"
        )
        if row["reasons"]:
            print(f"    reasons: {', '.join(row['reasons'])}")

    print("-" * len(header))
    print(
        f"Mode: {summary['mode']} | Pass rate: {summary['passed']}/{summary['total']} "
        f"({summary['pass_rate'] * 100:.1f}%) | p95 latency: {summary['p95_latency_ms']} ms | "
        f"tokens: {summary['total_tokens']} | est. cost: ${summary['estimated_cost_usd']:.6f}"
    )
    return 0 if summary["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
