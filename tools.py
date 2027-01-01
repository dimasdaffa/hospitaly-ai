"""Tool schemas and read-only dispatcher for Hospitaly AI Patient Ops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag import search_policy
from vapor_client import DoctorDirectoryClient

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": (
                "Cari kebijakan RS Permata Sehat, FAQ aplikasi Hospitaly, BPJS, jadwal IGD/poli, "
                "aturan reschedule/pembatalan, upload dokumen, dan panduan poli."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Kata kunci kebijakan atau pertanyaan pasien dalam bahasa Indonesia.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Jumlah maksimum chunk kebijakan yang dikembalikan (default 3).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_doctors",
            "description": (
                "Cari dokter aktif RS Permata Sehat langsung dari REST API Vapor beserta spesialisasi, "
                "tarif, dan slot tersedia terdekat. Gunakan selalu saat pasien menanyakan rekomendasi dokter atau keluhan gejala."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Nama dokter atau kata kunci spesialisasi (opsional).",
                    },
                    "specialty": {
                        "type": "string",
                        "description": (
                            "Nama spesialisasi persis di direktori (mis. Cardiology, Pediatrics, "
                            "Dermatology, Neurology, Internal Medicine, General Medicine, ENT)."
                        ),
                    },
                    "available_only": {
                        "type": "boolean",
                        "description": "Jika true, hanya tampilkan dokter dengan slot tersedia.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_doctor_availability",
            "description": "Cek slot jadwal tersedia untuk satu dokter berdasarkan doctor_id UUID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {"type": "string", "description": "UUID dokter dari hasil search_doctors."},
                    "from_date": {"type": "string", "description": "Tanggal mulai format YYYY-MM-DD."},
                    "to_date": {"type": "string", "description": "Tanggal akhir format YYYY-MM-DD (maks 31 hari)."},
                },
                "required": ["doctor_id", "from_date", "to_date"],
            },
        },
    },
]


def tool_dedup_key(name: str, args: dict[str, Any]) -> str:
    """Stable deduplication key so identical tool calls are not executed twice in one turn."""
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"


def execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    auth_header: str,
    vapor_client: DoctorDirectoryClient,
    docs_dir: Path | None = None,
) -> dict[str, Any]:
    """Dispatch a single read-only tool call with strict argument validation."""
    if name == "search_policy":
        query = str(args.get("query", "")).strip()
        if not query:
            return {"found": False, "results": [], "error": "Missing query"}
        top_k = int(args.get("top_k", 3))
        return search_policy(query=query, top_k=max(1, min(top_k, 5)), docs_dir=docs_dir)

    if name == "search_doctors":
        return vapor_client.search_doctors(
            auth_header,
            query=args.get("query"),
            specialty=args.get("specialty"),
            available_only=bool(args.get("available_only", False)),
        )

    if name == "check_doctor_availability":
        doctor_id = str(args.get("doctor_id", "")).strip()
        from_date = str(args.get("from_date", "")).strip()
        to_date = str(args.get("to_date", "")).strip()
        if not (doctor_id and from_date and to_date):
            return {"found": False, "error": "doctor_id, from_date, and to_date are required", "slots": []}
        return vapor_client.get_doctor_availability(
            auth_header,
            doctor_id=doctor_id,
            from_date=from_date,
            to_date=to_date,
        )

    return {"found": False, "error": f"Unknown tool: {name}"}
