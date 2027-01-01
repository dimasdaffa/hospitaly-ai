"""Tool schemas and read/validate-only dispatcher for Hospitaly AI Patient Ops V2."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from rag import search_policy
from vapor_client import DoctorDirectoryClient

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": (
                "Cari kebijakan RS Permata Sehat, FAQ aplikasi Hospitaly, BPJS, pembayaran cash, "
                "jadwal IGD/poli, aturan reschedule/pembatalan, upload dokumen, dan panduan poli."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Kata kunci kebijakan dalam bahasa Indonesia."},
                    "top_k": {"type": "integer", "description": "Maksimum chunk kebijakan (default 3)."},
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
                "Cari dokter aktif RS Permata Sehat dari REST API Vapor beserta spesialisasi, tarif IDR, "
                "dan slot tersedia terdekat."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Nama dokter atau kata kunci spesialisasi."},
                    "specialty": {
                        "type": "string",
                        "description": (
                            "Nama spesialisasi persis di direktori (Cardiology, Pediatrics, Dermatology, "
                            "Neurology, Neurosurgery, Internal Medicine, General Medicine, ENT, Orthopedics, "
                            "Ophthalmology, Obstetrics & Gynecology, Dentistry, Oncology). "
                            "Pemetaan gejala Indonesia: jantung/berdebar->Cardiology, anak->Pediatrics, "
                            "kulit/ruam->Dermatology, sakit kepala/migrain/saraf->Neurology, "
                            "telinga/hidung/tenggorokan->ENT, maag/pencernaan/diabetes->Internal Medicine, "
                            "tulang/sendi->Orthopedics, mata->Ophthalmology, kehamilan/haid->Obstetrics & Gynecology, "
                            "gigi->Dentistry, umum->General Medicine."
                        ),
                    },
                    "available_only": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_doctor_availability",
            "description": "Cek slot jadwal 30 menit yang tersedia untuk satu dokter berdasarkan doctor_id UUID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {"type": "string", "description": "UUID dokter dari search_doctors."},
                    "from_date": {"type": "string", "description": "Tanggal mulai format YYYY-MM-DD."},
                    "to_date": {"type": "string", "description": "Tanggal akhir format YYYY-MM-DD (maks 31 hari)."},
                },
                "required": ["doctor_id", "from_date", "to_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_my_appointments",
            "description": "Lihat daftar janji temu milik pasien yang sedang login (termasuk status & appointment_id).",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "description": "Filter status opsional (pending, approved, completed, cancelled, cancellation_requested).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_booking_draft",
            "description": (
                "Validasi slot dan siapkan kartu konfirmasi janji temu (Cash / Bayar di RS) agar pasien "
                "bisa tap Confirm & Book. WAJIB panggil hanya setelah doctor_id, date, time, dan reason lengkap."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {"type": "string", "description": "UUID dokter dari search_doctors."},
                    "date": {"type": "string", "description": "Tanggal janji temu format YYYY-MM-DD."},
                    "time": {"type": "string", "description": "Jam janji temu format HH:mm (24 jam)."},
                    "reason": {"type": "string", "description": "Alasan kunjungan singkat (maks 255 karakter)."},
                    "complaints": {"type": "string", "description": "Keluhan tambahan opsional (maks 255 karakter)."},
                },
                "required": ["doctor_id", "date", "time", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_cancellation_draft",
            "description": (
                "Validasi janji temu dan siapkan kartu konfirmasi pembatalan agar pasien bisa tap Confirm Cancel. "
                "WAJIB panggil hanya setelah appointment_id (dari list_my_appointments) dan reason lengkap."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "appointment_id": {"type": "string", "description": "UUID janji temu dari list_my_appointments."},
                    "reason": {"type": "string", "description": "Alasan pembatalan (maks 255 karakter)."},
                    "note": {"type": "string", "description": "Catatan tambahan opsional (maks 255 karakter)."},
                },
                "required": ["appointment_id", "reason"],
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
    cached_doctors: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dispatch a single read/validate tool call (zero silent DB writes)."""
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

    if name == "list_my_appointments":
        status = args.get("status")
        return vapor_client.list_appointments(
            auth_header,
            status=str(status).strip() if status else None,
        )

    if name == "prepare_booking_draft":
        doctor_id = str(args.get("doctor_id", "")).strip()
        date = str(args.get("date", "")).strip()
        time_str = str(args.get("time", "")).strip()
        reason = str(args.get("reason", "")).strip()
        complaints = str(args.get("complaints", "")).strip() or None

        if not doctor_id or not reason or not _DATE_RE.match(date) or not _TIME_RE.match(time_str):
            return {
                "ready": False,
                "error": "doctor_id, date (YYYY-MM-DD), time (HH:mm), dan reason wajib diisi dengan benar.",
            }
        if len(reason) > 255 or (complaints and len(complaints) > 255):
            return {"ready": False, "error": "Alasan/keluhan maksimal 255 karakter."}

        doctor = (cached_doctors or {}).get(doctor_id) or vapor_client.get_doctor(auth_header, doctor_id=doctor_id)
        if not doctor:
            return {"ready": False, "error": "Dokter tidak ditemukan di direktori RS Permata Sehat."}

        avail = vapor_client.get_doctor_availability(
            auth_header, doctor_id=doctor_id, from_date=date, to_date=date
        )
        slots = avail.get("slots") or []
        matching = next(
            (s for s in slots if s.get("date") == date and s.get("time") == time_str and s.get("available")),
            None,
        )
        if matching is None:
            return {
                "ready": False,
                "error": f"Slot {date} pukul {time_str} tidak tersedia untuk {doctor['name']}.",
                "available_slots": slots[:6],
            }

        return {
            "ready": True,
            "booking_draft": {
                "doctor": doctor,
                "date": date,
                "time": time_str,
                "reason": reason,
                "complaints": complaints,
                "fee": doctor.get("fee"),
                "currency": doctor.get("currency") or "IDR",
                "payment_method": "Cash at Hospital",
                "idempotency_key": str(uuid.uuid4()),
            },
        }

    if name == "prepare_cancellation_draft":
        appointment_id = str(args.get("appointment_id", "")).strip()
        reason = str(args.get("reason", "")).strip()
        note = str(args.get("note", "")).strip() or None
        if not appointment_id or not reason:
            return {"ready": False, "error": "appointment_id dan reason wajib diisi."}
        if len(reason) > 255 or (note and len(note) > 255):
            return {"ready": False, "error": "Alasan/catatan maksimal 255 karakter."}

        listed = vapor_client.list_appointments(auth_header)
        apt = next((a for a in (listed.get("appointments") or []) if a.get("id") == appointment_id), None)
        if apt is None:
            return {"ready": False, "error": "Janji temu tidak ditemukan pada akun pasien ini."}
        if not apt.get("can_cancel"):
            return {
                "ready": False,
                "error": f"Janji temu berstatus '{apt.get('status')}' tidak dapat dibatalkan.",
            }

        return {
            "ready": True,
            "cancellation_draft": {
                "appointment_id": apt["id"],
                "reference_number": apt["reference_number"],
                "doctor_name": apt["doctor_name"],
                "specialty": apt["specialty"],
                "date": apt["date"],
                "time": apt["time"],
                "current_status": apt["status"],
                "reason": reason,
                "note": note,
            },
        }

    return {"found": False, "error": f"Unknown tool: {name}"}
