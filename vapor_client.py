"""Read-only HTTP client for Swift Vapor doctor, availability, and appointment APIs (JWT passthrough)."""

from __future__ import annotations

import os
from typing import Any, Protocol

import httpx

CANCELLABLE_STATUSES = frozenset({"pending", "approved"})


def _normalize_doctor(raw: dict[str, Any]) -> dict[str, Any]:
    practice = raw.get("practice") if isinstance(raw.get("practice"), dict) else {}
    next_avail = raw.get("nextAvailable") if isinstance(raw.get("nextAvailable"), dict) else {}
    return {
        "id": str(raw.get("id", "")),
        "user_id": str(raw.get("userId", "")),
        "name": str(raw.get("name", "")),
        "specialty": str(raw.get("specialty", "")),
        "rating": float(raw.get("rating") or 0.0),
        "experience": int(raw.get("experience") or 0),
        "avatar_url": raw.get("avatarURL"),
        "fee": int(practice["fee"]) if practice.get("fee") is not None else None,
        "currency": practice.get("currency") or "IDR",
        "next_available_date": next_avail.get("date"),
        "next_available_time": next_avail.get("time"),
    }


def _normalize_appointment(raw: dict[str, Any]) -> dict[str, Any]:
    doctor = raw.get("doctor") if isinstance(raw.get("doctor"), dict) else {}
    status = str(raw.get("status", ""))
    return {
        "id": str(raw.get("id", "")),
        "reference_number": str(raw.get("referenceNumber") or f"REF-{raw.get('id', '')}"),
        "doctor_id": str(raw.get("doctorId") or doctor.get("id") or ""),
        "doctor_name": str(doctor.get("name") or "Doctor"),
        "specialty": str(doctor.get("specialty") or ""),
        "date": str(raw.get("date", "")),
        "time": str(raw.get("time", "")),
        "reason": str(raw.get("reason", "")),
        "status": status,
        "can_cancel": status in CANCELLABLE_STATUSES,
    }


class DoctorDirectoryClient(Protocol):
    def search_doctors(
        self,
        auth_header: str,
        *,
        query: str | None = None,
        specialty: str | None = None,
        available_only: bool = False,
        limit: int = 5,
    ) -> dict[str, Any]: ...

    def get_doctor(self, auth_header: str, *, doctor_id: str) -> dict[str, Any] | None: ...

    def get_doctor_availability(
        self,
        auth_header: str,
        *,
        doctor_id: str,
        from_date: str,
        to_date: str,
    ) -> dict[str, Any]: ...

    def list_appointments(
        self,
        auth_header: str,
        *,
        status: str | None = None,
    ) -> dict[str, Any]: ...


class VaporDoctorClient:
    """Calls Swift Vapor REST APIs using the patient's Bearer JWT (zero direct DB access)."""

    def __init__(self, base_url: str | None = None, timeout: float = 8.0) -> None:
        raw_url = base_url or os.getenv("VAPOR_API_BASE_URL", "http://127.0.0.1:8081")
        self.base_url = raw_url.rstrip("/")
        self.timeout = timeout

    def search_doctors(
        self,
        auth_header: str,
        *,
        query: str | None = None,
        specialty: str | None = None,
        available_only: bool = False,
        limit: int = 5,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": 1, "limit": max(1, min(limit, 10))}
        if query:
            params["q"] = query
        if specialty:
            params["specialty"] = specialty
        if available_only:
            params["available"] = "true"

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    f"{self.base_url}/api/doctors/directory",
                    params=params,
                    headers={"Authorization": auth_header},
                )
            if resp.status_code == 401:
                return {"found": False, "error": "Unauthorized: invalid or expired patient token.", "doctors": []}
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            return {"found": False, "error": f"Failed to reach Vapor API: {exc}", "doctors": []}

        raw_doctors = payload.get("doctors") or []
        specialties = payload.get("specialties") or []
        doctors = [_normalize_doctor(doc) for doc in raw_doctors if isinstance(doc, dict)]
        return {
            "found": bool(doctors),
            "total": int(payload.get("total", len(doctors))),
            "specialties": specialties,
            "doctors": doctors,
        }

    def get_doctor(self, auth_header: str, *, doctor_id: str) -> dict[str, Any] | None:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    f"{self.base_url}/api/doctors/{doctor_id}",
                    headers={"Authorization": auth_header},
                )
            if resp.status_code in {401, 404}:
                return None
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError:
            return None
        return _normalize_doctor(payload) if isinstance(payload, dict) else None

    def get_doctor_availability(
        self,
        auth_header: str,
        *,
        doctor_id: str,
        from_date: str,
        to_date: str,
    ) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    f"{self.base_url}/api/doctors/{doctor_id}/availability",
                    params={"from": from_date, "to": to_date},
                    headers={"Authorization": auth_header},
                )
            if resp.status_code == 401:
                return {"found": False, "error": "Unauthorized: invalid or expired patient token.", "slots": []}
            if resp.status_code == 404:
                return {"found": False, "error": "Doctor not found.", "slots": []}
            resp.raise_for_status()
            raw_slots = resp.json()
        except httpx.HTTPError as exc:
            return {"found": False, "error": f"Failed to fetch availability: {exc}", "slots": []}

        available = [s for s in raw_slots if isinstance(s, dict) and s.get("available")]
        return {
            "found": bool(available),
            "doctor_id": doctor_id,
            "slots": available[:12],
        }

    def list_appointments(
        self,
        auth_header: str,
        *,
        status: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if status:
            params["status"] = status
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    f"{self.base_url}/api/appointments",
                    params=params,
                    headers={"Authorization": auth_header},
                )
            if resp.status_code == 401:
                return {"found": False, "error": "Unauthorized: invalid or expired patient token.", "appointments": []}
            resp.raise_for_status()
            raw_items = resp.json()
        except httpx.HTTPError as exc:
            return {"found": False, "error": f"Failed to fetch appointments: {exc}", "appointments": []}

        items = [_normalize_appointment(item) for item in raw_items if isinstance(item, dict)]
        return {"found": bool(items), "total": len(items), "appointments": items[:10]}


_DEMO_DOCTORS: list[dict[str, Any]] = [
    {
        "id": "11111111-1111-4111-8111-111111111101",
        "userId": "22222222-2222-4222-8222-222222222201",
        "name": "dr. Aris Pratama, Sp.JP",
        "specialty": "Cardiology",
        "rating": 4.9,
        "experience": 12,
        "avatarURL": None,
        "practice": {"fee": 250000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-02", "time": "09:00"},
    },
    {
        "id": "11111111-1111-4111-8111-111111111102",
        "userId": "22222222-2222-4222-8222-222222222202",
        "name": "dr. Nadia Kusuma, Sp.A",
        "specialty": "Pediatrics",
        "rating": 4.8,
        "experience": 9,
        "avatarURL": None,
        "practice": {"fee": 200000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-02", "time": "10:30"},
    },
    {
        "id": "11111111-1111-4111-8111-111111111103",
        "userId": "22222222-2222-4222-8222-222222222203",
        "name": "dr. Rani Wijaya, Sp.KK",
        "specialty": "Dermatology",
        "rating": 4.9,
        "experience": 8,
        "avatarURL": None,
        "practice": {"fee": 195000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-03", "time": "13:00"},
    },
    {
        "id": "11111111-1111-4111-8111-111111111104",
        "userId": "22222222-2222-4222-8222-222222222204",
        "name": "dr. Bima Santoso, Sp.S",
        "specialty": "Neurology",
        "rating": 4.7,
        "experience": 11,
        "avatarURL": None,
        "practice": {"fee": 240000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-02", "time": "14:00"},
    },
    {
        "id": "11111111-1111-4111-8111-111111111105",
        "userId": "22222222-2222-4222-8222-222222222205",
        "name": "dr. Sari Lestari, Sp.PD",
        "specialty": "Internal Medicine",
        "rating": 4.8,
        "experience": 10,
        "avatarURL": None,
        "practice": {"fee": 210000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-02", "time": "08:30"},
    },
    {
        "id": "11111111-1111-4111-8111-111111111106",
        "userId": "22222222-2222-4222-8222-222222222206",
        "name": "dr. Hendra Gunawan",
        "specialty": "General Medicine",
        "rating": 4.7,
        "experience": 6,
        "avatarURL": None,
        "practice": {"fee": 125000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-02", "time": "08:00"},
    },
    {
        "id": "11111111-1111-4111-8111-111111111107",
        "userId": "22222222-2222-4222-8222-222222222207",
        "name": "dr. Maya Putri, Sp.THT-KL",
        "specialty": "ENT",
        "rating": 4.8,
        "experience": 7,
        "avatarURL": None,
        "practice": {"fee": 185000, "currency": "IDR"},
        "nextAvailable": {"date": "2027-01-03", "time": "09:30"},
    },
]

_DEMO_APPOINTMENTS: list[dict[str, Any]] = [
    {
        "id": "33333333-3333-4333-8333-333333333301",
        "referenceNumber": "REF-33333333-3333-4333-8333-333333333301",
        "doctorId": "11111111-1111-4111-8111-111111111101",
        "doctor": {"id": "11111111-1111-4111-8111-111111111101", "name": "dr. Aris Pratama, Sp.JP", "specialty": "Cardiology"},
        "date": "2027-01-05",
        "time": "10:00",
        "reason": "Kontrol jantung rutin",
        "status": "approved",
    },
    {
        "id": "33333333-3333-4333-8333-333333333302",
        "referenceNumber": "REF-33333333-3333-4333-8333-333333333302",
        "doctorId": "11111111-1111-4111-8111-111111111102",
        "doctor": {"id": "11111111-1111-4111-8111-111111111102", "name": "dr. Nadia Kusuma, Sp.A", "specialty": "Pediatrics"},
        "date": "2026-12-20",
        "time": "09:00",
        "reason": "Pemeriksaan demam anak",
        "status": "completed",
    },
]


class MockVaporDoctorClient:
    """In-memory RS Permata Sehat directory and appointments for offline tests and golden evals."""

    def __init__(
        self,
        doctors: list[dict[str, Any]] | None = None,
        appointments: list[dict[str, Any]] | None = None,
    ) -> None:
        self._doctors = doctors if doctors is not None else _DEMO_DOCTORS
        self._appointments = appointments if appointments is not None else _DEMO_APPOINTMENTS

    def search_doctors(
        self,
        auth_header: str,
        *,
        query: str | None = None,
        specialty: str | None = None,
        available_only: bool = False,
        limit: int = 5,
    ) -> dict[str, Any]:
        specialties = sorted({d["specialty"] for d in self._doctors})
        q = (query or "").strip().lower()
        sp = (specialty or "").strip().lower()

        matched: list[dict[str, Any]] = []
        for raw in self._doctors:
            if q and q not in raw["name"].lower() and q not in raw["specialty"].lower():
                continue
            if sp and raw["specialty"].lower() != sp:
                continue
            if available_only and not raw.get("nextAvailable"):
                continue
            matched.append(_normalize_doctor(raw))

        return {
            "found": bool(matched),
            "total": len(matched),
            "specialties": specialties,
            "doctors": matched[:limit],
        }

    def get_doctor(self, auth_header: str, *, doctor_id: str) -> dict[str, Any] | None:
        for raw in self._doctors:
            if raw["id"] == doctor_id:
                return _normalize_doctor(raw)
        return None

    def get_doctor_availability(
        self,
        auth_header: str,
        *,
        doctor_id: str,
        from_date: str,
        to_date: str,
    ) -> dict[str, Any]:
        for raw in self._doctors:
            if raw["id"] == doctor_id:
                na = raw.get("nextAvailable")
                if not na:
                    return {"found": False, "doctor_id": doctor_id, "slots": []}
                # Return a few realistic 30-min slots on the requested date for draft validation tests.
                slot_date = from_date if from_date == to_date else na["date"]
                base_time = na["time"]
                slots = [
                    {"date": slot_date, "time": base_time, "endTime": "09:30", "available": True},
                    {"date": slot_date, "time": "10:00", "endTime": "10:30", "available": True},
                    {"date": slot_date, "time": "10:30", "endTime": "11:00", "available": True},
                ]
                return {"found": True, "doctor_id": doctor_id, "slots": slots}
        return {"found": False, "error": "Doctor not found.", "slots": []}

    def list_appointments(
        self,
        auth_header: str,
        *,
        status: str | None = None,
    ) -> dict[str, Any]:
        items = [_normalize_appointment(raw) for raw in self._appointments]
        if status:
            items = [i for i in items if i["status"] == status]
        return {"found": bool(items), "total": len(items), "appointments": items}
