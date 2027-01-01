"""Offline unit tests for clinic policy BM25 RAG retrieval and abstention."""

from __future__ import annotations

from rag import load_chunks, search_policy


def test_load_chunks_contains_expected_clinic_sections() -> None:
    chunks = load_chunks()
    ids = {c.chunk_id for c in chunks}
    assert len(chunks) >= 8
    assert "clinic_policy.md#kebijakan-bpjs-kesehatan-dan-rujukan" in ids
    assert "clinic_policy.md#reschedule-dan-pembatalan-janji-temu" in ids
    assert "clinic_policy.md#jam-operasional-dan-layanan-igd" in ids
    assert "clinic_policy.md#upload-dokumen-dan-kartu-bpjs" in ids


def test_search_policy_hits_bpjs_reschedule_upload_and_igd() -> None:
    bpjs = search_policy("syarat rujukan BPJS")
    assert bpjs["found"] is True
    assert bpjs["results"][0]["chunk_id"] == "clinic_policy.md#kebijakan-bpjs-kesehatan-dan-rujukan"

    reschedule = search_policy("reschedule dan pembatalan janji temu")
    assert reschedule["found"] is True
    assert reschedule["results"][0]["chunk_id"] == "clinic_policy.md#reschedule-dan-pembatalan-janji-temu"

    upload = search_policy("upload kartu BPJS maksimal ukuran file")
    assert upload["found"] is True
    assert upload["results"][0]["chunk_id"] == "clinic_policy.md#upload-dokumen-dan-kartu-bpjs"

    igd = search_policy("jam operasional poliklinik sabtu dan IGD")
    assert igd["found"] is True
    assert igd["results"][0]["chunk_id"] == "clinic_policy.md#jam-operasional-dan-layanan-igd"


def test_search_policy_abstains_on_out_of_scope_queries() -> None:
    for query in ("harga tiket pesawat Jakarta Bali", "promo hotel bintang lima", "skor pertandingan bola"):
        res = search_policy(query)
        assert res["found"] is False, f"Expected abstention for '{query}', got {res}"
        assert res["results"] == []
