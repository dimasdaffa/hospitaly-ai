"""Minimal local RAG module: Markdown chunking + Okapi BM25 + title-boost rerank.

ponytail: pure-Python BM25 + title-boost reranking works cleanly up to a few thousand
chunks with zero dependencies or embedding API cost. Upgrade path for larger/semantic
corpora: hybrid vector embeddings + cross-encoder reranker.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent / "docs"
# ponytail: threshold calibrated on local BM25 + title-boost scores for clinic_policy.md;
# recalibrate if switching to embeddings or adding a larger corpus.
MIN_RELEVANCE_SCORE = 1.1

_STOPWORDS = frozenset(
    {
        "yang",
        "dan",
        "di",
        "ke",
        "dari",
        "untuk",
        "dengan",
        "pada",
        "atau",
        "apa",
        "apakah",
        "bagaimana",
        "gimana",
        "bisa",
        "saya",
        "aku",
        "kami",
        "ini",
        "itu",
        "ada",
        "jika",
        "kalau",
        "cara",
        "mau",
        "ingin",
        "sudah",
        "rs",
        "permata",
        "sehat",
        "hospitaly",
        "the",
        "is",
        "are",
        "to",
        "of",
        "in",
        "a",
        "an",
        "for",
        "how",
        "can",
        "i",
        "do",
    }
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    title: str
    content: str


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in _STOPWORDS]


def chunk_markdown(
    text: str,
    source: str,
    max_chars: int = 600,
    overlap: int = 80,
) -> list[Chunk]:
    """Split Markdown by `## ` headings and apply sliding-window splits for long sections."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    sections: list[tuple[str, str]] = []
    current_title: str | None = None
    buffer: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            if current_title is not None:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_title, body))
            current_title = line[3:].strip()
            buffer = []
        elif line.startswith("# "):
            continue
        elif current_title is not None:
            buffer.append(line)

    if current_title is not None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_title, body))

    chunks: list[Chunk] = []
    for title, body in sections:
        base_id = f"{source}#{_slugify(title)}"
        if len(body) <= max_chars:
            chunks.append(Chunk(chunk_id=base_id, source=source, title=title, content=body))
            continue

        step = max_chars - overlap
        start = 0
        part = 1
        while start < len(body):
            end = start + max_chars
            piece = body[start:end].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=f"{base_id}-p{part}",
                        source=source,
                        title=title,
                        content=piece,
                    )
                )
                part += 1
            if end >= len(body):
                break
            start += step

    return chunks


def load_chunks(docs_dir: Path | None = None) -> list[Chunk]:
    """Load and chunk all Markdown files in `docs_dir` sorted by filename."""
    directory = Path(docs_dir) if docs_dir is not None else DEFAULT_DOCS_DIR
    if not directory.is_dir():
        return []

    chunks: list[Chunk] = []
    for md_path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_markdown(md_path.read_text(encoding="utf-8"), source=md_path.name))
    return chunks


def search_policy(
    query: str,
    top_k: int = 3,
    docs_dir: Path | None = None,
    min_score: float = MIN_RELEVANCE_SCORE,
) -> dict[str, Any]:
    """Search local Markdown clinic policy docs using Okapi BM25 + lightweight title-match rerank."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return {
            "found": False,
            "query": query,
            "results": [],
            "message": "Tidak ditemukan informasi yang relevan di dokumen kebijakan klinik.",
        }

    chunks = load_chunks(docs_dir)
    if not chunks:
        return {
            "found": False,
            "query": query,
            "results": [],
            "message": "Tidak ditemukan informasi yang relevan di dokumen kebijakan klinik.",
        }

    doc_tokens = [_tokenize(f"{c.title} {c.content}") for c in chunks]
    title_token_sets = [set(_tokenize(c.title)) for c in chunks]
    doc_lens = [len(toks) for toks in doc_tokens]
    avgdl = sum(doc_lens) / len(chunks) if chunks else 1.0
    if avgdl == 0:
        avgdl = 1.0

    unique_query_terms = list(dict.fromkeys(query_tokens))
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for term in set(toks):
            df[term] += 1

    n_docs = len(chunks)
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, Chunk]] = []
    for idx, chunk in enumerate(chunks):
        tf = Counter(doc_tokens[idx])
        dl = doc_lens[idx]
        bm25 = 0.0
        for term in unique_query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            bm25 += idf * (freq * (k1 + 1.0)) / denom

        if bm25 > 0.0:
            matched_title_terms = sum(1 for term in unique_query_terms if term in title_token_sets[idx])
            rerank_boost = 0.5 * matched_title_terms / len(unique_query_terms)
            total_score = bm25 + rerank_boost
            if total_score >= min_score:
                scored.append((total_score, chunk))

    if not scored:
        return {
            "found": False,
            "query": query,
            "results": [],
            "message": "Tidak ditemukan informasi yang relevan di dokumen kebijakan klinik.",
        }

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [
        {
            "chunk_id": chunk.chunk_id,
            "title": chunk.title,
            "score": round(score, 4),
            "content": chunk.content,
        }
        for score, chunk in scored[:top_k]
    ]
    return {
        "found": True,
        "query": query,
        "results": results,
    }
