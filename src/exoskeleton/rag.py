"""Minimal, incremental Hybrid RAG (SQLite FTS5 BM25 + optional dense RRF).

Works offline with SQLite FTS5 alone, and automatically fuses cosine dense
similarity via Reciprocal Rank Fusion (RRF) when an embedding function is
provided. Reuses cached vectors by chunk SHA-256 hash so unchanged text costs $0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

EmbedFn = Callable[[list[str]], list[list[float]]]

_UNICODE_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}
_LIGATURE_RE = re.compile("|".join(re.escape(k) for k in _UNICODE_LIGATURES))
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{1,}")


def normalize_ligatures(text: str) -> str:
    """Expand standard Unicode typographic ligatures often emitted by PDF extractors."""
    return _LIGATURE_RE.sub(lambda m: _UNICODE_LIGATURES[m.group(0)], text)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_file_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt", ".rst"):
        return normalize_ligatures(path.read_text(encoding="utf-8", errors="ignore"))
    if suffix == ".pdf":
        # Prefer PyMuPDF (fitz) if installed, else pypdf; fail clearly if neither is available.
        try:
            import fitz  # type: ignore

            doc = fitz.open(path)
            pages = [page.get_text("text") for page in doc]
            doc.close()
            return normalize_ligatures("\n\n".join(pages))
        except ImportError:
            pass
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return normalize_ligatures("\n\n".join(pages))
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot extract PDF '{path.name}': install 'pymupdf' or 'pypdf'."
            ) from exc
    return ""


def chunk_text(text: str, chunk_words: int = 320, overlap_words: int = 60) -> list[str]:
    """Split text into overlapping word windows preserving readability."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


def make_openai_embed_fn(
    model: str = "text-embedding-3-large",
    api_key: str | None = None,
    batch_size: int = 128,
) -> EmbedFn:
    """Create a lazy OpenAI embedding callable (requires `openai` package)."""
    key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI embeddings.")
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install optional dependency 'openai' to use OpenAI embeddings.") from exc

    client = OpenAI(api_key=key, max_retries=4, timeout=60.0)

    def _embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=model, input=batch)
            out.extend([list(item.embedding) for item in resp.data])
        return out

    return _embed


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class HybridRAG:
    """Incremental SQLite FTS5 + SHA-256 cached dense embedding index."""

    def __init__(self, index_dir: Path | str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.index_dir / "corpus.sqlite"
        self.emb_cache_path = self.index_dir / "embeddings_cache.json"
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                n_chunks INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                chunk_sha256 TEXT NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='chunk_id'
            );
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, text) VALUES (new.chunk_id, new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, text)
                VALUES('delete', old.chunk_id, old.text);
            END;
            """
        )
        self.conn.commit()

    def _load_emb_cache(self) -> dict[str, list[float]]:
        if not self.emb_cache_path.exists():
            return {}
        return json.loads(self.emb_cache_path.read_text(encoding="utf-8"))

    def _save_emb_cache(self, cache: dict[str, list[float]]) -> None:
        self.emb_cache_path.write_text(json.dumps(cache), encoding="utf-8")

    def index_paths(
        self,
        paths: Sequence[Path | str],
        embed_fn: EmbedFn | None = None,
        chunk_words: int = 320,
        overlap_words: int = 60,
        extensions: tuple[str, ...] = (".md", ".txt", ".pdf"),
    ) -> dict[str, int]:
        """Incrementally ingest files/directories, skipping unchanged files & cached chunks."""
        files: list[Path] = []
        for raw in paths:
            p = Path(raw)
            if p.is_file() and p.suffix.lower() in extensions:
                files.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in extensions:
                        files.append(child)

        existing = {
            row["doc_id"]: row["file_sha256"]
            for row in self.conn.execute("SELECT doc_id, file_sha256 FROM documents")
        }

        docs_added_or_updated = 0
        docs_skipped = 0
        for fpath in files:
            doc_id = fpath.stem
            file_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if existing.get(doc_id) == file_hash:
                docs_skipped += 1
                continue

            text = _extract_file_text(fpath)
            chunks = chunk_text(text, chunk_words=chunk_words, overlap_words=overlap_words)
            with self.conn:
                self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self.conn.execute(
                    "INSERT OR REPLACE INTO documents(doc_id, path, file_sha256, n_chunks) "
                    "VALUES (?, ?, ?, ?)",
                    (doc_id, str(fpath), file_hash, len(chunks)),
                )
                for idx, ch in enumerate(chunks):
                    self.conn.execute(
                        "INSERT INTO chunks(doc_id, chunk_idx, chunk_sha256, text) "
                        "VALUES (?, ?, ?, ?)",
                        (doc_id, idx, _sha256_text(ch), ch),
                    )
            docs_added_or_updated += 1

        chunks_embedded = 0
        chunks_reused = 0
        if embed_fn is not None:
            cache = self._load_emb_cache()
            rows = list(
                self.conn.execute("SELECT DISTINCT chunk_sha256, text FROM chunks")
            )
            missing_hashes: list[str] = []
            missing_texts: list[str] = []
            for row in rows:
                h = row["chunk_sha256"]
                if h in cache:
                    chunks_reused += 1
                else:
                    missing_hashes.append(h)
                    missing_texts.append(row["text"])
            if missing_texts:
                vecs = embed_fn(missing_texts)
                for h, v in zip(missing_hashes, vecs):
                    cache[h] = _l2_normalize(v)
                chunks_embedded = len(missing_texts)
                self._save_emb_cache(cache)

        total_chunks = int(
            self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        )
        return {
            "docs_indexed": docs_added_or_updated,
            "docs_skipped": docs_skipped,
            "total_chunks": total_chunks,
            "chunks_embedded": chunks_embedded,
            "chunks_reused": chunks_reused,
        }

    def _bm25_search(self, query: str, limit: int = 50) -> list[int]:
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens))
        rows = self.conn.execute(
            """
            SELECT c.chunk_id
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()
        return [int(r["chunk_id"]) for r in rows]

    def query(
        self,
        queries: Sequence[str] | str,
        top_k: int = 8,
        embed_fn: EmbedFn | None = None,
        rrf_k: int = 60,
        unique_docs: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve top passages using FTS5 BM25 + optional dense cosine RRF."""
        q_list = [queries] if isinstance(queries, str) else [q for q in queries if q.strip()]
        if not q_list:
            return []

        rrf_scores: dict[int, float] = defaultdict(float)
        dense_sims: dict[int, float] = {}

        # 1. Sparse BM25 over all queries
        for q in q_list:
            for rank, cid in enumerate(self._bm25_search(q, limit=max(40, top_k * 5)), start=1):
                rrf_scores[cid] += 1.0 / (rrf_k + rank)

        # 2. Optional dense cosine search if embeddings are cached + embed_fn supplied
        cache = self._load_emb_cache() if embed_fn is not None else {}
        if embed_fn is not None and cache:
            q_vecs = [_l2_normalize(v) for v in embed_fn(q_list)]
            all_chunks = list(
                self.conn.execute("SELECT chunk_id, chunk_sha256 FROM chunks")
            )
            for qv in q_vecs:
                scored: list[tuple[float, int]] = []
                for row in all_chunks:
                    cvec = cache.get(row["chunk_sha256"])
                    if cvec is not None:
                        sim = _dot(qv, cvec)
                        scored.append((sim, int(row["chunk_id"])))
                scored.sort(reverse=True)
                for rank, (sim, cid) in enumerate(scored[: max(40, top_k * 5)], start=1):
                    rrf_scores[cid] += 1.0 / (rrf_k + rank)
                    dense_sims[cid] = max(dense_sims.get(cid, -1.0), sim)

        if not rrf_scores:
            return []

        ranked_cids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        hits: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        for cid in ranked_cids:
            row = self.conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.chunk_idx, c.text, d.path
                FROM chunks c JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.chunk_id = ?
                """,
                (cid,),
            ).fetchone()
            if row is None:
                continue
            if unique_docs and row["doc_id"] in seen_docs:
                continue
            seen_docs.add(row["doc_id"])
            hits.append(
                {
                    "chunk_id": int(row["chunk_id"]),
                    "doc_id": row["doc_id"],
                    "path": row["path"],
                    "chunk_idx": int(row["chunk_idx"]),
                    "rrf_score": round(rrf_scores[cid], 6),
                    "dense_sim": round(dense_sims[cid], 4) if cid in dense_sims else None,
                    "text": row["text"],
                }
            )
            if len(hits) >= top_k:
                break
        return hits
