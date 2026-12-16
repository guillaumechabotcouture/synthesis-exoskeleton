"""Minimal, incremental Hybrid RAG stored cleanly in a single SQLite database.

Key invariants:
  - Stable path-based `doc_id` (no filename-stem collisions across folders).
  - Embeddings stored atomically inside SQLite keyed by `(chunk_sha256, model_id)`
    with strict dimension validation (never mixes incompatible vector spaces).
  - Privacy-safe incremental embedding: only chunks belonging to documents in the
    current `index_paths()` call are sent to `embed_fn` (offline docs stay offline).
  - Read-only mode for querying fails loudly on misspelled/missing index paths.
"""

from __future__ import annotations

import array
import hashlib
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
    "\u00ad": "",  # PDF soft hyphen
}
_LIGATURE_RE = re.compile("|".join(re.escape(k) for k in _UNICODE_LIGATURES))
_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ][0-9A-Za-zÀ-ÖØ-öø-ÿ_\-]*")


def normalize_ligatures(text: str) -> str:
    """Expand standard Unicode typographic ligatures and strip PDF soft hyphens."""
    return _LIGATURE_RE.sub(lambda m: _UNICODE_LIGATURES[m.group(0)], text)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_file_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt", ".rst"):
        return normalize_ligatures(path.read_text(encoding="utf-8", errors="ignore"))
    if suffix == ".pdf":
        try:
            import fitz  # type: ignore

            with fitz.open(path) as doc:
                pages = [page.get_text("text") for page in doc]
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
            ordered = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
            out.extend([list(item.embedding) for item in ordered])
        return out

    return _embed


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    if not vec:
        raise ValueError("Empty embedding vector")
    vals = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("Embedding vector contains non-finite values")
    norm = math.sqrt(sum(x * x for x in vals))
    if norm <= 1e-12:
        raise ValueError("Embedding vector has zero norm")
    return [x / norm for x in vals]


def _pack_vec(vec: Sequence[float]) -> bytes:
    return array.array("f", vec).tobytes()


def _unpack_vec(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Embedding dimension mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def _make_doc_id(fpath: Path, source_root: Path | None) -> str:
    """Create a collision-free document identifier preserving relative subdirectory path."""
    resolved = fpath.resolve()
    if source_root is not None and source_root.is_dir():
        try:
            rel = resolved.relative_to(source_root.resolve())
            return f"{source_root.resolve().name}/{rel.as_posix()}"
        except ValueError:
            pass
    return resolved.as_posix()


class HybridRAG:
    """Incremental SQLite FTS5 + SQLite-stored model-scoped dense embedding index."""

    def __init__(self, index_dir: Path | str, *, read_only: bool = False):
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "corpus.sqlite"
        if read_only:
            if not self.db_path.is_file():
                raise FileNotFoundError(f"RAG index does not exist: {self.db_path}")
            self.conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            self.conn.row_factory = sqlite3.Row
        else:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path)
            self.conn.row_factory = sqlite3.Row
            self._init_schema()

    def __enter__(self) -> HybridRAG:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                source_root TEXT NOT NULL DEFAULT '',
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
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_sha256 TEXT NOT NULL,
                model_id TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL,
                PRIMARY KEY (chunk_sha256, model_id)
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

    def index_paths(
        self,
        paths: Sequence[Path | str],
        embed_fn: EmbedFn | None = None,
        *,
        embed_model_id: str = "default",
        chunk_words: int = 320,
        overlap_words: int = 60,
        extensions: tuple[str, ...] = (".md", ".txt", ".pdf"),
        prune_deleted: bool = True,
    ) -> dict[str, Any]:
        """Incrementally ingest files/dirs; embed ONLY chunks belonging to these sources."""
        file_entries: list[tuple[Path, Path | None]] = []
        source_dirs: set[str] = set()
        for raw in paths:
            p = Path(raw)
            if not p.exists():
                raise FileNotFoundError(f"RAG source path does not exist: {p}")
            if p.is_file() and p.suffix.lower() in extensions:
                file_entries.append((p, None))
            elif p.is_dir():
                rdir = str(p.resolve())
                source_dirs.add(rdir)
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in extensions:
                        file_entries.append((child, p))

        existing = {
            row["doc_id"]: row["file_sha256"]
            for row in self.conn.execute("SELECT doc_id, file_sha256 FROM documents")
        }

        docs_added_or_updated = 0
        docs_skipped = 0
        docs_pruned = 0
        extraction_errors: list[str] = []
        seen_doc_ids_by_root: dict[str, set[str]] = defaultdict(set)
        scoped_doc_ids: set[str] = set()

        for fpath, sroot in file_entries:
            doc_id = _make_doc_id(fpath, sroot)
            sroot_str = str(sroot.resolve()) if sroot is not None else ""
            scoped_doc_ids.add(doc_id)
            if sroot_str:
                seen_doc_ids_by_root[sroot_str].add(doc_id)

            raw_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
            fingerprint = f"{raw_hash}|cw={chunk_words}|ov={overlap_words}"
            if existing.get(doc_id) == fingerprint:
                docs_skipped += 1
                continue

            try:
                text = _extract_file_text(fpath)
            except Exception as exc:
                extraction_errors.append(f"{fpath.name}: {exc}")
                continue
            chunks = chunk_text(text, chunk_words=chunk_words, overlap_words=overlap_words)
            if not chunks:
                extraction_errors.append(f"{fpath.name}: extracted zero text chunks")
                continue

            with self.conn:
                self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self.conn.execute(
                    "INSERT OR REPLACE INTO documents(doc_id, path, source_root, file_sha256, n_chunks) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (doc_id, str(fpath.resolve()), sroot_str, fingerprint, len(chunks)),
                )
                for idx, ch in enumerate(chunks):
                    self.conn.execute(
                        "INSERT INTO chunks(doc_id, chunk_idx, chunk_sha256, text) "
                        "VALUES (?, ?, ?, ?)",
                        (doc_id, idx, _sha256_text(ch), ch),
                    )
            existing[doc_id] = fingerprint
            docs_added_or_updated += 1

        if prune_deleted and source_dirs:
            for rdir in source_dirs:
                stored_ids = {
                    row["doc_id"]
                    for row in self.conn.execute(
                        "SELECT doc_id FROM documents WHERE source_root = ?", (rdir,)
                    )
                }
                stale_ids = stored_ids - seen_doc_ids_by_root.get(rdir, set())
                for sid in sorted(stale_ids):
                    with self.conn:
                        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (sid,))
                        self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (sid,))
                    docs_pruned += 1

        # Privacy-safe scoped embedding: ONLY embed chunks in `scoped_doc_ids`
        chunks_embedded = 0
        chunks_reused = 0
        if embed_fn is not None and scoped_doc_ids:
            placeholders = ",".join("?" for _ in scoped_doc_ids)
            rows = list(
                self.conn.execute(
                    f"SELECT DISTINCT chunk_sha256, text FROM chunks WHERE doc_id IN ({placeholders})",
                    tuple(sorted(scoped_doc_ids)),
                )
            )
            cached = {
                row["chunk_sha256"]
                for row in self.conn.execute(
                    "SELECT chunk_sha256 FROM chunk_embeddings WHERE model_id = ?",
                    (embed_model_id,),
                )
            }
            missing_hashes: list[str] = []
            missing_texts: list[str] = []
            for row in rows:
                h = row["chunk_sha256"]
                if h in cached:
                    chunks_reused += 1
                else:
                    missing_hashes.append(h)
                    missing_texts.append(row["text"])

            if missing_texts:
                vecs = embed_fn(missing_texts)
                if len(vecs) != len(missing_hashes):
                    raise RuntimeError(
                        f"embed_fn returned {len(vecs)} vectors for {len(missing_hashes)} chunks"
                    )
                with self.conn:
                    for h, v in zip(missing_hashes, vecs):
                        nv = _l2_normalize(v)
                        self.conn.execute(
                            "INSERT OR REPLACE INTO chunk_embeddings(chunk_sha256, model_id, dim, vec) "
                            "VALUES (?, ?, ?, ?)",
                            (h, embed_model_id, len(nv), _pack_vec(nv)),
                        )
                chunks_embedded = len(missing_texts)

        total_chunks = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        return {
            "docs_indexed": docs_added_or_updated,
            "docs_skipped": docs_skipped,
            "docs_pruned": docs_pruned,
            "total_chunks": total_chunks,
            "chunks_embedded": chunks_embedded,
            "chunks_reused": chunks_reused,
            "extraction_errors": extraction_errors,
        }

    def _bm25_search(self, query: str, limit: int = 80) -> list[int]:
        tokens = _FTS_TOKEN_RE.findall(normalize_ligatures(query))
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
        *,
        embed_model_id: str = "default",
        rrf_k: int = 60,
        unique_docs: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve top passages using FTS5 BM25 + optional model-matched dense RRF."""
        q_list = [queries] if isinstance(queries, str) else [q for q in queries if q.strip()]
        if not q_list:
            return []

        rrf_scores: dict[int, float] = defaultdict(float)
        dense_sims: dict[int, float] = {}
        cand_limit = max(80, top_k * 10)

        for q in q_list:
            for rank, cid in enumerate(self._bm25_search(q, limit=cand_limit), start=1):
                rrf_scores[cid] += 1.0 / (rrf_k + rank)

        if embed_fn is not None:
            q_vecs = [_l2_normalize(v) for v in embed_fn(q_list)]
            q_dim = len(q_vecs[0])
            emb_rows = list(
                self.conn.execute(
                    """
                    SELECT c.chunk_id, e.dim, e.vec
                    FROM chunks c
                    JOIN chunk_embeddings e
                      ON c.chunk_sha256 = e.chunk_sha256 AND e.model_id = ?
                    """,
                    (embed_model_id,),
                )
            )
            if not emb_rows:
                raise RuntimeError(
                    f"Dense search requested for embed_model_id='{embed_model_id}', "
                    "but no cached embeddings exist for that model."
                )
            for qv in q_vecs:
                scored: list[tuple[float, int]] = []
                for row in emb_rows:
                    if int(row["dim"]) != q_dim:
                        raise ValueError(
                            f"Stored embedding dim {row['dim']} != query dim {q_dim} for model '{embed_model_id}'"
                        )
                    sim = _dot(qv, _unpack_vec(row["vec"]))
                    scored.append((sim, int(row["chunk_id"])))
                scored.sort(reverse=True)
                for rank, (sim, cid) in enumerate(scored[:cand_limit], start=1):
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
