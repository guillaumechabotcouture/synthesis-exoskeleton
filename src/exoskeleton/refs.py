"""Deterministic Markdown bibliography & DOI/PMID reference linter (stdlib only).

Runs offline structural checks on numbered references under `References`/`Sources`/`Bibliography`
headings (duplicates, gaps, heading range mismatches, dangling inline `[N]` citations, unused
references) and optional online verification against Crossref (DOIs) and NCBI PubMed E-utilities
(PMIDs) with optional JSON disk caching.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

_RW_CSV_URLS = (
    "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv",
    "https://api.labs.crossref.org/data/retractionwatch",
)
_RW_MAX_BYTES = 250 * 1024 * 1024  # 250 MB safety cap
_RW_MEM_CACHE: dict[str, tuple[float, int, dict[str, dict[str, str]]]] = {}

_REF_HEADING_RE = re.compile(
    r"^(#{1,4})\s+(.*\b(?:References|Sources|Bibliography)\b.*)$",
    re.IGNORECASE,
)
_ANY_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_NUMBERED_ITEM_RE = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_HEADING_BRACKET_RANGE_RE = re.compile(r"\[(\d+)\]\s*[–—-]\s*\[(\d+)\]")
_HEADING_PLAIN_RANGE_RE = re.compile(r"\(\s*(1)\s*[–—-]\s*(\d{1,3})\s*\)")

_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*|(?<![A-Za-z0-9]))(10\.\d{4,9}/[^\s<>\"{}|\\^\[\]`]+)", re.IGNORECASE)
_PMID_RE = re.compile(
    r"(?:\bPMID\s*[:#]?\s*[`'\"\[]?|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{6,9})\b",
    re.IGNORECASE,
)
_INLINE_NUM_CITE_RE = re.compile(r"\[(\d+(?:\s*(?:,|–|—|-)\s*\d+)*)\]")
_INTERVAL_PREFIX_RE = re.compile(r"(?:\b(?:ci|cri|ui|iqr|range|interval|pi|hpdi|hdi)\b|95%|90%|50%)\s*[:=]?\s*$", re.IGNORECASE)
_UNIT_SUFFIX_RE = re.compile(r"^\s*(?:%|x\b|×|/|m\b|k\b|b\b|yr\b|yrs\b|year|years|day|days|month|months)", re.IGNORECASE)
_LINK_DEF_RE = re.compile(r"^\s*\[\d+\]\s*:")

_STOPWORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "against",
        "among",
        "analysis",
        "based",
        "before",
        "between",
        "clinical",
        "during",
        "effect",
        "effects",
        "from",
        "global",
        "health",
        "impact",
        "into",
        "model",
        "modeling",
        "modelling",
        "outcomes",
        "over",
        "report",
        "results",
        "review",
        "study",
        "that",
        "their",
        "this",
        "through",
        "trial",
        "under",
        "using",
        "with",
        "within",
        "without",
    }
)

_LEAD_NOISE_TOKENS = frozenset({"et", "al", "and", "the", "for", "of", "in", "on", "group", "team", "study", "trial"})


def _normalize_ascii(text: str) -> str:
    """Fold diacritics and lowercase text to ASCII for resilient name/title matching."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{2,}", _normalize_ascii(text)))


def _significant_title_words(title: str) -> list[str]:
    norm = _normalize_ascii(title)
    words = re.findall(r"[a-z]{4,}", norm)
    seen: list[str] = []
    for w in words:
        if w not in _STOPWORDS and w not in seen:
            seen.append(w)
    return seen


def _clean_doi(raw: str) -> str:
    doi = raw.strip()
    while doi and doi[-1] in ".,;:*_`":
        doi = doi[:-1]
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    while doi.endswith("]") and doi.count("]") > doi.count("["):
        doi = doi[:-1]
    while doi and doi[-1] in ".,;:*_`":
        doi = doi[:-1]
    return doi


def _extract_doi(text: str) -> str | None:
    m = _DOI_RE.search(text)
    if not m:
        return None
    cleaned = _clean_doi(m.group(1))
    return cleaned if "/" in cleaned and len(cleaned) >= 7 else None


def _extract_pmid(text: str) -> str | None:
    m = _PMID_RE.search(text)
    return m.group(1) if m else None


def _extract_lead_author_segment(text: str) -> str:
    """Extract the leading author/organization clause of a numbered reference entry."""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).strip()
    s = s.replace("**", "").replace("__", "").replace("*", "").replace("`", "").strip()
    # Cut before year marker like `(2024)` or `, 2024` or `. `
    m_yr = re.search(r"(?:\(\s*(?:19|20)\d{2}[a-z]?\s*\)|,\s*(?:19|20)\d{2}\b)", s)
    if m_yr and m_yr.start() > 0:
        lead = s[: m_yr.start()]
    else:
        lead = s.split(".", 1)[0]
    lead = lead.strip(" ,;:-")
    return lead[:120]


def _extract_lead_surnames(lead_segment: str) -> list[str]:
    """Extract candidate normalized surname tokens from a reference's leading author clause."""
    norm = _normalize_ascii(lead_segment)
    # Strip trailing "et al"
    norm = re.sub(r"\bet\s+al\.?\b.*$", "", norm).strip(" ,;:-")
    if not norm:
        return []
    # Split authors on commas, ampersands, " and ", or semicolons
    parts = [p.strip() for p in re.split(r"[;,&]|\band\b", norm) if p.strip()]
    candidates: list[str] = []
    for part in parts[:3]:
        # Remove single-letter initials at end (e.g. "smith ja" or "smith j a")
        toks = [t for t in re.findall(r"[a-z]+(?:-[a-z]+)*", part) if t not in _LEAD_NOISE_TOKENS]
        if not toks:
            continue
        # Keep multi-char tokens (avoid single-letter initials)
        surname_toks = [t for t in toks if len(t) >= 2]
        if not surname_toks:
            continue
        # Primary surname is typically first token (e.g., "smith ja" -> "smith") or particle + surname ("van der berg")
        first = surname_toks[0]
        if first not in candidates:
            candidates.append(first)
        if "-" in first:
            for sub in first.split("-"):
                if len(sub) >= 2 and sub not in candidates:
                    candidates.append(sub)
        if len(surname_toks) >= 2 and surname_toks[0] in ("van", "von", "de", "del", "della", "la", "le", "da", "di", "st", "dos"):
            joined = " ".join(surname_toks[:3])
            if joined not in candidates:
                candidates.append(joined)
            last_part = surname_toks[-1]
            if last_part not in candidates:
                candidates.append(last_part)
    return candidates


def _expand_numeric_citations(body_text: str) -> set[int]:
    """Extract all inline numeric citation indices `[N]`, `[1, 2]`, `[1-3]` from body Markdown."""
    cited: set[int] = set()
    in_code_fence = False
    for raw_ln in body_text.splitlines():
        s = raw_ln.strip()
        if s.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or _LINK_DEF_RE.match(raw_ln):
            continue
        # Strip inline code spans that look like actual code (keep pure citation code spans like `[1]` or `[1]–[3]`)
        def _clean_inline_code(cm: re.Match[str]) -> str:
            inner = cm.group(1).strip()
            if re.fullmatch(r"(?:\[\d+(?:\s*(?:,|–|—|-)\s*\d+)*\]|\s|,|–|—|-)+", inner):
                return inner
            return " " * len(cm.group(0))

        scan_ln = re.sub(r"`([^`]+)`", _clean_inline_code, raw_ln)
        for m in _INLINE_NUM_CITE_RE.finditer(scan_ln):
            prefix = scan_ln[max(0, m.start() - 24) : m.start()]
            suffix = scan_ln[m.end() : m.end() + 16]
            if _INTERVAL_PREFIX_RE.search(prefix) or _UNIT_SUFFIX_RE.match(suffix):
                continue
            expr = m.group(1)
            for chunk in expr.split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                m_rng = re.fullmatch(r"(\d+)\s*[–—-]\s*(\d+)", chunk)
                if m_rng:
                    lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                    if 1 <= lo <= hi and lo < 1900 and hi < 1900 and (hi - lo) <= 50:
                        cited.update(range(lo, hi + 1))
                elif chunk.isdigit():
                    n = int(chunk)
                    if 1 <= n < 1900:
                        cited.add(n)
    return cited


def _parse_references_section(
    md_text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Parse numbered references under References/Sources/Bibliography headings and return body text."""
    lines = md_text.splitlines()
    refs: list[dict[str, Any]] = []
    heading_ranges: list[dict[str, Any]] = []
    body_lines: list[str] = []

    in_ref_section = False
    ref_section_level = 0
    in_code_fence = False
    current_ref: dict[str, Any] | None = None
    active_sub_heading_idx: int | None = None

    def _flush_ref() -> None:
        nonlocal current_ref
        if current_ref is not None:
            full_text = " ".join(current_ref.pop("_lines")).strip()
            current_ref["text"] = full_text
            current_ref["doi"] = _extract_doi(full_text)
            current_ref["pmid"] = _extract_pmid(full_text)
            lead = _extract_lead_author_segment(full_text)
            current_ref["lead_author_segment"] = lead
            current_ref["lead_surnames"] = _extract_lead_surnames(lead)
            refs.append(current_ref)
            if active_sub_heading_idx is not None:
                heading_ranges[active_sub_heading_idx]["indices"].add(current_ref["index"])
            current_ref = None

    for line_no, raw_ln in enumerate(lines, start=1):
        s = raw_ln.strip()
        if s.startswith("```"):
            in_code_fence = not in_code_fence
            if not in_ref_section:
                body_lines.append(raw_ln)
            continue

        if not in_code_fence:
            m_any = _ANY_HEADING_RE.match(s)
            if m_any:
                lvl = len(m_any.group(1))
                title = m_any.group(2).strip()
                m_ref_h = _REF_HEADING_RE.match(s)
                if m_ref_h:
                    _flush_ref()
                    active_sub_heading_idx = None
                    if not in_ref_section or lvl <= ref_section_level:
                        in_ref_section = True
                        ref_section_level = lvl
                        is_sub = False
                    else:
                        is_sub = True
                    m_br = _HEADING_BRACKET_RANGE_RE.search(title)
                    m_pl = _HEADING_PLAIN_RANGE_RE.search(title) if not m_br else None
                    m_rng = m_br or m_pl
                    if m_rng:
                        heading_ranges.append(
                            {
                                "lo": int(m_rng.group(1)),
                                "hi": int(m_rng.group(2)),
                                "title": title,
                                "is_sub": is_sub,
                                "indices": set(),
                            }
                        )
                        if is_sub:
                            active_sub_heading_idx = len(heading_ranges) - 1
                    continue
                elif in_ref_section and lvl <= ref_section_level:
                    _flush_ref()
                    active_sub_heading_idx = None
                    in_ref_section = False
                    ref_section_level = 0
                    body_lines.append(raw_ln)
                    continue
                elif in_ref_section:
                    # Subheading inside References section — track its own entries separately!
                    _flush_ref()
                    active_sub_heading_idx = None
                    m_br = _HEADING_BRACKET_RANGE_RE.search(title)
                    if m_br:
                        heading_ranges.append(
                            {
                                "lo": int(m_br.group(1)),
                                "hi": int(m_br.group(2)),
                                "title": title,
                                "is_sub": True,
                                "indices": set(),
                            }
                        )
                        active_sub_heading_idx = len(heading_ranges) - 1
                    continue

        if in_ref_section:
            m_num = _NUMBERED_ITEM_RE.match(raw_ln)
            if m_num:
                _flush_ref()
                current_ref = {
                    "index": int(m_num.group(1)),
                    "line_no": line_no,
                    "_lines": [m_num.group(2).strip()],
                }
            elif current_ref is not None and s and raw_ln.startswith((" ", "\t")):
                current_ref["_lines"].append(s)
            elif not s:
                _flush_ref()
        else:
            body_lines.append(raw_ln)

    _flush_ref()
    return refs, heading_ranges, "\n".join(body_lines)


def _http_fetch_json(
    url: str,
    *,
    timeout_s: float = 10.0,
    accept: str = "application/json",
) -> tuple[str, dict[str, Any] | None]:
    """Fetch JSON over HTTPS returning `(status, payload)` where status is `'ok' | 'not_found' | 'transient'`."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "synthesis-exoskeleton/1.1 (deterministic-reference-linter; mailto:noreply@example.org)",
            "Accept": accept,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = getattr(resp, "status", 200)
            if code == 404:
                return "not_found", None
            if code != 200:
                return "transient", None
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            return ("ok", parsed) if isinstance(parsed, dict) else ("transient", None)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "not_found", None
        return "transient", None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return "transient", None


def _default_fetch_doi(doi: str, timeout_s: float = 10.0) -> tuple[str, dict[str, Any] | None]:
    """Resolve DOI metadata via Crossref with automatic doi.org CSL-JSON fallback on HTTP 429/transient errors."""
    quoted = urllib.parse.quote(doi, safe="")
    status, payload = _http_fetch_json(f"https://api.crossref.org/works/{quoted}", timeout_s=timeout_s)
    if status == "ok" and isinstance(payload, dict) and isinstance(payload.get("message"), dict):
        return "ok", payload
    if status == "not_found":
        return "not_found", None
    # Crossref returned HTTP 429 or transient error — fall back cleanly to doi.org CSL-JSON
    fb_status, csl = _http_fetch_json(
        f"https://doi.org/{quoted}",
        timeout_s=timeout_s,
        accept="application/vnd.citationstyles.csl+json",
    )
    if fb_status == "ok" and isinstance(csl, dict):
        title = csl.get("title")
        msg = {
            "author": csl.get("author") or csl.get("editor") or [],
            "title": [title] if isinstance(title, str) else (title if isinstance(title, list) else []),
        }
        return "ok", {"message": msg}
    return fb_status, None


def _default_fetch_json(url: str, timeout_s: float = 10.0) -> dict[str, Any] | None:
    _st, data = _http_fetch_json(url, timeout_s=timeout_s)
    return data


def _load_cache(cache_path: Path | None) -> dict[str, Any]:
    if cache_path is None or not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_cache(cache_path: Path | None, cache: dict[str, Any]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, cache_path)


def _pubmed_surname(author_name: str) -> str:
    """Extract surname from PubMed author string like 'Smith JA' or 'van der Berg J'."""
    parts = author_name.strip().split()
    if len(parts) <= 1:
        return author_name.strip()
    # PubMed formats authors as "<Family Name(s)> <INITIALS>"
    if re.fullmatch(r"[A-Za-z]{1,4}", parts[-1]):
        return " ".join(parts[:-1]).strip()
    return parts[0]


def _family_name_matches_lead(family_names: list[str], lead_segment: str, lead_surnames: list[str]) -> bool:
    lead_norm = _normalize_ascii(lead_segment)
    lead_toks = _word_tokens(lead_segment)
    for fam in family_names:
        fam_norm = _normalize_ascii(fam).strip()
        if not fam_norm:
            continue
        if re.search(rf"(?<![a-z]){re.escape(fam_norm)}(?![a-z])", lead_norm):
            return True
        fam_toks = [
            t
            for t in re.findall(r"[a-z]{2,}", fam_norm)
            if t not in ("van", "von", "de", "del", "della", "la", "le", "da", "di", "st", "dos")
        ]
        if fam_toks and any(ft in lead_toks or ft in lead_surnames for ft in fam_toks):
            return True
    return False


def _parse_rw_date_key(raw: str) -> tuple[int, int, int]:
    """Parse common Retraction Watch date strings (`MM/DD/YYYY`, `YYYY-MM-DD`, ISO-8601 `T`) into a sortable tuple."""
    s = re.split(r"[ T]", (raw or "").strip(), maxsplit=1)[0]
    m_iso = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m_iso:
        return (int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
    m_us = re.fullmatch(r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})", s)
    if m_us:
        return (int(m_us.group(3)), int(m_us.group(1)), int(m_us.group(2)))
    m_yr = re.search(r"(19\d{2}|20\d{2})", s)
    return (int(m_yr.group(1)), 0, 0) if m_yr else (0, 0, 0)


def _rw_nature_rank(nature: str) -> int:
    """Severity precedence for equal-date tie-breaking: Retraction > EOC > Reinstatement > Correction."""
    low = (nature or "").strip().lower()
    if "reinstat" in low:
        return 1
    if "retraction" in low:
        return 3
    if "expression of concern" in low:
        return 2
    return 0


def _normalize_rw_doi(raw: str) -> str:
    s = (raw or "").strip().lower()
    for pref in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if s.startswith(pref):
            s = s[len(pref) :]
    return _clean_doi(s).lower()


def load_retraction_watch_csv(csv_text: str) -> dict[str, dict[str, str]]:
    """Parse CrossRef Labs Retraction Watch CSV into a normalized-DOI lookup dict.

    Multi-notice precedence rules:
      - `Correction` (or other low-rank notice) NEVER clears a `Retraction` or `Expression of concern`.
      - A chronologically newer `Reinstatement` supersedes an earlier `Retraction` / `Expression of concern`.
      - On equal dates, higher severity wins (`Retraction` > `Expression of concern` > `Reinstatement`).
    Raises `ValueError` if the CSV lacks the `OriginalPaperDOI` column.
    """
    clean_text = (csv_text or "").lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(clean_text, newline=""))
    fieldnames = [str(f).strip() for f in (reader.fieldnames or [])]
    if "OriginalPaperDOI" not in fieldnames:
        raise ValueError("Retraction Watch CSV missing required 'OriginalPaperDOI' column")

    db: dict[str, dict[str, str]] = {}
    meta: dict[str, tuple[tuple[int, int, int], int]] = {}  # doi -> (date_key, nature_rank)
    for row in reader:
        raw_doi = str(row.get("OriginalPaperDOI") or "").strip()
        if not raw_doi or raw_doi.lower() in ("unavailable", "n/a", "none"):
            continue
        doi = _normalize_rw_doi(raw_doi)
        if not doi or not doi.startswith("10."):
            continue
        nature = str(row.get("RetractionNature") or "").strip()
        if not nature:
            continue
        date_str = str(row.get("RetractionDate") or "").strip()
        dkey = _parse_rw_date_key(date_str)
        nrank = _rw_nature_rank(nature)

        if doi in db:
            prev_dkey, prev_rank = meta[doi]
            # Correction (rank 0) never overwrites Retraction/EOC/Reinstatement
            if nrank == 0 and prev_rank > 0:
                continue
            # Only a strictly newer notice (or higher-rank notice on same/newer date) supersedes
            if dkey < prev_dkey:
                continue
            if dkey == prev_dkey and nrank < prev_rank:
                continue

        db[doi] = {
            "doi": doi,
            "nature": nature,
            "reason": str(row.get("Reason") or "").strip(),
            "date": date_str,
            "title": str(row.get("Title") or "").strip(),
        }
        meta[doi] = (dkey, nrank)
    return db


def fetch_retraction_watch_db(
    cache_path: Path | str | None = None,
    *,
    mailto: str | None = None,
    cache_max_age_hours: float = 24.0,
    timeout_s: float = 60.0,
    allow_download: bool = True,
) -> tuple[str, dict[str, dict[str, str]]]:
    """Load CrossRef Labs Retraction Watch database from local cache or download if stale."""
    cp = Path(cache_path) if cache_path is not None else (Path.home() / ".cache" / "synthesis-exoskeleton" / "retraction_watch.csv")
    cache_key = str(cp.resolve())
    now = time.time()

    def _load_disk_cached() -> dict[str, dict[str, str]] | None:
        if not cp.is_file():
            return None
        try:
            st = cp.stat()
            mem = _RW_MEM_CACHE.get(cache_key)
            if mem is not None and mem[0] == st.st_mtime and mem[1] == st.st_size:
                return mem[2]
            db = load_retraction_watch_csv(cp.read_text(encoding="utf-8", errors="replace"))
            _RW_MEM_CACHE[cache_key] = (st.st_mtime, st.st_size, db)
            return db
        except Exception:
            return None

    if cp.is_file():
        st = cp.stat()
        age_h = (now - st.st_mtime) / 3600.0
        if age_h < cache_max_age_hours or not allow_download:
            db = _load_disk_cached()
            if db is not None:
                return "ok", db
            if not allow_download:
                return "unavailable", {}

    if not allow_download:
        return "offline_no_cache", {}

    ua_mail = mailto.strip() if (mailto and mailto.strip()) else "noreply@example.org"
    for base_url in _RW_CSV_URLS:
        url = base_url
        if "crossref.org" in base_url:
            url = f"{base_url}?mailto={urllib.parse.quote(ua_mail)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": f"synthesis-exoskeleton/1.3 (mailto:{ua_mail})"},
        )
        try:
            chunks: list[bytes] = []
            total = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if getattr(resp, "status", 200) != 200:
                    continue
                while True:
                    buf = resp.read(1024 * 256)
                    if not buf:
                        break
                    total += len(buf)
                    if total > _RW_MAX_BYTES:
                        chunks = []
                        break
                    chunks.append(buf)
            if not chunks:
                continue
            csv_text = b"".join(chunks).decode("utf-8", errors="replace")
            db = load_retraction_watch_csv(csv_text)
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(cp.suffix + ".tmp")
            tmp.write_text(csv_text, encoding="utf-8")
            os.replace(tmp, cp)
            st = cp.stat()
            _RW_MEM_CACHE[cache_key] = (st.st_mtime, st.st_size, db)
            return "ok", db
        except Exception:
            continue

    # Fall back to stale disk cache if valid rather than silently skipping
    db = _load_disk_cached()
    if db is not None:
        return "ok", db
    return "unavailable", {}


def verify_markdown_references(
    md_text: str,
    *,
    online: bool = True,
    cache_path: Path | str | None = None,
    fetch_json: Callable[[str], dict[str, Any] | None] | None = None,
    timeout_s: float = 10.0,
    check_retractions: bool = False,
    retraction_watch_db: dict[str, dict[str, str]] | None = None,
    retraction_watch_cache: Path | str | None = None,
    mailto: str | None = None,
) -> dict[str, Any]:
    """Deterministically lint numbered Markdown references offline and (optionally) against Crossref, PubMed & Retraction Watch."""
    refs, heading_ranges, body_text = _parse_references_section(md_text)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    skipped_checks: list[dict[str, Any]] = []

    # --- 1. Offline structural checks ---
    seen_indices: dict[int, int] = {}
    for r in refs:
        idx = r["index"]
        if idx in seen_indices:
            errors.append(
                {
                    "code": "duplicate_ref_number",
                    "ref_index": idx,
                    "line_no": r["line_no"],
                    "message": f"Duplicate reference number [{idx}] (lines {seen_indices[idx]} and {r['line_no']}).",
                }
            )
        else:
            seen_indices[idx] = r["line_no"]

    listed_set = set(seen_indices.keys())
    if listed_set:
        max_idx = max(listed_set)
        missing = sorted(set(range(1, max_idx + 1)) - listed_set)
        if missing:
            errors.append(
                {
                    "code": "missing_ref_number",
                    "missing_indices": missing,
                    "message": f"Missing/gapped reference number(s) in 1..{max_idx}: {missing}.",
                }
            )

    for hr in heading_ranges:
        lo, hi, title = hr["lo"], hr["hi"], hr["title"]
        target_set = hr["indices"] if hr["is_sub"] else listed_set
        actual_min = min(target_set) if target_set else None
        actual_max = max(target_set) if target_set else None
        if actual_min != lo or actual_max != hi or len(target_set) != (hi - lo + 1):
            errors.append(
                {
                    "code": "heading_range_mismatch",
                    "heading": title,
                    "declared_range": [lo, hi],
                    "actual_count": len(target_set),
                    "actual_range": [actual_min, actual_max],
                    "message": (
                        f"References heading '{title}' declares [{lo}]-[{hi}], "
                        f"but found {len(target_set)} unique reference(s) (range {actual_min}..{actual_max})."
                    ),
                }
            )

    cited_indices = _expand_numeric_citations(body_text)
    if listed_set or cited_indices:
        dangling = sorted(cited_indices - listed_set)
        for d in dangling:
            errors.append(
                {
                    "code": "dangling_citation",
                    "ref_index": d,
                    "message": f"Inline body citation [{d}] has no matching entry in References.",
                }
            )
        unused = sorted(listed_set - cited_indices)
        for u in unused:
            warnings.append(
                {
                    "code": "unused_reference",
                    "ref_index": u,
                    "line_no": seen_indices[u],
                    "message": f"Reference [{u}] is listed in References but never cited in the body text.",
                }
            )

    # --- 2. Online Crossref (DOI) & NCBI PubMed (PMID) verification ---
    checked_dois = 0
    checked_pmids = 0
    unverified_dois = 0
    unverified_pmids = 0
    total_dois = sum(1 for r in refs if r.get("doi"))
    total_pmids = sum(1 for r in refs if r.get("pmid"))
    if not online and (total_dois > 0 or total_pmids > 0):
        unverified_dois = total_dois
        unverified_pmids = total_pmids
        skipped_checks.append(
            {
                "check": "online_doi_pmid_verification",
                "reason": "offline_mode",
                "unverified_dois": total_dois,
                "unverified_pmids": total_pmids,
            }
        )
    if online and refs:
        cache_p = Path(cache_path) if cache_path is not None else None
        cache = _load_cache(cache_p)
        cache_dirty = False
        last_pubmed_ts = 0.0

        def _cached_fetch_doi(doi_str: str) -> tuple[str, dict[str, Any] | None]:
            nonlocal cache_dirty
            key = f"doi:{doi_str.lower()}"
            if key in cache and isinstance(cache[key], dict):
                entry = cache[key]
                if entry.get("found") is True and isinstance(entry.get("data"), dict):
                    return "ok", entry["data"]
                if entry.get("status") == "not_found":
                    return "not_found", None
            if fetch_json is not None:
                doi_url = f"https://api.crossref.org/works/{urllib.parse.quote(doi_str, safe='')}"
                data = fetch_json(doi_url)
                status = "ok" if data is not None else "not_found"
            else:
                status, data = _default_fetch_doi(doi_str, timeout_s=timeout_s)
            # Only cache verified 200 hits (never poison disk cache with transient network/429 errors!)
            if status == "ok" and data is not None:
                cache[key] = {"found": True, "status": "ok", "data": data}
                cache_dirty = True
            return status, data

        def _cached_fetch_pmid(pmid_str: str) -> tuple[str, dict[str, Any] | None]:
            nonlocal cache_dirty, last_pubmed_ts
            key = f"pmid:{pmid_str}"
            if key in cache and isinstance(cache[key], dict):
                entry = cache[key]
                if entry.get("found") is True and isinstance(entry.get("data"), dict):
                    return "ok", entry["data"]
            pmid_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                f"?db=pubmed&id={urllib.parse.quote(pmid_str, safe='')}&retmode=json"
            )
            if fetch_json is not None:
                data = fetch_json(pmid_url)
                status = "ok" if data is not None else "not_found"
            else:
                # Respect NCBI 3 req/sec guideline on uncached live fetches
                wait = 0.36 - (time.monotonic() - last_pubmed_ts)
                if last_pubmed_ts > 0 and wait > 0:
                    time.sleep(wait)
                status, data = _http_fetch_json(pmid_url, timeout_s=timeout_s)
                last_pubmed_ts = time.monotonic()
            if status == "ok" and data is not None:
                cache[key] = {"found": True, "status": "ok", "data": data}
                cache_dirty = True
            return status, data

        for r in refs:
            idx = r["index"]
            line_no = r["line_no"]
            ref_text_norm = _normalize_ascii(r["text"])
            lead_seg = r["lead_author_segment"]
            lead_surnames = r["lead_surnames"]

            doi = r.get("doi")
            if doi:
                checked_dois += 1
                doi_status, payload = _cached_fetch_doi(doi)
                msg = payload.get("message") if isinstance(payload, dict) else None
                if doi_status == "transient":
                    unverified_dois += 1
                    warnings.append(
                        {
                            "code": "doi_unreachable",
                            "ref_index": idx,
                            "line_no": line_no,
                            "doi": doi,
                            "message": f"Reference [{idx}]: DOI '{doi}' could not be reached (rate-limit/network error); skipped without caching.",
                        }
                    )
                elif not isinstance(msg, dict):
                    errors.append(
                        {
                            "code": "doi_not_found",
                            "ref_index": idx,
                            "line_no": line_no,
                            "doi": doi,
                            "message": f"Reference [{idx}]: DOI '{doi}' returned 404 (not found).",
                        }
                    )
                else:
                    # Compare Crossref first/second author (or editor) family names against cited lead author
                    cr_people = msg.get("author") or msg.get("editor") or []
                    family_names = [
                        str(p.get("family") or "").strip()
                        for p in cr_people[:2]
                        if isinstance(p, dict) and str(p.get("family") or "").strip()
                    ]
                    if family_names and lead_surnames:
                        if not _family_name_matches_lead(family_names, lead_seg, lead_surnames):
                            errors.append(
                                {
                                    "code": "doi_author_mismatch",
                                    "ref_index": idx,
                                    "line_no": line_no,
                                    "doi": doi,
                                    "cited_lead": lead_seg,
                                    "crossref_authors": family_names,
                                    "message": (
                                        f"Reference [{idx}]: DOI '{doi}' Crossref authors {family_names} "
                                        f"do not match cited lead author '{lead_seg}'."
                                    ),
                                }
                            )
                    # Check if any significant word of Crossref title appears in reference line
                    cr_titles = msg.get("title") or []
                    cr_title = str(cr_titles[0]) if isinstance(cr_titles, list) and cr_titles else str(cr_titles or "")
                    sig_words = _significant_title_words(cr_title)
                    if sig_words:
                        ref_toks = _word_tokens(r["text"])
                        if not any(w in ref_toks or w in ref_text_norm for w in sig_words):
                            warnings.append(
                                {
                                    "code": "doi_title_mismatch",
                                    "ref_index": idx,
                                    "line_no": line_no,
                                    "doi": doi,
                                    "crossref_title": cr_title,
                                    "message": (
                                        f"Reference [{idx}]: no significant keyword from Crossref title "
                                        f"'{cr_title[:100]}' appears in the reference line."
                                    ),
                                }
                            )

            pmid = r.get("pmid")
            if pmid:
                checked_pmids += 1
                pmid_status, payload = _cached_fetch_pmid(pmid)
                result = payload.get("result") if isinstance(payload, dict) else None
                rec = result.get(str(pmid)) if isinstance(result, dict) else None
                if pmid_status == "transient":
                    unverified_pmids += 1
                    warnings.append(
                        {
                            "code": "pmid_unreachable",
                            "ref_index": idx,
                            "line_no": line_no,
                            "pmid": pmid,
                            "message": f"Reference [{idx}]: PMID '{pmid}' could not be reached (rate-limit/network error); skipped without caching.",
                        }
                    )
                elif (
                    not isinstance(rec, dict)
                    or rec.get("error")
                    or (not rec.get("title") and not rec.get("authors") and not rec.get("sortfirstauthor"))
                ):
                    errors.append(
                        {
                            "code": "pmid_not_found",
                            "ref_index": idx,
                            "line_no": line_no,
                            "pmid": pmid,
                            "message": f"Reference [{idx}]: PMID '{pmid}' not found or invalid in PubMed.",
                        }
                    )
                else:
                    pm_surnames: list[str] = []
                    sfa = str(rec.get("sortfirstauthor") or "").strip()
                    if sfa:
                        pm_surnames.append(_pubmed_surname(sfa))
                    pm_authors = rec.get("authors") or []
                    if isinstance(pm_authors, list):
                        for a in pm_authors[:2]:
                            if isinstance(a, dict) and str(a.get("name") or "").strip():
                                sn = _pubmed_surname(str(a["name"]))
                                if sn and sn not in pm_surnames:
                                    pm_surnames.append(sn)

                    author_ok = bool(
                        pm_surnames and _family_name_matches_lead(pm_surnames, lead_seg or r["text"], lead_surnames)
                    )
                    pm_title = str(rec.get("title") or "")
                    sig_words = _significant_title_words(pm_title)
                    ref_toks = _word_tokens(r["text"])
                    title_hits = [w for w in sig_words if w in ref_toks or w in ref_text_norm]
                    min_hits = 1 if len(sig_words) <= 3 else 2
                    title_ok = bool(sig_words and len(title_hits) >= min_hits)

                    if not author_ok and not title_ok:
                        errors.append(
                            {
                                "code": "pmid_mismatch",
                                "ref_index": idx,
                                "line_no": line_no,
                                "pmid": pmid,
                                "pubmed_authors": pm_surnames,
                                "pubmed_title": pm_title,
                                "message": (
                                    f"Reference [{idx}]: PMID '{pmid}' resolves to '{pm_title[:90]}' "
                                    f"(authors {pm_surnames}), which matches neither author nor title keywords."
                                ),
                            }
                        )

        if cache_dirty:
            _save_cache(cache_p, cache)
        if unverified_dois > 0:
            skipped_checks.append(
                {
                    "check": "doi_online_lookup",
                    "reason": "transient_network_or_rate_limit",
                    "unverified_dois": unverified_dois,
                }
            )
        if unverified_pmids > 0:
            skipped_checks.append(
                {
                    "check": "pmid_online_lookup",
                    "reason": "transient_network_or_rate_limit",
                    "unverified_pmids": unverified_pmids,
                }
            )

    # --- 3. Optional Retraction Watch check ---
    checked_retractions = 0
    if check_retractions and total_dois > 0:
        rw_db: dict[str, dict[str, str]] | None = retraction_watch_db
        rw_status = "ok"
        if rw_db is None:
            rw_status, rw_db = fetch_retraction_watch_db(
                retraction_watch_cache,
                mailto=mailto,
                timeout_s=max(timeout_s, 30.0),
                allow_download=online,
            )
        if rw_status != "ok" or rw_db is None:
            skipped_checks.append(
                {
                    "check": "retraction_watch",
                    "reason": rw_status,
                    "unverified_dois": total_dois,
                }
            )
            warnings.append(
                {
                    "code": "retraction_watch_unavailable",
                    "message": f"Retraction Watch lookup skipped ({rw_status}); {total_dois} DOI(s) unchecked for retraction.",
                }
            )
        else:
            for r in refs:
                doi = r.get("doi")
                if not doi:
                    continue
                checked_retractions += 1
                hit = rw_db.get(_normalize_rw_doi(doi))
                if not hit:
                    continue
                nature = str(hit.get("nature") or "").strip()
                nat_low = nature.lower()
                if "reinstat" in nat_low:
                    continue
                if "retraction" in nat_low:
                    errors.append(
                        {
                            "code": "doi_retracted",
                            "ref_index": r["index"],
                            "line_no": r["line_no"],
                            "doi": doi,
                            "nature": nature,
                            "date": hit.get("date", ""),
                            "reason": hit.get("reason", ""),
                            "message": (
                                f"Reference [{r['index']}]: DOI '{doi}' is flagged as {nature} "
                                f"in Retraction Watch ({hit.get('date', 'unknown date')}: {hit.get('reason', 'no reason listed')})."
                            ),
                        }
                    )
                elif "expression of concern" in nat_low:
                    warnings.append(
                        {
                            "code": "doi_expression_of_concern",
                            "ref_index": r["index"],
                            "line_no": r["line_no"],
                            "doi": doi,
                            "nature": nature,
                            "date": hit.get("date", ""),
                            "reason": hit.get("reason", ""),
                            "message": (
                                f"Reference [{r['index']}]: DOI '{doi}' has an {nature} "
                                f"in Retraction Watch ({hit.get('date', 'unknown date')})."
                            ),
                        }
                    )

    return {
        "ok": len(errors) == 0,
        "n_refs": len(refs),
        "checked_dois": checked_dois,
        "checked_pmids": checked_pmids,
        "checked_retractions": checked_retractions,
        "unverified_dois": unverified_dois,
        "unverified_pmids": unverified_pmids,
        "skipped_checks": skipped_checks,
        "errors": errors,
        "warnings": warnings,
    }
