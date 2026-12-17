"""Deterministic Markdown bibliography & DOI/PMID reference linter (stdlib only).

Runs offline structural checks on numbered references under `References`/`Sources`/`Bibliography`
headings (duplicates, gaps, heading range mismatches, dangling inline `[N]` citations, unused
references) and optional online verification against Crossref (DOIs) and NCBI PubMed E-utilities
(PMIDs) with optional JSON disk caching.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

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
    r"(?:\bPMID\s*[:#]?\s*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{6,9})\b",
    re.IGNORECASE,
)
_INLINE_NUM_CITE_RE = re.compile(r"\[(\d+(?:\s*(?:,|–|—|-)\s*\d+)*)\]")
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
    while doi and doi[-1] in ".,;:":
        doi = doi[:-1]
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    while doi.endswith("]") and doi.count("]") > doi.count("["):
        doi = doi[:-1]
    while doi and doi[-1] in ".,;:":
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
        for m in _INLINE_NUM_CITE_RE.finditer(raw_ln):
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
) -> tuple[list[dict[str, Any]], list[tuple[int, int, str]], str]:
    """Parse numbered references under References/Sources/Bibliography headings and return body text."""
    lines = md_text.splitlines()
    refs: list[dict[str, Any]] = []
    heading_ranges: list[tuple[int, int, str]] = []
    body_lines: list[str] = []

    in_ref_section = False
    ref_section_level = 0
    in_code_fence = False
    current_ref: dict[str, Any] | None = None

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
                    if not in_ref_section or lvl <= ref_section_level:
                        in_ref_section = True
                        ref_section_level = lvl
                    m_br = _HEADING_BRACKET_RANGE_RE.search(title)
                    if m_br:
                        heading_ranges.append((int(m_br.group(1)), int(m_br.group(2)), title))
                    else:
                        m_pl = _HEADING_PLAIN_RANGE_RE.search(title)
                        if m_pl:
                            heading_ranges.append((int(m_pl.group(1)), int(m_pl.group(2)), title))
                    continue
                elif in_ref_section and lvl <= ref_section_level:
                    _flush_ref()
                    in_ref_section = False
                    ref_section_level = 0
                    body_lines.append(raw_ln)
                    continue
                elif in_ref_section:
                    # Subheading inside References section (check for bracket range too)
                    _flush_ref()
                    m_br = _HEADING_BRACKET_RANGE_RE.search(title)
                    if m_br:
                        heading_ranges.append((int(m_br.group(1)), int(m_br.group(2)), title))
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


def _default_fetch_json(url: str, timeout_s: float = 10.0) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "synthesis-exoskeleton/1.1 (deterministic-reference-linter)",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return None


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


def verify_markdown_references(
    md_text: str,
    *,
    online: bool = True,
    cache_path: Path | str | None = None,
    fetch_json: Callable[[str], dict[str, Any] | None] | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Deterministically lint numbered Markdown references offline and (optionally) against Crossref & PubMed."""
    refs, heading_ranges, body_text = _parse_references_section(md_text)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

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

    for lo, hi, title in heading_ranges:
        actual_min = min(listed_set) if listed_set else None
        actual_max = max(listed_set) if listed_set else None
        if actual_min != lo or actual_max != hi or len(listed_set) != (hi - lo + 1):
            errors.append(
                {
                    "code": "heading_range_mismatch",
                    "heading": title,
                    "declared_range": [lo, hi],
                    "actual_count": len(listed_set),
                    "actual_range": [actual_min, actual_max],
                    "message": (
                        f"References heading '{title}' declares [{lo}]-[{hi}], "
                        f"but found {len(listed_set)} unique reference(s) (range {actual_min}..{actual_max})."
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
    if online and refs:
        cache_p = Path(cache_path) if cache_path is not None else None
        cache = _load_cache(cache_p)
        cache_dirty = False
        fetcher: Callable[[str], dict[str, Any] | None] = (
            fetch_json if fetch_json is not None else (lambda u: _default_fetch_json(u, timeout_s=timeout_s))
        )

        def _cached_fetch(key: str, url: str) -> dict[str, Any] | None:
            nonlocal cache_dirty
            if key in cache:
                entry = cache[key]
                return entry.get("data") if isinstance(entry, dict) else None
            data = fetcher(url)
            cache[key] = {"found": data is not None, "data": data}
            cache_dirty = True
            return data

        for r in refs:
            idx = r["index"]
            line_no = r["line_no"]
            ref_text_norm = _normalize_ascii(r["text"])
            lead_seg = r["lead_author_segment"]
            lead_surnames = r["lead_surnames"]

            doi = r.get("doi")
            if doi:
                checked_dois += 1
                doi_url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
                payload = _cached_fetch(f"doi:{doi.lower()}", doi_url)
                msg = payload.get("message") if isinstance(payload, dict) else None
                if not isinstance(msg, dict):
                    errors.append(
                        {
                            "code": "doi_not_found",
                            "ref_index": idx,
                            "line_no": line_no,
                            "doi": doi,
                            "message": f"Reference [{idx}]: DOI '{doi}' returned 404/unreachable from Crossref.",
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
                pmid_url = (
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                    f"?db=pubmed&id={urllib.parse.quote(pmid, safe='')}&retmode=json"
                )
                payload = _cached_fetch(f"pmid:{pmid}", pmid_url)
                result = payload.get("result") if isinstance(payload, dict) else None
                rec = result.get(str(pmid)) if isinstance(result, dict) else None
                if (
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

    return {
        "ok": len(errors) == 0,
        "n_refs": len(refs),
        "checked_dois": checked_dois,
        "checked_pmids": checked_pmids,
        "errors": errors,
        "warnings": warnings,
    }
