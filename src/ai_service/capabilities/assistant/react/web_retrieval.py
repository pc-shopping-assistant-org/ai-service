"""Deterministic Web Research document & full-document passage retrieval (zero extra dependencies).

Design invariants:
- Full-document segmentation runs over the entire extracted Markdown document (up to a safe
  resource ceiling MAX_EXTRACTED_DOCUMENT_CHARS = 250_000) with NO 16k prefix cut and NO
  48-passage cap before BM25 ranking.
- Canonical passage texts are ALWAYS exact verbatim substrings of the source document, so
  `matches_source_content(quote, page.content)` always passes.
- Passage indices (`p1`..`pM`) are 1-based canonical indices assigned during deterministic
  segmentation; reranking or top-K pruning NEVER renumbers passage IDs.
- Markdown tables stay attached to their immediately preceding heading and benchmark
  condition block (game, resolution, preset, RT/upscaling) whenever within max_chars.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ai_service.application.ports.web_search import WebSearchItem

from .contracts import MAX_WEB_PASSAGE_CHARS

MAX_EXTRACTED_DOCUMENT_CHARS = 250_000
MAX_PASSAGE_TEXT_CHARS = MAX_WEB_PASSAGE_CHARS
DEFAULT_PASSAGE_TARGET_CHARS = 750
DEFAULT_PASSAGE_MAX_CHARS = 1_600
DEFAULT_TOP_PASSAGES = 4
MAX_LEDGER_PASSAGES_PER_PAGE = 6
MAX_LEDGER_PASSAGE_TOTAL_CHARS = 9_000

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_VARIANT_MODIFIERS = frozenset(
    {
        "ti",
        "super",
        "xt",
        "xtx",
        "gre",
        "wired",
        "wireless",
        "pro",
        "max",
        "mini",
        "lite",
        "se",
        "oc",
        "e",
        "x",
    }
)
_STRICT_EXTRA_MODIFIERS = frozenset(
    {"ti", "super", "xt", "xtx", "gre", "wired", "wireless", "pro", "max", "mini", "lite", "se"}
)
_COMPARISON_MARKERS = frozenset({"vs", "versus", "compared", "comparison", "compare"})
_TIER_WEIGHTS = {
    "OFFICIAL": 1.25,
    "INDEPENDENT_REVIEW": 1.15,
    "STORE_LISTING": 1.05,
    "GENERAL_WEB": 0.90,
}


@dataclass(frozen=True)
class CanonicalPassage:
    """One immutable verbatim passage on a canonical source document."""

    index: int  # 1-based canonical index (p1, p2, ...); NEVER renumbered
    text: str  # Exact verbatim substring of extracted source content
    heading: str = ""  # Optional breadcrumb (e.g. 'Title > Section') for ranking/context
    score: float = 0.0  # Relevance score used to preserve top evidence during pruning


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def bm25_scores(
    query: str,
    docs: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Pure-Python Okapi BM25 over short web snippets or full-document passages."""
    q_terms = _tokens(query)
    if not docs or not q_terms:
        return [0.0] * len(docs)
    tokenized = [_tokens(doc) for doc in docs]
    n_docs = len(tokenized)
    avgdl = sum(len(doc) for doc in tokenized) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for doc in tokenized:
        for term in set(doc):
            df[term] += 1
    scores: list[float] = []
    for doc in tokenized:
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-9)
        scores.append(score)
    return scores


def _subject_model_ids(subject: str) -> set[str]:
    return {t for t in _tokens(subject) if any(c.isdigit() for c in t)}


def _is_comparison_text(text: str) -> bool:
    return bool(set(_tokens(text)) & _COMPARISON_MARKERS)


def variant_alignment_factor(subjects: list[str], text: str) -> float:
    """Boost exact subject/variant matches and penalize mismatched modifiers or model IDs.

    Valid comparison articles mentioning another SKU alongside the requested subject
    (e.g. 'RTX 5070 vs RTX 4070 Super' or 'Cloud III Wired vs Wireless') keep full
    subject alignment and are NOT penalized as wrong-variant pages.
    """
    subj_tokens = set(_tokens(" ".join(subjects)))
    cand_tokens = set(_tokens(text))
    if not subj_tokens:
        return 1.0
    matched_subjects = 0
    missing_model_id = False
    for subj in subjects:
        stoks = set(_tokens(subj))
        if not stoks:
            continue
        model_ids = _subject_model_ids(subj)
        if model_ids and not model_ids.issubset(cand_tokens):
            missing_model_id = True
            continue
        if len(stoks & cand_tokens) / len(stoks) >= 0.75:
            matched_subjects += 1
    coverage = matched_subjects / len(subjects)
    subj_mods = subj_tokens & _VARIANT_MODIFIERS
    cand_mods = cand_tokens & _VARIANT_MODIFIERS
    extra_mods = cand_mods - subj_mods
    missing_mods = subj_mods - cand_mods
    is_comparison = _is_comparison_text(text) and matched_subjects > 0
    factor = 0.55 + 0.65 * coverage
    if missing_model_id:
        factor *= 0.35
    if missing_mods:
        factor *= 0.45
    if (extra_mods & _STRICT_EXTRA_MODIFIERS) and not is_comparison:
        factor *= 0.55
    subj_skus = {
        t for t in subj_tokens if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    }
    cand_skus = {
        t for t in cand_tokens if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    }
    if subj_skus and cand_skus and subj_skus.isdisjoint(cand_skus):
        factor *= 0.40
    return factor


def _subject_matches_header(subject: str, header_text: str, full_tokens: set[str]) -> bool:
    """Check whether one requested subject is genuinely covered (not a different SKU/variant)."""
    stoks = set(_tokens(subject))
    if not stoks:
        return True
    header_toks = set(_tokens(header_text))
    model_ids = _subject_model_ids(subject)
    # Every numeric model identifier (e.g. 'rm850e', '5080', '13400', 'q1') must appear
    # in the document (preferring title/URL/lead/selected passages).
    if model_ids and not model_ids.issubset(full_tokens):
        return False
    # Strict variant modifiers requested by the user (e.g. 'wired', 'max', 'super', 'ti')
    # must also be present in the page so 'Cloud III Wireless' doesn't satisfy 'Cloud III Wired'.
    req_mods = stoks & _STRICT_EXTRA_MODIFIERS
    if req_mods and not req_mods.issubset(full_tokens):
        return False
    # If the user asked for a base model without a strict modifier (e.g. 'RTX 4070'),
    # reject a page whose title/URL is exclusively about a modified variant ('RTX 4070 Ti')
    # UNLESS it is a comparison article ('RTX 4070 vs RTX 4070 Ti') or covers the base model.
    if model_ids and not req_mods and not _is_comparison_text(header_text):
        extra_header_mods = (header_toks & _STRICT_EXTRA_MODIFIERS) - stoks
        if extra_header_mods:
            # Check if every occurrence of the model ID in the title/URL is immediately
            # followed by an unrequested strict modifier (e.g. '4070 ti', '4070 super').
            htoks_seq = _tokens(header_text)
            occurrences = 0
            modified_occurrences = 0
            for idx, tok in enumerate(htoks_seq):
                if tok in model_ids:
                    occurrences += 1
                    nxt = htoks_seq[idx + 1] if idx + 1 < len(htoks_seq) else ""
                    if nxt in extra_header_mods:
                        modified_occurrences += 1
            if occurrences > 0 and occurrences == modified_occurrences:
                return False
    return len(stoks & full_tokens) / len(stoks) >= 0.65


def matched_subjects(
    subjects: list[str],
    title: str | None,
    url: str,
    content: str | None,
) -> set[str]:
    """Return the exact subset of requested `subjects` genuinely covered by this page."""
    if not subjects:
        return set()
    header_text = f"{title or ''} {url}"
    full_tokens = set(_tokens(f"{header_text} {content or ''}"))
    return {
        subj
        for subj in subjects
        if _subject_matches_header(subj, header_text, full_tokens)
    }


def page_matches_subjects(
    subjects: list[str],
    title: str | None,
    url: str,
    content: str | None,
) -> bool:
    """Return True if a readable page genuinely covers at least one requested subject
    (distinguishing wrong-SKU pages like RM750e/RM850x for RM850e without hard-filtering
    valid multi-SKU comparison articles)."""
    if not subjects:
        return True
    return bool(matched_subjects(subjects, title, url, content))


def is_near_duplicate_text(text_a: str, text_b: str, *, threshold: float = 0.72) -> bool:
    toks_a = set(_tokens(text_a))
    toks_b = set(_tokens(text_b))
    if not toks_a or not toks_b:
        return False
    return len(toks_a & toks_b) / len(toks_a | toks_b) >= threshold


def rank_search_candidates[TItem: WebSearchItem](
    subjects: list[str],
    query: str,
    candidates: list[TItem],
    *,
    tier: str = "GENERAL_WEB",
    deduplicate: bool = True,
) -> list[TItem]:
    """Rank search candidates by BM25(query, title+snippet) * variant_alignment * tier_weight
    and drop syndicated near-duplicates while keeping the highest-scored copy."""
    if not candidates:
        return []
    docs = [f"{item.title} {item.snippet}" for item in candidates]
    bm25 = bm25_scores(query, docs)
    tier_w = _TIER_WEIGHTS.get(tier, 1.0)
    scored: list[tuple[float, int, TItem]] = []
    for idx, (item, base) in enumerate(zip(candidates, bm25)):
        vfactor = variant_alignment_factor(subjects, docs[idx])
        scored.append(((base + 0.25) * vfactor * tier_w, -idx, item))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    if not deduplicate:
        return [item for _, _, item in scored]
    kept: list[TItem] = []
    kept_sigs: list[str] = []
    for _, _, item in scored:
        sig = f"{item.title} {item.snippet}"
        if any(is_near_duplicate_text(sig, prev) for prev in kept_sigs):
            continue
        kept.append(item)
        kept_sigs.append(sig)
    return kept


def _is_heading_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("#") and len(stripped.lstrip("#")) < len(stripped)


def _heading_level(line: str) -> int:
    stripped = line.lstrip()
    return len(stripped) - len(stripped.lstrip("#"))


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def _block_has_table(text: str) -> bool:
    return any(_is_table_line(line) for line in text.splitlines())


def _is_short_condition_or_heading(block_text: str) -> bool:
    """True for headings or short benchmark condition lines immediately preceding a table."""
    stripped = block_text.strip()
    if not stripped:
        return False
    lines = stripped.splitlines()
    if len(lines) == 1 and _is_heading_line(lines[0]):
        return True
    return len(stripped) <= 320 and not _block_has_table(stripped)


def _split_blocks_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split text into contiguous blocks separated by blank lines, returning (start, end, slice)
    so every emitted passage is an exact verbatim slice of the original text."""
    blocks: list[tuple[int, int, str]] = []
    n = len(text)
    pos = 0
    while pos < n:
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        if pos >= n:
            break
        start = pos
        while pos < n:
            nl = text.find("\n", pos)
            if nl == -1:
                pos = n
                break
            next_pos = nl + 1
            while next_pos < n and text[next_pos] in " \t\r":
                next_pos += 1
            if next_pos < n and text[next_pos] == "\n":
                pos = nl
                break
            pos = nl + 1
        end = pos
        while end > start and text[end - 1] in " \t\r\n":
            end -= 1
        if end > start:
            blocks.append((start, end, text[start:end]))
    return blocks


def _split_long_span(
    text: str, start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Split an oversized verbatim span cleanly on line/sentence boundaries."""
    span = text[start:end]
    if len(span) <= max_chars:
        return [(start, end)]
    out: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        limit = min(cur + max_chars, end)
        if limit == end:
            out.append((cur, end))
            break
        window = text[cur:limit]
        cut = window.rfind("\n")
        if cut < max_chars // 3:
            sent_matches = list(_SENTENCE_SPLIT_RE.finditer(window))
            if sent_matches and sent_matches[-1].start() >= max_chars // 3:
                cut = sent_matches[-1].start()
            else:
                cut = window.rfind(" ")
        if cut <= 0:
            cut = limit - cur
        piece_end = cur + cut
        while piece_end > cur and text[piece_end - 1] in " \t\r\n":
            piece_end -= 1
        if piece_end > cur:
            out.append((cur, piece_end))
        next_cur = cur + cut
        while next_cur < end and text[next_cur] in " \t\r\n":
            next_cur += 1
        if next_cur <= cur:
            next_cur = limit
        cur = next_cur
    return out


def segment_web_passages(
    content: str | None,
    *,
    target_chars: int = DEFAULT_PASSAGE_TARGET_CHARS,
    max_chars: int = DEFAULT_PASSAGE_MAX_CHARS,
    max_document_chars: int = MAX_EXTRACTED_DOCUMENT_CHARS,
) -> list[CanonicalPassage]:
    """Segment the ENTIRE extracted document (up to `max_document_chars`) into immutable,
    verbatim passages with NO 48-passage cap before ranking.

    Invariants:
    - Every `passage.text` is an exact substring of `content`.
    - Heading + benchmark condition block + Markdown table remain grouped in one passage
      whenever their combined span fits within `max_chars` (or `max_chars * 1.5` for tables).
    - Every passage carries its heading breadcrumb (`H1 > H2 > H3`) for BM25 context without
      mutating the verbatim `text`.
    """
    if not content:
        return []
    bounded = content[:max_document_chars]
    blocks = _split_blocks_with_spans(bounded)
    if not blocks:
        stripped = bounded.strip()
        return [CanonicalPassage(index=1, text=stripped[:MAX_PASSAGE_TEXT_CHARS])] if stripped else []

    h1_title = ""
    sec_heading = ""
    passages: list[CanonicalPassage] = []
    cur_start: int | None = None
    cur_end: int | None = None
    cur_heading = ""

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_heading
        if cur_start is None or cur_end is None or cur_end <= cur_start:
            cur_start = cur_end = None
            return
        for s_start, s_end in _split_long_span(
            bounded, cur_start, cur_end, MAX_PASSAGE_TEXT_CHARS
        ):
            chunk = bounded[s_start:s_end].strip()
            if chunk:
                passages.append(
                    CanonicalPassage(
                        index=len(passages) + 1,
                        text=chunk,
                        heading=cur_heading[:300],
                    )
                )
        cur_start = cur_end = None

    def _breadcrumb() -> str:
        if h1_title and sec_heading and h1_title != sec_heading:
            return f"{h1_title} > {sec_heading}"
        return sec_heading or h1_title

    for idx, (b_start, b_end, b_text) in enumerate(blocks):
        first_line = b_text.splitlines()[0].strip()
        is_heading = _is_heading_line(first_line)
        is_table = _block_has_table(b_text)
        next_is_table = idx + 1 < len(blocks) and _block_has_table(blocks[idx + 1][2])

        if is_heading:
            level = _heading_level(first_line)
            clean_h = first_line.lstrip("#").strip()
            if level == 1:
                h1_title = clean_h
                sec_heading = ""
            else:
                sec_heading = clean_h
            # Flush previous section before starting a new section heading.
            if cur_start is not None:
                _flush()
            cur_start = b_start
            cur_end = b_end
            cur_heading = _breadcrumb()
            continue

        if cur_start is None:
            cur_start = b_start
            cur_end = b_end
            cur_heading = _breadcrumb()
            continue

        assert cur_end is not None
        combined_len = b_end - cur_start
        cur_text = bounded[cur_start:cur_end]
        # Keep heading + short condition block + table grouped in the SAME verbatim span,
        # capped at MAX_PASSAGE_TEXT_CHARS so every passage fits inside WebExcerpt.quote!
        if is_table and combined_len <= min(int(max_chars * 1.25), MAX_PASSAGE_TEXT_CHARS):
            cur_end = b_end
            continue
        if (
            next_is_table
            and _is_short_condition_or_heading(b_text)
            and not _block_has_table(cur_text)
            and combined_len > target_chars
        ):
            # Flush prose before this condition block so condition + upcoming table stay together!
            _flush()
            cur_start = b_start
            cur_end = b_end
            cur_heading = _breadcrumb()
            continue
        if combined_len <= target_chars or (
            _is_short_condition_or_heading(cur_text) and combined_len <= max_chars
        ):
            cur_end = b_end
            continue

        _flush()
        cur_start = b_start
        cur_end = b_end
        cur_heading = _breadcrumb()

    _flush()
    return passages


def select_relevant_passages(
    content: str | None,
    query: str | None,
    *,
    subjects: list[str] | None = None,
    top_k: int = DEFAULT_TOP_PASSAGES,
    max_passages: int | None = None,
    max_total_chars: int | None = None,
) -> tuple[list[CanonicalPassage], int]:
    """Rank ALL passages across the full document with BM25 and return top-K passages
    carrying their immutable canonical 1-based `#pN` indices and relevance scores,
    ordered by original document position for coherent reading."""
    if max_passages is not None:
        top_k = max_passages
    passages = segment_web_passages(content)
    total = len(passages)
    if total == 0:
        return [], 0
    combined_query = " ".join(part for part in [*(subjects or []), query or ""] if part).strip()
    if not combined_query:
        selected_base = passages[:top_k]
        scored_base = [
            CanonicalPassage(
                index=p.index, text=p.text, heading=p.heading, score=float(total - i)
            )
            for i, p in enumerate(selected_base)
        ]
        return scored_base, total

    docs = [f"{p.heading}\n{p.text}" if p.heading else p.text for p in passages]
    scores = bm25_scores(combined_query, docs)
    # Mild tie-breaker favoring passages that contain exact subject model IDs or tables.
    subject_ids = {
        mid for subj in (subjects or []) for mid in _subject_model_ids(subj)
    }
    adjusted: list[float] = []
    for p, base_score, doc_text in zip(passages, scores, docs):
        bonus = 0.0
        if subject_ids:
            doc_toks = set(_tokens(doc_text))
            if subject_ids & doc_toks:
                bonus += 0.25
        if _block_has_table(p.text) and base_score > 0:
            bonus += 0.15
        adjusted.append(round(base_score + bonus, 4))

    if max(adjusted, default=0.0) <= 0.0:
        picked_indices = list(range(min(top_k, total)))
    else:
        ranked = sorted(
            range(total),
            key=lambda i: (adjusted[i], -i),
            reverse=True,
        )
        picked_indices = []
        used_chars = 0
        for idx in ranked:
            if len(picked_indices) >= top_k:
                break
            p_len = len(passages[idx].text)
            if (
                max_total_chars is not None
                and picked_indices
                and used_chars + p_len > max_total_chars
            ):
                continue
            picked_indices.append(idx)
            used_chars += p_len

    # Preserve document order while keeping each passage's immutable index & relevance score.
    picked = [
        CanonicalPassage(
            index=passages[i].index,
            text=passages[i].text,
            heading=passages[i].heading,
            score=adjusted[i],
        )
        for i in sorted(picked_indices)
    ]
    return picked, total


def page_has_query_relevance(
    content: str | None,
    query: str,
    subjects: list[str],
    *,
    min_score: float = 0.4,
) -> bool:
    """Return True when a readable page contains substantive query/aspect evidence
    rather than merely mentioning the product name in a launch blurb or navigation page."""
    if not content or len(content.strip()) < 24:
        return False
    subj_tokens = set(_tokens(" ".join(subjects)))
    aspect_terms = [
        t
        for t in _tokens(query)
        if t not in subj_tokens
        and len(t) >= 3
        and t not in {"the", "and", "for", "with", "review", "official", "specs", "spec"}
    ]
    if not aspect_terms:
        return True
    doc_tokens = set(_tokens(content))
    hits = sum(1 for t in set(aspect_terms) if t in doc_tokens)
    if hits >= 2:
        return True
    if hits == 1 and len(set(aspect_terms)) <= 2:
        return True
    passages = segment_web_passages(content)
    if not passages:
        return False
    scores = bm25_scores(
        " ".join(aspect_terms), [f"{p.heading}\n{p.text}" for p in passages]
    )
    return max(scores, default=0.0) >= min_score
