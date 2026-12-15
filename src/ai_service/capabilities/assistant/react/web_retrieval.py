"""Deterministic Web Research document & passage retrieval (zero extra dependencies).

Design invariants:
- Canonical passage texts are ALWAYS exact verbatim substrings of the immutable Ledger
  `page.content`, so `matches_source_content(quote, page.content)` always passes.
- Passage indices (#p1..#pM) are 1-based canonical indices assigned during deterministic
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

MAX_PASSAGES_PER_PAGE = 48
DEFAULT_PASSAGE_TARGET_CHARS = 750
DEFAULT_PASSAGE_MAX_CHARS = 1800
DEFAULT_TOP_PASSAGES = 4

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
    {"ti", "super", "xt", "xtx", "gre", "wireless", "wired", "pro", "max"}
)
_TIER_WEIGHTS: dict[str, float] = {
    "OFFICIAL": 1.25,
    "INDEPENDENT_REVIEW": 1.15,
    "STORE_LISTING": 1.05,
    "GENERAL_WEB": 0.90,
}


@dataclass(frozen=True)
class CanonicalPassage:
    """One immutable verbatim passage on a canonical Ledger page."""

    index: int  # 1-based canonical index (#p1, #p2, ...); NEVER renumbered
    text: str  # Exact verbatim substring of canonical page.content
    heading: str = ""  # Optional breadcrumb (e.g. 'Title > Section') for ranking/context


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def bm25_scores(
    query: str,
    docs: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Pure-Python Okapi BM25 over short web snippets or page passages."""
    q_terms = _tokens(query)
    if not docs or not q_terms:
        return [0.0] * len(docs)
    tokenized = [_tokens(doc) for doc in docs]
    n_docs = len(tokenized)
    avgdl = sum(len(d) for d in tokenized) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for doc_toks in tokenized:
        df.update(set(doc_toks))
    scores: list[float] = []
    for doc_toks in tokenized:
        tf = Counter(doc_toks)
        dl = len(doc_toks)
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


def variant_alignment_factor(subjects: list[str], text: str) -> float:
    """Boost exact subject/variant matches and penalize mismatched modifiers or model IDs."""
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
        model_ids = {t for t in stoks if any(c.isdigit() for c in t)}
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
    factor = 0.55 + 0.65 * coverage
    if missing_model_id:
        factor *= 0.35
    if missing_mods:
        factor *= 0.45
    if extra_mods & _STRICT_EXTRA_MODIFIERS:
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
    scored.sort(key=lambda triple: (triple[0], triple[1]), reverse=True)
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


def _slice_oversized_block(
    content: str, start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Slice a single block > max_chars into contiguous verbatim spans on line/sentence boundaries."""
    spans: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + max_chars, end)
        if chunk_end < end:
            # Prefer breaking on a newline, then sentence boundary, then space
            nl = content.rfind("\n", cursor + max_chars // 3, chunk_end)
            if nl > cursor:
                chunk_end = nl
            else:
                sp = content.rfind(" ", cursor + max_chars // 2, chunk_end)
                if sp > cursor:
                    chunk_end = sp
        s = cursor
        e = chunk_end
        while s < e and content[s].isspace():
            s += 1
        while e > s and content[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        cursor = chunk_end
        while cursor < end and content[cursor].isspace():
            cursor += 1
    return spans


def segment_web_passages(
    content: str | None,
    *,
    target_chars: int = DEFAULT_PASSAGE_TARGET_CHARS,
    max_chars: int = DEFAULT_PASSAGE_MAX_CHARS,
    max_passages: int = MAX_PASSAGES_PER_PAGE,
) -> list[CanonicalPassage]:
    """Deterministically segment canonical page content into verbatim substrings (#p1..#pM)
    that keep headings, benchmark condition preambles, and Markdown tables together."""
    if not content or not content.strip():
        return []

    # Locate contiguous line spans with exact offsets inside `content` so every emitted
    # passage.text is guaranteed to be a verbatim slice `content[s:e]`.
    line_spans: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in content.splitlines(keepends=True):
        line_len = len(raw_line)
        line_spans.append((pos, pos + line_len, raw_line.rstrip("\r\n")))
        pos += line_len

    # Group into sections starting at Markdown headings (# / ## / ###)
    sections: list[tuple[str, str, int, int]] = []  # (breadcrumb, heading_line, start, end)
    h1_title = ""
    sec_heading = ""
    sec_start: int | None = None
    sec_end = 0
    for start, end, line in line_spans:
        stripped = line.strip()
        if stripped.startswith("#"):
            if sec_start is not None and sec_end > sec_start:
                crumb = f"{h1_title} > {sec_heading}".strip(" >") if h1_title and sec_heading and sec_heading != h1_title else (sec_heading or h1_title)
                sections.append((crumb, sec_heading, sec_start, sec_end))
            heading_text = stripped.lstrip("#").strip()
            if stripped.startswith("# ") and not h1_title:
                h1_title = heading_text
            sec_heading = heading_text
            sec_start = start
            sec_end = end
        else:
            if sec_start is None:
                if not stripped:
                    continue
                sec_start = start
            sec_end = end
    if sec_start is not None and sec_end > sec_start:
        crumb = f"{h1_title} > {sec_heading}".strip(" >") if h1_title and sec_heading and sec_heading != h1_title else (sec_heading or h1_title)
        sections.append((crumb, sec_heading, sec_start, sec_end))

    passages: list[CanonicalPassage] = []

    def _emit(crumb: str, s: int, e: int) -> None:
        while s < e and content[s].isspace():
            s += 1
        while e > s and content[e - 1].isspace():
            e -= 1
        if e - s < 8:
            return
        text = content[s:e]
        passages.append(CanonicalPassage(index=len(passages) + 1, text=text, heading=crumb))

    for crumb, _, sec_s, sec_e in sections:
        # Trim whitespace around section
        while sec_s < sec_e and content[sec_s].isspace():
            sec_s += 1
        while sec_e > sec_s and content[sec_e - 1].isspace():
            sec_e -= 1
        if sec_e <= sec_s:
            continue
        # If the entire section (heading + benchmark conditions + Markdown table) fits
        # inside max_chars, keep it intact as ONE atomic passage!
        if sec_e - sec_s <= max_chars:
            _emit(crumb, sec_s, sec_e)
            continue

        # Otherwise split section into paragraph/table blocks using exact offsets,
        # merging any Markdown table with its immediately preceding heading/condition block.
        blocks: list[tuple[int, int, bool]] = []  # (start, end, is_table)
        blk_s: int | None = None
        blk_e = sec_s
        blk_table = False
        for ls, le, line in line_spans:
            if le <= sec_s or ls >= sec_e:
                continue
            stripped = line.strip()
            if not stripped:
                if blk_s is not None:
                    blocks.append((blk_s, blk_e, blk_table))
                    blk_s = None
                    blk_table = False
            else:
                if blk_s is None:
                    blk_s = ls
                blk_e = le
                if stripped.startswith("|") and stripped.count("|") >= 2:
                    blk_table = True
        if blk_s is not None:
            blocks.append((blk_s, blk_e, blk_table))

        merged: list[tuple[int, int]] = []
        for bs, be, is_table in blocks:
            if is_table and merged and (be - merged[-1][0]) <= max_chars:
                merged[-1] = (merged[-1][0], be)
            else:
                merged.append((bs, be))

        cur_s: int | None = None
        cur_e = sec_s
        for bs, be in merged:
            if be - bs > max_chars:
                if cur_s is not None:
                    _emit(crumb, cur_s, cur_e)
                    cur_s = None
                for ss, se in _slice_oversized_block(content, bs, be, max_chars):
                    _emit(crumb, ss, se)
                continue
            if cur_s is None:
                cur_s, cur_e = bs, be
            elif (be - cur_s) <= target_chars:
                cur_e = be
            else:
                _emit(crumb, cur_s, cur_e)
                cur_s, cur_e = bs, be
        if cur_s is not None:
            _emit(crumb, cur_s, cur_e)

    if not passages:
        trimmed = content.strip()[:max_chars]
        if trimmed:
            passages.append(CanonicalPassage(index=1, text=trimmed, heading=h1_title))
    return passages[:max_passages]


def select_relevant_passages(
    content: str | None,
    query: str | None = None,
    *,
    max_passages: int = DEFAULT_TOP_PASSAGES,
) -> tuple[list[CanonicalPassage], int]:
    """Select top-K relevant passages for `query` while preserving canonical #pN indices
    and original document reading order. Returns (selected_passages, total_passages)."""
    all_passages = segment_web_passages(content)
    total = len(all_passages)
    if total <= max_passages or not query or not query.strip():
        return all_passages[:max_passages], total
    docs = [f"{p.heading} {p.text}" if p.heading else p.text for p in all_passages]
    scores = bm25_scores(query, docs)
    # Tie-break by original reading order (earlier passages first)
    ranked_positions = sorted(
        range(total), key=lambda i: (scores[i], -i), reverse=True
    )[:max_passages]
    # Emit in original document order with IMMUTABLE canonical p.index (#pN)!
    return [all_passages[i] for i in sorted(ranked_positions)], total


def page_has_query_relevance(
    content: str | None,
    query: str,
    subjects: list[str],
    *,
    min_bm25: float = 0.25,
) -> bool:
    """Return True if readable page content actually shares aspect/query terms beyond subject names.
    Used to avoid stopping early on a shallow announcement page when unread candidates remain."""
    if not content or not content.strip():
        return False
    subj_toks = set(_tokens(" ".join(subjects)))
    aspect_terms = [t for t in _tokens(query) if t not in subj_toks and len(t) >= 3]
    if not aspect_terms:
        return True
    aspect_query = " ".join(aspect_terms)
    passages = segment_web_passages(content)
    if not passages:
        return False
    scores = bm25_scores(aspect_query, [f"{p.heading} {p.text}" for p in passages])
    return max(scores, default=0.0) >= min_bm25
