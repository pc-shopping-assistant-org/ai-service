"""Stage 0 Offline Benchmark for Web Research:
1. HTML Extraction benchmark on real HTML fixtures in tests/fixtures/ (9.2 MB):
   Trafilatura 2-pass default vs 1-pass bare_extraction (fast=False / fast=True) + CURATED_PARSERS parity.
2. Document Retrieval & Reranking benchmark across WR-01..WR-14:
   Baseline (title-token overlap) vs BM25+ExactVariant+Authority+Dedup vs optional BGE-M3 (--with-bge).
3. Passage Retrieval & Context Efficiency benchmark across WR-01..WR-14:
   Baseline (2000-char prefix + duplicate content/passages) vs Full-Doc Heading/Table-Aware BM25 vs optional BGE-M3.

Usage:
    UV_CACHE_DIR=/tmp/pc-shopping-uv-cache uv run python -m benchmark.web_research.offline_bench
    UV_CACHE_DIR=/tmp/pc-shopping-uv-cache uv run python -m benchmark.web_research.offline_bench --with-bge
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import trafilatura

from ai_service.application.ports.web_search import WebSearchItem
from ai_service.capabilities.assistant.react.web_retrieval import (
    rank_search_candidates,
    segment_web_passages,
    select_relevant_passages,
)
from ai_service.infrastructure.search.trafilatura_reader import (
    CURATED_PARSERS,
    _extract_html,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(__file__).resolve().parent / "eval_dataset.json"
HTML_FIXTURES_DIR = ROOT / "tests" / "fixtures"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VARIANT_MODIFIERS = frozenset(
    {"ti", "super", "xt", "xtx", "gre", "wired", "wireless", "pro", "max", "mini", "lite", "se", "oc", "e", "x"}
)
_TIER_BONUS = {
    "OFFICIAL": 1.25,
    "INDEPENDENT_REVIEW": 1.15,
    "STORE_LISTING": 1.05,
    "GENERAL_WEB": 0.90,
}


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def _approx_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


# ---------------------------------------------------------------------------
# 1. HTML Extraction Benchmark on real fixtures in tests/fixtures/
# ---------------------------------------------------------------------------


def _extract_legacy_2pass(html: str, final_url: str) -> tuple[str | None, str | None, int]:
    """Legacy Stage 0 baseline: parses HTML twice (extract + extract_metadata), fast=False."""
    content = trafilatura.extract(
        html,
        include_tables=True,
        include_comments=False,
        output_format="markdown",
    )
    meta = trafilatura.extract_metadata(html)
    title = meta.title if meta and meta.title else None
    facts_count = 0
    for parser in CURATED_PARSERS:
        facts = parser(html, final_url)
        if facts:
            facts_count = len(facts)
            if not content:
                content = "\n".join(f.model + "\n" + f.quote for f in facts)
            break
    return content, title, facts_count


def _extract_1pass_tree(html: str, final_url: str, *, fast: bool) -> tuple[str | None, str | None, int]:
    """1-parse lxml tree shared between extract and extract_metadata."""
    tree = trafilatura.load_html(html)
    content = (
        trafilatura.extract(
            tree,
            include_tables=True,
            include_comments=False,
            output_format="markdown",
            fast=fast,
        )
        if tree is not None
        else None
    )
    meta = trafilatura.extract_metadata(tree) if tree is not None else None
    title = meta.title if meta and meta.title else None
    facts_count = 0
    for parser in CURATED_PARSERS:
        facts = parser(html, final_url)
        if facts:
            facts_count = len(facts)
            if not content:
                content = "\n".join(f.model + "\n" + f.quote for f in facts)
            break
    return content, title, facts_count


def _table_lines(text: str | None) -> int:
    if not text:
        return 0
    return sum(1 for line in text.splitlines() if line.strip().startswith("|") and line.count("|") >= 2)


def run_html_extraction_benchmark() -> dict[str, Any]:
    fixtures = sorted(HTML_FIXTURES_DIR.glob("*.html"))
    url_hints = {
        "asus_gpu_techspec.html": "https://www.asus.com/motherboards-components/graphics-cards/tuf-gaming/tuf-rtx5080-o16g-gaming/techspec/",
        "techpowerup_gpu_review.html": "https://www.techpowerup.com/review/asus-geforce-rtx-5080-tuf-oc/",
        "techpowerup_gpu_specs.html": "https://www.techpowerup.com/gpu-specs/geforce-rtx-5080.c4217",
        "tomshardware_asus_rtx_5080.html": "https://www.tomshardware.com/pc-components/gpus/asus-rtx-5080-review",
        "tomshardware_msi_rtx_5090.html": "https://www.tomshardware.com/pc-components/gpus/msi-rtx-5090-review",
        "tomshardware_rx_9070_gre.html": "https://www.tomshardware.com/pc-components/gpus/rx-9070-gre-review",
        "tomshardware_rx_9070_xt.html": "https://www.tomshardware.com/pc-components/gpus/rx-9070-xt-review",
    }
    modes = ("trafilatura_2pass_default", "trafilatura_1pass_default", "trafilatura_prod_1pass_fast")
    summary: dict[str, Any] = {}
    for mode in modes:
        latencies_ms: list[float] = []
        readable = 0
        titles_found = 0
        total_table_lines = 0
        total_chars = 0
        total_facts = 0
        per_file: list[dict[str, Any]] = []
        for path in fixtures:
            raw_html = path.read_text(encoding="utf-8", errors="ignore")
            url = url_hints.get(path.name, f"https://example.com/{path.name}")
            t0 = time.perf_counter()
            if mode == "trafilatura_2pass_default":
                content, title, facts_count = _extract_legacy_2pass(raw_html, url)
            elif mode == "trafilatura_1pass_default":
                content, title, facts_count = _extract_1pass_tree(raw_html, url, fast=False)
            else:
                content, title, facts = _extract_html(raw_html, url)
                facts_count = len(facts or [])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            ok = bool(content and content.strip())
            if ok:
                readable += 1
            if title:
                titles_found += 1
            tlines = _table_lines(content)
            total_table_lines += tlines
            total_chars += len(content or "")
            total_facts += facts_count
            per_file.append(
                {
                    "file": path.name,
                    "size_kb": round(len(raw_html) / 1024.0, 1),
                    "ms": round(dt_ms, 1),
                    "readable": ok,
                    "has_title": bool(title),
                    "chars": len(content or ""),
                    "table_lines": tlines,
                    "curated_facts": facts_count,
                }
            )
        lat_sorted = sorted(latencies_ms)
        p95_idx = min(len(lat_sorted) - 1, max(0, math.ceil(0.95 * len(lat_sorted)) - 1))
        summary[mode] = {
            "files": len(fixtures),
            "readable": readable,
            "titles_found": titles_found,
            "total_table_lines": total_table_lines,
            "total_chars": total_chars,
            "total_curated_facts": total_facts,
            "p50_ms": round(statistics.median(lat_sorted), 1) if lat_sorted else 0.0,
            "p95_ms": round(lat_sorted[p95_idx], 1) if lat_sorted else 0.0,
            "total_ms": round(sum(lat_sorted), 1),
            "per_file": per_file,
        }
    return summary


# ---------------------------------------------------------------------------
# 2. Pure-Python BM25 + Exact-Variant + Authority + Dedup Rerankers
# ---------------------------------------------------------------------------


def _bm25_scores(query: str, docs: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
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


def _variant_score_factor(subjects: list[str], text: str) -> float:
    """Reward exact subject/variant matches and penalize mismatched variant modifiers
    (e.g. querying 'Cloud III Wired' vs candidate 'Cloud III Wireless', or 'RTX 4070 Super' vs 'RTX 4070 Ti')."""
    subj_tokens = set(_tokens(" ".join(subjects)))
    cand_tokens = set(_tokens(text))
    if not subj_tokens:
        return 1.0
    # Check each subject phrase individually
    matched_subjects = 0
    for subj in subjects:
        stoks = set(_tokens(subj))
        if stoks and len(stoks & cand_tokens) / len(stoks) >= 0.75:
            matched_subjects += 1
    coverage = matched_subjects / len(subjects)
    # Detect conflicting variant modifiers present in candidate title/snippet but absent from subjects
    subj_mods = subj_tokens & _VARIANT_MODIFIERS
    cand_mods = cand_tokens & _VARIANT_MODIFIERS
    # Mutually exclusive pairs or extra GPU/peripheral tier modifiers
    extra_mods = cand_mods - subj_mods
    missing_mods = subj_mods - cand_mods
    factor = 0.55 + 0.65 * coverage
    if missing_mods:
        factor *= 0.45
    if extra_mods & {"ti", "super", "xt", "xtx", "gre", "wireless", "wired", "pro", "max"}:
        factor *= 0.55
    # Also detect RM850x vs RM850e style single-letter alphanumeric SKU mismatch
    subj_skus = {t for t in subj_tokens if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)}
    cand_skus = {t for t in cand_tokens if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)}
    if subj_skus and cand_skus and subj_skus.isdisjoint(cand_skus):
        factor *= 0.40
    return factor


def _is_near_duplicate(text_a: str, text_b: str, threshold: float = 0.72) -> bool:
    toks_a = set(_tokens(text_a))
    toks_b = set(_tokens(text_b))
    if not toks_a or not toks_b:
        return False
    return len(toks_a & toks_b) / len(toks_a | toks_b) >= threshold


def rank_documents_baseline(case: dict[str, Any]) -> list[dict[str, Any]]:
    subj_tokens = set(_tokens(" ".join(case["subjects"])))
    cands = list(case["candidates"])
    cands.sort(key=lambda item: len(subj_tokens & set(_tokens(item["title"]))), reverse=True)
    return cands


def rank_documents_bm25_hybrid(case: dict[str, Any]) -> list[dict[str, Any]]:
    cands = list(case["candidates"])
    docs = [f"{c['title']} {c['snippet']}" for c in cands]
    bm25 = _bm25_scores(case["query"], docs)
    scored: list[tuple[float, dict[str, Any]]] = []
    for cand, base in zip(cands, bm25):
        vfactor = _variant_score_factor(case["subjects"], f"{cand['title']} {cand['snippet']}")
        tier_w = _TIER_BONUS.get(cand.get("tier", "GENERAL_WEB"), 1.0)
        scored.append(((base + 0.25) * vfactor * tier_w, cand))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    # Near-duplicate deduplication on title+snippet
    deduped: list[dict[str, Any]] = []
    for _, cand in scored:
        sig = f"{cand['title']} {cand['snippet']}"
        if any(_is_near_duplicate(sig, f"{kept['title']} {kept['snippet']}") for kept in deduped):
            continue
        deduped.append(cand)
    return deduped


# ---------------------------------------------------------------------------
# 3. Heading + Benchmark-Condition + Table-Aware Stable Passage Chunker
# ---------------------------------------------------------------------------


def structured_page_passages(content: str, *, target_chars: int = 750, max_chars: int = 1800) -> list[dict[str, Any]]:
    """Segment a full Markdown document into stable 1-based canonical passages (#p1..#pM)
    that keep section headings, benchmark condition lines, and Markdown tables TOGETHER
    so a benchmark table is never detached from its game/resolution/preset header."""
    if not content or not content.strip():
        return []
    lines = content.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            if current_lines or current_heading:
                sections.append((current_heading, current_lines))
            current_heading = stripped
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines or current_heading:
        sections.append((current_heading, current_lines))

    passages: list[dict[str, Any]] = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        full_sec = f"{heading}\n{body}".strip() if heading else body
        if len(full_sec) <= max_chars:
            passages.append({"index": len(passages) + 1, "heading": heading, "text": full_sec})
            continue
        # Split oversized section by blank-line paragraphs while keeping table + preceding condition block attached
        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
        merged_blocks: list[str] = []
        for blk in raw_blocks:
            is_table = any(ln.strip().startswith("|") for ln in blk.splitlines())
            if is_table and merged_blocks and len(merged_blocks[-1]) <= 450:
                merged_blocks[-1] = f"{merged_blocks[-1]}\n\n{blk}"
            else:
                merged_blocks.append(blk)
        buf = heading
        for blk in merged_blocks:
            candidate = f"{buf}\n\n{blk}".strip() if buf else blk
            if len(candidate) <= target_chars or (buf == heading and len(candidate) <= max_chars):
                buf = candidate
            else:
                if buf and buf != heading:
                    passages.append({"index": len(passages) + 1, "heading": heading, "text": buf[:max_chars]})
                buf = f"{heading}\n{blk}".strip() if heading else blk
        if buf and buf != heading:
            passages.append({"index": len(passages) + 1, "heading": heading, "text": buf[:max_chars]})
    return passages


def run_retrieval_benchmarks(*, with_bge: bool = False) -> dict[str, Any]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = dataset["cases"]

    embedder = None
    if with_bge:
        from ai_service.services.bge_m3 import BgeM3EmbeddingService, get_bge_m3_service

        local_hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if local_hf_hub.exists():
            embedder = BgeM3EmbeddingService(cache_dir=str(local_hf_hub))
        else:
            embedder = get_bge_m3_service()
        # Warm up model weights before timed retrieval loop
        asyncio.run(embedder.embed_texts(["warmup query", "warmup document"]))

    def _bge_scores(query: str, texts: list[str]) -> list[float]:
        assert embedder is not None
        vecs = asyncio.run(embedder.embed_texts([query, *texts]))
        q_vec = vecs[0]
        out: list[float] = []
        for d_vec in vecs[1:]:
            dot = sum(a * b for a, b in zip(q_vec, d_vec))
            out.append(dot)
        return out

    # --- Document Ranking Evaluation ---
    doc_methods = ["baseline_title_overlap", "bm25_hybrid"] + (["bge_m3_hybrid"] if with_bge else [])
    doc_results: dict[str, Any] = {}
    for method in doc_methods:
        r1 = r2 = p2_hits = p2_total = dup_count = wrong_var = 0
        lats: list[float] = []
        for case in cases:
            t0 = time.perf_counter()
            if method == "baseline_title_overlap":
                ranked = rank_documents_baseline(case)
            elif method == "bm25_hybrid":
                # Measure actual production `rank_search_candidates` from web_retrieval.py
                by_url = {c["url"]: c for c in case["candidates"]}
                ws_items = [
                    WebSearchItem(
                        title=c["title"],
                        url=c["url"],
                        snippet=c["snippet"],
                    )
                    for c in case["candidates"]
                ]
                ranked_items = rank_search_candidates(
                    case["subjects"], case["query"], ws_items, tier="GENERAL_WEB", deduplicate=True
                )
                ranked = [by_url[item.url] for item in ranked_items]
            else:
                cands = list(case["candidates"])
                docs = [f"{c['title']} {c['snippet']}" for c in cands]
                bge = _bge_scores(case["query"], docs)
                scored = [
                    (
                        s * _variant_score_factor(case["subjects"], d) * _TIER_BONUS.get(c.get("tier", "GENERAL_WEB"), 1.0),
                        c,
                    )
                    for s, d, c in zip(bge, docs, cands)
                ]
                scored.sort(key=lambda pair: pair[0], reverse=True)
                ranked = []
                for _, c in scored:
                    sig = f"{c['title']} {c['snippet']}"
                    if not any(_is_near_duplicate(sig, f"{k['title']} {k['snippet']}") for k in ranked):
                        ranked.append(c)
            lats.append((time.perf_counter() - t0) * 1000.0)
            rel_total = sum(1 for c in case["candidates"] if c.get("relevant"))
            top1 = ranked[:1]
            top2 = ranked[:2]
            if any(c.get("relevant") for c in top1):
                r1 += 1
            r2_rel = len({c.get("duplicate_group") or c["url"] for c in top2 if c.get("relevant")})
            unique_rel_total = len({c.get("duplicate_group") or c["url"] for c in case["candidates"] if c.get("relevant")})
            if r2_rel >= min(unique_rel_total, 2) or (r2_rel >= 1 and unique_rel_total == 1):
                r2 += 1
            p2_hits += sum(1 for c in top2 if c.get("relevant"))
            p2_total += min(len(top2), max(1, rel_total))
            seen_groups: set[str] = set()
            for c in top2:
                grp = c.get("duplicate_group")
                if grp and grp in seen_groups:
                    dup_count += 1
                if grp:
                    seen_groups.add(grp)
                if c.get("wrong_variant"):
                    wrong_var += 1
        doc_results[method] = {
            "cases": len(cases),
            "recall_at_1": round(r1 / len(cases), 4),
            "recall_at_2": round(r2 / len(cases), 4),
            "precision_at_2": round(p2_hits / max(p2_total, 1), 4),
            "duplicate_top2": dup_count,
            "wrong_variant_top2": wrong_var,
            "p50_ms": round(statistics.median(lats), 2),
            "p95_ms": round(max(lats), 2),
        }

    # --- Passage Retrieval & Context Footprint Evaluation ---
    pass_methods = ["baseline_2000_prefix_dup", "full_doc_heading_table_bm25"] + (
        ["full_doc_heading_table_bge_m3"] if with_bge else []
    )
    pass_results: dict[str, Any] = {}
    for method in pass_methods:
        ev_covered = 0
        ctx_preserved = 0
        table_cases = 0
        table_preserved = 0
        total_proj_tokens = 0
        lats = []
        for case in cases:
            # Evaluate on the ground-truth relevant docs for this case (isolating passage retrieval quality)
            rel_docs = [c for c in case["candidates"] if c.get("relevant")]
            # Deduplicate same duplicate_group
            seen_g: set[str] = set()
            unique_rel: list[dict[str, Any]] = []
            for d in rel_docs:
                g = d.get("duplicate_group")
                if g and g in seen_g:
                    continue
                if g:
                    seen_g.add(g)
                unique_rel.append(d)

            t0 = time.perf_counter()
            projected_texts: list[str] = []
            projected_json_chars = 0
            has_source_table = any(_table_lines(d["content"]) > 0 for d in unique_rel)
            if has_source_table:
                table_cases += 1

            for d in unique_rel:
                full_content = d["content"]
                if method == "baseline_2000_prefix_dup":
                    clipped = full_content[:2000]
                    chunks = [p.text for p in segment_web_passages(clipped)]
                    # Legacy tool_projection.py sent BOTH content AND passages when len > 1!
                    payload: dict[str, Any] = {"content": clipped}
                    if len(chunks) > 1:
                        payload["passages"] = [{"ref": f"web:x#p{i}", "text": ch} for i, ch in enumerate(chunks, 1)]
                    else:
                        payload["passage_refs"] = ["web:x#p1"]
                    projected_json_chars += len(json.dumps(payload, ensure_ascii=False))
                    projected_texts.append(clipped)
                elif method == "full_doc_heading_table_bm25":
                    # Measure actual production `select_relevant_passages` from web_retrieval.py
                    selected_p, total_p = select_relevant_passages(full_content, case["query"])
                    payload = {
                        "total_passages": total_p,
                        "projected_passages": len(selected_p),
                        "passages": [
                            {
                                "ref": f"web:x#p{p.index}",
                                **({"heading": p.heading} if p.heading else {}),
                                "text": p.text,
                            }
                            for p in selected_p
                        ],
                    }
                    projected_json_chars += len(json.dumps(payload, ensure_ascii=False))
                    for p in selected_p:
                        projected_texts.append(f"{p.heading}\n{p.text}" if p.heading else p.text)
                else:
                    passages_prod = segment_web_passages(full_content)
                    p_texts = [f"{p.heading}\n{p.text}" if p.heading else p.text for p in passages_prod]
                    scores = _bge_scores(case["query"], p_texts)
                    ranked_idx = sorted(range(len(passages_prod)), key=lambda i: scores[i], reverse=True)[:4]
                    selected_bge = [passages_prod[i] for i in sorted(ranked_idx)]
                    payload = {
                        "total_passages": len(passages_prod),
                        "projected_passages": len(selected_bge),
                        "passages": [
                            {
                                "ref": f"web:x#p{p.index}",
                                **({"heading": p.heading} if p.heading else {}),
                                "text": p.text,
                            }
                            for p in selected_bge
                        ],
                    }
                    projected_json_chars += len(json.dumps(payload, ensure_ascii=False))
                    for p in selected_bge:
                        projected_texts.append(f"{p.heading}\n{p.text}" if p.heading else p.text)
            lats.append((time.perf_counter() - t0) * 1000.0)
            total_proj_tokens += round(projected_json_chars / 4)
            combined = "\n".join(projected_texts).casefold()
            if all(tok.casefold() in combined for tok in case["required_evidence_tokens"]):
                ev_covered += 1
            if all(tok.casefold() in combined for tok in case["required_context_tokens"]):
                ctx_preserved += 1
            if has_source_table and any(_table_lines(t) > 0 for t in projected_texts):
                table_preserved += 1

        pass_results[method] = {
            "cases": len(cases),
            "evidence_coverage": round(ev_covered / len(cases), 4),
            "context_condition_preservation": round(ctx_preserved / len(cases), 4),
            "table_preservation": round(table_preserved / max(table_cases, 1), 4),
            "total_projected_tokens": total_proj_tokens,
            "avg_tokens_per_case": round(total_proj_tokens / len(cases), 1),
            "p50_ms": round(statistics.median(lats), 2),
            "p95_ms": round(max(lats), 2),
        }

    return {"document_ranking": doc_results, "passage_retrieval": pass_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Web Research Stage 0 Offline Benchmark")
    parser.add_argument("--with-bge", action="store_true", help="Include BGE-M3 dense reranking comparison")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    html_bench = run_html_extraction_benchmark()
    ret_bench = run_retrieval_benchmarks(with_bge=args.with_bge)
    report = {
        "html_extraction": html_bench,
        "retrieval": ret_bench,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
