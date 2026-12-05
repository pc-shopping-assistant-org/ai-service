"""FastAPI server for the PC Shopping LLM benchmark visualization & comparison UI."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from benchmark.web.aggregator import (
    DEFAULT_CORE_SUITE_PATH,
    DEFAULT_RESULTS_ROOT,
    build_comparison_report,
    discover_runs,
    extract_case_detail,
    load_core_suite,
    load_run_metadata,
    load_run_records,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_run_dir(results_root: Path, run_rel: str) -> Path:
    if not run_rel:
        raise HTTPException(status_code=400, detail="Run path is required")
    base = results_root.resolve()
    target = (base / run_rel).resolve()
    if target != base and base not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid run path")
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_rel}")
    return target


def _load_pair_sides(
    results_root: Path,
    left_run: str | None,
    right_run: str | None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    str | None,
    str | None,
    bool,
    bool,
]:
    if not left_run and not right_run:
        return [], [], {}, {}, "Model A", "Model B", False, False

    if left_run and (not right_run or left_run == right_run):
        run_dir = _resolve_run_dir(results_root, left_run)
        meta = load_run_metadata(run_dir)
        records, is_live = load_run_records(run_dir)
        models = list(meta.get("models") or [])
        if not models and records:
            models = sorted({str(r.get("model_name") or "") for r in records if r.get("model_name")})

        if len(models) >= 2:
            m_left, m_right = models[0], models[1]
            l_recs = [r for r in records if r.get("model_name") == m_left]
            r_recs = [r for r in records if r.get("model_name") == m_right]
            return l_recs, r_recs, meta, meta, m_left, m_right, is_live, is_live

        m_left = models[0] if models else "Model A"
        return records, [], meta, {}, m_left, "Unselected", is_live, False

    l_recs: list[dict[str, Any]] = []
    r_recs: list[dict[str, Any]] = []
    l_meta: dict[str, Any] = {}
    r_meta: dict[str, Any] = {}
    l_live = False
    r_live = False

    if left_run:
        l_dir = _resolve_run_dir(results_root, left_run)
        l_meta = load_run_metadata(l_dir)
        l_recs, l_live = load_run_records(l_dir)

    if right_run:
        r_dir = _resolve_run_dir(results_root, right_run)
        r_meta = load_run_metadata(r_dir)
        r_recs, r_live = load_run_records(r_dir)

    l_name = (l_meta.get("models") or [None])[0] or (
        l_recs[0].get("model_name") if l_recs else "Model A"
    )
    r_name = (r_meta.get("models") or [None])[0] or (
        r_recs[0].get("model_name") if r_recs else "Model B"
    )
    return l_recs, r_recs, l_meta, r_meta, l_name, r_name, l_live, r_live


def create_app(
    results_root: Path = DEFAULT_RESULTS_ROOT,
    core_suite_path: Path = DEFAULT_CORE_SUITE_PATH,
) -> FastAPI:
    app = FastAPI(title="PC Shopping LLM Benchmark UI", version="1.0.0")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="UI static assets not found")
        return FileResponse(index_file)

    @app.get("/api/runs")
    async def list_runs() -> dict[str, Any]:
        suite = load_core_suite(core_suite_path)
        runs = discover_runs(results_root)
        return {
            "runs": runs,
            "total_core_cases": len(suite["cases"]),
            "groups": suite["groups"],
        }

    @app.get("/api/compare")
    async def compare_runs(
        left_run: str | None = Query(default=None),
        right_run: str | None = Query(default=None),
    ) -> dict[str, Any]:
        suite = load_core_suite(core_suite_path)
        l_recs, r_recs, l_meta, r_meta, l_name, r_name, l_live, r_live = _load_pair_sides(
            results_root, left_run, right_run
        )
        return build_comparison_report(
            l_recs,
            r_recs,
            l_meta,
            r_meta,
            suite,
            left_label=l_name,
            right_label=r_name,
            left_is_live=l_live,
            right_is_live=r_live,
        )

    @app.get("/api/case/{case_id}")
    async def case_detail(
        case_id: str,
        left_run: str | None = Query(default=None),
        right_run: str | None = Query(default=None),
    ) -> dict[str, Any]:
        suite = load_core_suite(core_suite_path)
        core_case = suite["by_id"].get(case_id)
        if not core_case:
            raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")

        l_recs, r_recs, *_ = _load_pair_sides(results_root, left_run, right_run)
        l_rec = next((r for r in l_recs if r.get("case_id") == case_id), None)
        r_rec = next((r for r in r_recs if r.get("case_id") == case_id), None)
        return extract_case_detail(case_id, l_rec, r_rec, core_case)

    @app.get("/api/stream")
    async def stream_progress(
        left_run: str | None = Query(default=None),
        right_run: str | None = Query(default=None),
    ) -> StreamingResponse:
        async def event_generator():
            last_sig = ""
            while True:
                sig_parts = []
                for rel in (left_run, right_run):
                    if not rel:
                        continue
                    try:
                        rdir = _resolve_run_dir(results_root, rel)
                    except HTTPException:
                        continue
                    for fname in ("scenario-results.checkpoint.jsonl", "scenario-results.jsonl"):
                        fpath = rdir / fname
                        if fpath.is_file():
                            st = fpath.stat()
                            sig_parts.append(f"{rel}/{fname}:{st.st_mtime_ns}:{st.st_size}")
                sig = "|".join(sig_parts)
                if sig != last_sig:
                    last_sig = sig
                    suite = load_core_suite(core_suite_path)
                    l_recs, r_recs, l_meta, r_meta, l_name, r_name, l_live, r_live = _load_pair_sides(
                        results_root, left_run, right_run
                    )
                    payload = build_comparison_report(
                        l_recs,
                        r_recs,
                        l_meta,
                        r_meta,
                        suite,
                        left_label=l_name,
                        right_label=r_name,
                        left_is_live=l_live,
                        right_is_live=r_live,
                    )
                    yield f"event: update\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                else:
                    yield ": keepalive\n\n"
                await asyncio.sleep(1.5)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the benchmark web UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()

    import uvicorn

    application = create_app(results_root=args.results_dir)
    uvicorn.run(application, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
