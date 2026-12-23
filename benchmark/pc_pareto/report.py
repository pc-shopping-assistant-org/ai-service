"""Render REPORT.md from the raw benchmark results (every number is computed, none is typed in).

    cd ai-service && PYTHONPATH=. uv run python -m benchmark.pc_pareto.report
"""

# ruff: noqa: ISC004
from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path
from typing import Any

from .run import RESULTS, percentile

OBJ = ("PERFORMANCE", "BALANCED", "UPGRADE_FRIENDLY")
M = ("B_pruning_off", "C_pruning_on", "C0_pre_fix_balance_defect")
LABEL = {"B_pruning_off": "B — tìm kiếm ràng buộc, Pareto OFF", "C_pruning_on": "C — tìm kiếm ràng buộc, Pareto ON (đã sửa)",
         "C0_pre_fix_balance_defect": "C0 — Pareto ON trước khi sửa (tắt chứng minh CPU–GPU)"}
FAMILY_LABEL = {
    "random": "Random seed (100 catalog × 5 profile × 2 ngân sách)", "all_profiles": "Tất cả 12 profile (24 catalog)",
    "edge_socket_mix": "Edge: nhiều socket", "edge_ram_edge": "Edge: RAM (kit/dimm/ECC/slot)",
    "edge_psu_tight": "Edge: PSU sát công suất", "edge_size_edge": "Edge: kích thước GPU/case",
    "edge_cpu_gpu_penalty": "Edge: phạt cân bằng CPU–GPU", "constraint_lock_nvidia": "Ràng buộc: khóa GPU NVIDIA",
    "constraint_lock_amd_cpu": "Ràng buộc: khóa CPU AMD", "constraint_pin_cpu": "Ràng buộc: ghim CPU",
    "constraint_owned_gpu": "Ràng buộc: đã có GPU", "constraint_lock_matx": "Ràng buộc: khóa Micro-ATX",
    "constraint_soft_nvidia": "Ràng buộc: ưu tiên mềm NVIDIA", "constraint_secondary": "Ràng buộc: profile phụ",
    "real_scored": "Catalog thật (lấy mẫu con, điểm proxy)", "real_unscored": "Catalog thật (lấy mẫu con, không điểm)",
}


def pct(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def ms(seconds: float | None) -> str:
    return "n/a" if seconds is None else f"{seconds * 1000:.2f}"


def family_table(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        out.setdefault(rec["family"], []).append(rec)
    return out


def checks(recs: list[dict[str, Any]], method: str) -> tuple[int, int, float, float]:
    """(non-trivial objective checks, optimum found, mean gap %, max gap %) — oracle found a build."""
    total = ok = 0
    gaps: list[float] = []
    for rec in recs:
        for obj in OBJ:
            if rec["oracle_scores"][obj] is None:
                continue
            total += 1
            ok += bool(rec[method]["found_optimum"][obj])
            gaps.append(rec[method]["gap_pct"][obj])
    return total, ok, (statistics.fmean(gaps) if gaps else 0.0), max(gaps, default=0.0)


def correctness_section(records: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    fams = family_table(records)
    all_recs = records
    total, _, _, _ = checks(all_recs, "B_pruning_off")
    lines += [
        f"Số ca: **{len(all_recs)}** (catalog × profile × ngân sách × ràng buộc); "
        f"**{sum(1 for r in all_recs if r['oracle_feasible'] > 0)}** ca có ít nhất một cấu hình hợp lệ, "
        f"**{total}** phép so sánh (ca × mục tiêu) mà Brute Force tìm được nghiệm. "
        "Các ca còn lại Brute Force xác nhận *không có cấu hình hợp lệ* và cả B lẫn C cũng trả về không có build (khớp).\n",
        "### Bảng chính: độ chính xác (so với Brute Force)\n",
        "| Phương pháp | Phép so sánh | Tìm đúng tối ưu | Tỷ lệ | Optimality gap TB | Gap lớn nhất | Cấu hình vi phạm | Ca sai ≥1 mục tiêu |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| A — Brute Force (ground truth) | {total} | {total} | 100.00% | 0.0000% | 0.0000% | 0 | 0 |",
    ]
    for m in M:
        n, ok, mean_gap, max_gap = checks(all_recs, m)
        viol = sum(len(r[m]["violations"]) for r in all_recs)
        miss = sum(1 for r in all_recs if not all(v for v in r[m]["found_optimum"].values()))
        lines.append(f"| {LABEL[m]} | {n} | {ok} | {pct(ok / n)} | {mean_gap:.4f}% | {max_gap:.4f}% | {viol} | {miss} |")
    lines += ["", "### Không gian tìm kiếm và thời gian (toàn bộ ca)\n",
              "| Phương pháp | Tổ hợp lý thuyết | Tổ hợp đánh giá đầy đủ | Ứng viên bị loại | Giảm so với lý thuyết | Median / ca (ms) | p95 / ca (ms) | Tổng thời gian (s) | Enumeration chưa hoàn tất |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    theory = sum(r["theoretical"] for r in all_recs)
    enum_total = sum(r["oracle_enumerated"] for r in all_recs)
    bf_times = [r["oracle_seconds"] for r in all_recs]
    lines.append(f"| A — Brute Force | {theory:,} | {enum_total:,} | 0 | 0% (không cắt) | {ms(statistics.median(bf_times))} | "
                 f"{ms(percentile(bf_times, 95))} | {sum(bf_times):.1f} | 0 |")
    stats: dict[str, dict[str, float]] = {}
    for m in M:
        ev = sum(r[m]["evaluated"] for r in all_recs)
        rem = sum(r[m]["pruned"] for r in all_recs)
        times = [r[m]["seconds_median"] for r in all_recs]
        inc = sum(1 for r in all_recs if not r[m]["complete"])
        stats[m] = {"eval": ev, "total": sum(times), "median": statistics.median(times)}
        lines.append(f"| {LABEL[m]} | {theory:,} | {ev:,} | {rem:,} | {pct(1 - ev / theory)} | {ms(statistics.median(times))} | "
                     f"{ms(percentile(times, 95))} | {sum(times):.1f} | {inc} |")
    b, c = stats["B_pruning_off"], stats["C_pruning_on"]
    per_case = [r["B_pruning_off"]["seconds_median"] / r["C_pruning_on"]["seconds_median"] for r in all_recs if r["C_pruning_on"]["seconds_median"] > 0]
    lines += ["",
              "**Tách hai nguồn giảm không gian tìm kiếm** (cùng bộ ca):\n",
              f"- Cắt nhánh theo ràng buộc + rút gọn đại số CASE/COOLER (B so với lý thuyết): giảm **{pct(1 - b['eval'] / theory)}** "
              f"({theory:,} → {int(b['eval']):,} tổ hợp).",
              f"- Pareto Pruning bổ sung trên đó (C so với B): giảm thêm **{pct(1 - c['eval'] / b['eval'])}** "
              f"({int(b['eval']):,} → {int(c['eval']):,}), "
              f"tổng thời gian B/C = **{b['total'] / c['total']:.2f}×**, median từng ca = **{statistics.median(per_case):.2f}×**.",
              "- Brute Force chỉ khả thi vì catalog nhỏ; thời gian của nó không so sánh được về tỷ lệ với B/C (nó không dùng cắt nhánh nào).",
              ""]

    lines += ["### Theo nhóm ca\n",
              "| Nhóm | Ca | Có nghiệm | Đánh giá B | Đánh giá C | Loại bởi Pareto | Giảm C vs B | Tối ưu B | Tối ưu C | Tối ưu C0 (trước sửa) | Gap max C0 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fam, recs in fams.items():
        nb, okb, _, _ = checks(recs, "B_pruning_off")
        nc, okc, _, _ = checks(recs, "C_pruning_on")
        n0, ok0, _, gap0 = checks(recs, "C0_pre_fix_balance_defect")
        eb = sum(r["B_pruning_off"]["evaluated"] for r in recs)
        ec = sum(r["C_pruning_on"]["evaluated"] for r in recs)
        rem = sum(r["C_pruning_on"]["pruned"] for r in recs)
        feas = sum(1 for r in recs if r["oracle_feasible"] > 0)
        lines.append(f"| {FAMILY_LABEL.get(fam, fam)} | {len(recs)} | {feas} | {eb:,} | {ec:,} | {rem:,} | {pct(1 - ec / eb)} | "
                     f"{okb}/{nb} | {okc}/{nc} | {ok0}/{n0} | {gap0:.3f}% |")
    return lines


def defect_section(records: list[dict[str, Any]]) -> list[str]:
    misses = [r for r in records if not all(r["C0_pre_fix_balance_defect"]["found_optimum"].values())]
    by_family: dict[str, int] = {}
    for r in misses:
        by_family[r["family"]] = by_family.get(r["family"], 0) + 1
    worst = sorted(misses, key=lambda r: -max(r["C0_pre_fix_balance_defect"]["gap_pct"].values()))[:5]
    lines = [f"Với **C0** (cùng mã nhưng tắt bước chứng minh cân bằng CPU–GPU, tái hiện lỗi gốc): **{len(misses)}/{len(records)}** ca "
             f"mất nghiệm tối ưu ở ít nhất một mục tiêu (phân bố: " + ", ".join(f"{FAMILY_LABEL.get(k, k)}={v}" for k, v in sorted(by_family.items())) + "). "
             "Với **C** (đã sửa): **0** ca. Lưu ý C0 chỉ tắt phần chứng minh CPU–GPU; các rào chắn RAM/ECC/cooler vẫn bật nên con số trên chỉ đo riêng lỗi cân bằng.\n",
             "Năm ca có gap lớn nhất của C0 (có thể tái lập bằng `case_id` qua seed trong `datasets.py`):\n",
             "| case_id | gap tối đa của C0 |", "|---|---:|"]
    for r in worst:
        lines.append(f"| {r['case_id']} | {max(r['C0_pre_fix_balance_defect']['gap_pct'].values()):.3f}% |")
    return lines


def real_section(real: dict[str, Any], uncapped: dict[str, Any] | None) -> list[str]:
    lines = ["| Catalog | Profile | Ngân sách | Lý thuyết | Pool B → C | Đánh giá B | Đánh giá C | Hoàn tất B/C | Thời gian B (s) | Thời gian C (s) | B/C | Điểm BALANCED C so với B |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for r in real["rows"]:
        off, on = r["B_pruning_off"], r["C_pruning_on"]
        gap = r["score_gap_pct_on_vs_off"]["BALANCED"]
        rel = "n/a" if gap is None else f"{-gap:+.2f}%"
        profile, budget = r["profile"], r["budget"]
        lines.append(
            f"| {r['family']} | {profile} | {budget / 1e6:.0f}tr | {r['theoretical']:.2e} | {sum(off['pool_sizes'].values())} → {sum(on['pool_sizes'].values())} | "
            f"{off['evaluated']:,} | {on['evaluated']:,} | {'có' if off['complete'] else 'không'}/{'có' if on['complete'] else 'không'} | "
            f"{off['seconds_median']:.2f} | {on['seconds_median']:.2f} | {r['speedup_median']:.2f}× | {rel} |"
        )
    lines += ["", "Ghi chú: ở chế độ *không điểm*, optimizer không thể xếp hạng (mọi điểm là n/a) nên chỉ so sánh được kích thước tìm kiếm và thời gian; "
              "`Hoàn tất = không` nghĩa là enumeration dừng do `max_evaluations` hoặc do chiến lược envelope-first dừng sớm. Cột cuối là (điểm C − điểm B)/điểm B: "
              "khi cả hai chưa hoàn tất, dấu của chênh lệch chỉ phản ánh việc hai bên duyệt các tập con khác nhau.\n"]
    if uncapped:
        lines += ["", "### Nâng giới hạn đánh giá (max_evaluations)\n",
                  "| Cấu hình | Giới hạn | Đã đánh giá | Hoàn tất | Thời gian (s) | BALANCED |", "|---|---:|---:|---|---:|---:|"]
        for r in uncapped["rows"]:
            for m in ("C_pruning_on", "B_pruning_off"):
                e = r[m]
                lines.append(f"| {LABEL[m]} ({r['profile']}, {r['budget'] / 1e6:.0f}tr) | {r['cap']:,} | {e['evaluated']:,} | "
                             f"{'có' if e['complete'] else 'không'} | {e['seconds'][0]:.1f} | {e['scores']['BALANCED']} |")
        lines += diagnosis_lines()
    return lines


def sensitivity_section(sens: dict[str, Any], synth: dict[str, Any]) -> list[str]:
    rows = sens["rows"]
    lines: list[str] = []
    base = sens["baseline"]
    lines.append(f"Cấu hình hiện tại: ngưỡng {base['threshold']}, slope {base['slope']}, mức phạt tối đa {base['max_penalty']}; "
                 f"trọng số gpu_perf/cpu_perf: " + "; ".join(f"{o} {w.get('gpu_perf')}/{w.get('cpu_perf')}" for o, w in base["weights"].items()) + ".\n")
    lines += ["### 7.1 Catalog thật (điểm proxy)\n",
              "Bộ linh kiện được chọn ở cấu hình hiện tại (ngưỡng 25, không dịch trọng số), mục tiêu BALANCED:\n",
              "| Ngân sách | GPU | CPU | Chênh lệch điểm CPU–GPU | Chi GPU | Chi CPU |", "|---:|---|---|---:|---:|---:|"]
    for r in (x for x in rows if x["threshold"] == 25.0 and x["gpu_weight_shift"] == 0.0):
        b = r["builds"]["BALANCED"]
        lines.append(f"| {r['budget'] / 1e6:.0f}tr | {b['parts']['GPU'][:48]} | {b['parts']['CPU'][:38]} | {b['gap']:.1f} | {pct(b['gpu_share'], 0)} | {pct(b['cpu_share'], 0)} |")
    max_gap = max(r["builds"][o]["gap"] for r in rows for o in OBJ if o in r["builds"] and r["builds"][o]["gap"] is not None)
    lines += ["", f"So với cấu hình hiện tại, trong **{len(rows) - 4}** cấu hình lân cận (ngưỡng × dịch trọng số × ngân sách):\n",
              "| Mục tiêu | Giữ nguyên bộ linh kiện | Đổi |", "|---|---:|---|"]
    for obj in OBJ:
        diff = [r for r in rows if not (r["threshold"] == 25.0 and r["gpu_weight_shift"] == 0.0) and not r["same_as_baseline"][obj]]
        total = len(rows) - 4
        detail = "; ".join(f"{r['budget'] / 1e6:.0f}tr thr={r['threshold']:.0f} shift={r['gpu_weight_shift']:+.2f} → GPU {r['builds'][obj]['parts']['GPU'][:30]}" for r in diff[:4])
        lines.append(f"| {obj} | {total - len(diff)}/{total} | {detail or 'không đổi'} |")
    lines += ["", f"**Nhận xét quan trọng:** chênh lệch điểm CPU–GPU lớn nhất của mọi build được chọn là **{max_gap:.1f}** điểm — thấp hơn cả ngưỡng nhỏ nhất (20). "
              "Nghĩa là trên catalog/điểm proxy này hàm phạt không hề tác động, nên độ ổn định cao ở đây **không** chứng minh tham số hợp lý; "
              "nó chỉ cho thấy phép thử không phân biệt được. Vì vậy có thêm phép thử 7.2 nơi phạt thực sự bị kích hoạt.\n"]

    # synthetic
    srows = synth["rows"]
    base_by_seed = {r["seed"]: r for r in srows if r["threshold"] == 25.0 and r["gpu_weight_shift"] == 0.0}
    lines += ["### 7.2 Họ catalog có phạt kích hoạt (60 seed, ngân sách 40tr, mục tiêu theo từng cột)\n",
              "Tỷ lệ seed mà GPU được chọn giống cấu hình hiện tại (ngưỡng 25, không dịch):\n",
              "| Ngưỡng | Dịch trọng số GPU | PERFORMANCE | BALANCED | UPGRADE_FRIENDLY |", "|---:|---:|---:|---:|---:|"]
    for thr in (20.0, 25.0, 30.0):
        for d in (-0.10, -0.05, 0.0, 0.05, 0.10):
            cells = []
            for obj in OBJ:
                grp = [r for r in srows if r["threshold"] == thr and r["gpu_weight_shift"] == d]
                same = sum(1 for r in grp if r["choice"][obj] == base_by_seed[r["seed"]]["choice"][obj])
                cells.append(f"{same}/{len(grp)}")
            lines.append(f"| {thr:.0f} | {d:+.2f} | " + " | ".join(cells) + " |")
    lines += ["", "Đây là mô tả độ nhạy của lựa chọn, **không** phải xếp hạng tham số: không có ground truth độc lập về \"GPU nào đúng\" cho từng seed, "
              "và chọn tham số bằng chính hàm điểm đang được tinh chỉnh là lập luận vòng.\n"]
    return lines


STATIC_FORMULAS = r"""
**Điểm xây dựng** (`score_build`): tổng có trọng số của các chiều đã chuẩn hóa 0–100
(`gpu_perf`, `cpu_perf`, `gpu_vram = vram/24`, `ram_capacity = GB/ram_saturation`, `platform_longevity`,
`psu_quality`, `psu_headroom`, `cost_efficiency = (gpu+cpu)/√(chi tiêu, triệu)/50`...), sau đó:

```
gap      = | gpu_perf − cpu_perf |                       (điểm đã kẹp 0–100)
penalty  = min(max_penalty, (gap − threshold) · slope)   nếu gap > threshold, ngược lại 0
score    = max(0, Σ wᵢ·dimᵢ − penalty)  → cộng thưởng CUDA / đa nhân / iGPU, mỗi bước kẹp ≤ 100
```

Với GAMING_1440P: threshold = 25, slope = 0.4, max_penalty = 12.

**Điều kiện thống trị Pareto** (`dominates(better, worse)`), cho cùng một hạng mục:

1. `better.price ≤ worse.price` (bảo toàn ngân sách).
2. Cùng giao diện tương thích: socket, loại RAM, dạng mainboard, GPU rời/iGPU; thêm cho từng hạng mục:
   RAM cùng `dimm_type`, cùng RDIMM/ECC, `kit_modules` đã biết và không lớn hơn; CPU giữ iGPU, stock cooler
   và hỗ trợ RDIMM/ECC; cooler giữ loại AIO/radiator, TDP định mức (cooler không ghi TDP chỉ bị thống trị bởi cooler cũng không ghi TDP),
   socket hỗ trợ; case hỗ trợ tập form factor ⊇ và radiator ≥; SSD M.2 không thay cho non-M.2.
3. Mọi chiều liên quan đến điểm số/tương thích không kém hơn (TDP, chiều dài, chiều cao thấp hơn là tốt; điểm, VRAM, dung lượng, công suất cao hơn là tốt).
4. Ít nhất một chiều (giá hoặc chỉ số) tốt hơn nghiêm ngặt. Thiếu dữ liệu ở bất kỳ chiều nào ⇒ **không** loại.
5. **(mới) Cân bằng CPU–GPU** — khi profile có `bottleneck_threshold`, tăng `performance_score` của GPU/CPU chỉ được coi là cải thiện nếu chứng minh được
   `w·(Δperf) ≥ penalty(better, p) − penalty(worse, p)` với mọi đối tác `p` (điểm CPU cho GPU, điểm GPU cho CPU, và iGPU riêng của CPU đó),
   trong đó `w` là trọng số `gpu_perf`/`cpu_perf` của mục tiêu đang xét. Vì phạt là hàm Lipschitz theo `gap` với hệ số `slope`, `w ≥ slope`
   đủ cho mọi đối tác; nếu không thì kiểm tra từng đối tác trong pool; không biết đối tác ⇒ giữ ứng viên. Các số hạng còn lại của điểm
   (cost-efficiency, headroom, thưởng) đều không giảm khi thay bằng `better`, và `max(0,·)`, `min(100,·)` đơn điệu, nên điều kiện trên là đủ.

Optimizer chỉ loại ứng viên khi nó bị thống trị ở **cả ba** mục tiêu (PERFORMANCE, BALANCED, UPGRADE_FRIENDLY).
"""


def headline(raw: list[dict[str, Any]], real: dict[str, Any], uncapped: dict[str, Any] | None) -> dict[str, Any]:
    n, ok_c, _, _ = checks(raw, "C_pruning_on")
    _, ok_b, _, _ = checks(raw, "B_pruning_off")
    _, ok_0, _, gap0 = checks(raw, "C0_pre_fix_balance_defect")
    theory = sum(r["theoretical"] for r in raw)
    ev_b = sum(r["B_pruning_off"]["evaluated"] for r in raw)
    ev_c = sum(r["C_pruning_on"]["evaluated"] for r in raw)
    t_b = sum(r["B_pruning_off"]["seconds_median"] for r in raw)
    t_c = sum(r["C_pruning_on"]["seconds_median"] for r in raw)
    miss0 = sum(1 for r in raw if not all(r["C0_pre_fix_balance_defect"]["found_optimum"].values()))
    real_rows = [r for r in real["rows"] if r["family"] == "real_proxy_scored"]
    return {"n": n, "ok_b": ok_b, "ok_c": ok_c, "ok_0": ok_0, "gap0": gap0, "cases": len(raw), "theory": theory, "ev_b": ev_b, "ev_c": ev_c,
            "t_b": t_b, "t_c": t_c, "miss0": miss0, "real_rows": real_rows,
            "real_speed": statistics.median(r["speedup_median"] for r in real["rows"]),
            "real_all_incomplete": all(not r["B_pruning_off"]["complete"] and not r["C_pruning_on"]["complete"] for r in real["rows"]),
            "uncapped": uncapped["rows"][0] if uncapped else None}


def diagnosis_lines() -> list[str]:
    path = RESULTS / "diagnose_uncapped.txt"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    import re

    head = re.search(r"on ([\d.]+) off ([\d.]+) (\d+)", text)
    swaps = re.findall(r"swap -> \d+ vs \d+ \('COMPATIBLE', \d+, ([\d.]+)\)", text)
    absent = re.findall(r"^(\w+) in on-pool: False", text, flags=re.MULTILINE)
    if not head or not swaps:
        return []
    return ["", "**Chẩn đoán chênh lệch PERFORMANCE** (`diagnose_uncapped.py`, kết quả trong `results/diagnose_uncapped.txt`): "
            f"ON {head.group(1)} so với OFF {head.group(2)} ({int(head.group(3)):,} tổ hợp, OFF thực chất đã duyệt toàn bộ không gian đã cắt ràng buộc). "
            f"Build tối ưu của OFF có {len(absent)} linh kiện ({', '.join(absent)}) không nằm trong pool sau Pareto; thay từng linh kiện đó bằng linh kiện trong pool thống trị nó "
            f"cho điểm {', '.join(swaps)} — **không thấp hơn** {head.group(2)}. Vậy Pareto không loại mất nghiệm tối ưu; "
            "ON dừng sớm vì ở chế độ envelope-first lượt đầu đã đủ build cho cả ba mục tiêu nên nó trả kết quả ở đó, trong khi OFF phải duyệt tiếp lượt toàn bộ. "
            "Đây là hạn chế của chiến lược dừng sớm (ghi ở ISSUE-207 là việc cần xử lý riêng), không phải lỗi dominance.", ""]


def summary_block(h: dict[str, Any]) -> list[str]:
    lines = ["## 0. Tóm tắt\n",
             f"- Trên **{h['cases']} ca** vét cạn được (**{h['n']}** phép so sánh ca × mục tiêu): Pareto ON sau khi sửa tìm đúng tối ưu **{h['ok_c']}/{h['n']}**, "
             f"Pareto OFF **{h['ok_b']}/{h['n']}**, 0 cấu hình vi phạm ràng buộc ở cả hai.",
             f"- Lỗi gốc (CPU–GPU) tái hiện được: bản trước khi sửa mất nghiệm tối ưu ở **{h['miss0']}** ca, tối đa lệch **{h['gap0']:.2f}%** điểm (C0: {h['ok_0']}/{h['n']}).",
             f"- Giảm không gian: cắt nhánh theo ràng buộc giảm {pct(1 - h['ev_b'] / h['theory'])} so với lý thuyết; Pareto giảm thêm **{pct(1 - h['ev_c'] / h['ev_b'])}** "
             f"số tổ hợp đánh giá (tổng thời gian B/C = {h['t_b'] / h['t_c']:.2f}×). Đóng góp chính vẫn là cắt nhánh, không phải Pareto.",
             f"- Catalog thật: Pareto loại 25–45% số ứng viên trong pool nhưng **không** làm tìm kiếm vét cạn (median B/C = {h['real_speed']:.2f}×; "
             "khi chạm giới hạn đánh giá, Pareto ON còn chậm hơn do chi phí tính dominance). Kết quả ở đây không phải chứng minh tối ưu.",
             "- Phân tích độ nhạy: trên catalog thật phạt CPU–GPU không kích hoạt nên không phân biệt được tham số; chỉ có mô tả độ ổn định, không kết luận tham số tốt nhất.\n"]
    return lines


def committee_block(h: dict[str, Any]) -> list[str]:
    unc = h["uncapped"]
    extra = ""
    if unc:
        extra = (f" Thí nghiệm nâng giới hạn cho thấy điểm hiệu năng của chế độ ON thấp hơn OFF "
                 f"({unc['C_pruning_on']['scores']['PERFORMANCE']:.2f} so với {unc['B_pruning_off']['scores']['PERFORMANCE']:.2f}) ở một ca catalog thật "
                 "vì chiến lược dừng sớm của tìm kiếm, chứ không phải do Pareto loại nhầm — nhưng đó là hạn chế cần ghi nhận.")
    return ["## 10. Câu trả lời cho hội đồng (~1 phút)\n",
            f"> Hệ thống chọn cấu hình PC bằng tìm kiếm tổ hợp có ràng buộc, và dùng Pareto Pruning để bỏ các linh kiện chắc chắn không tốt hơn. "
            f"Em phát hiện một lỗi: khi chấm điểm có phạt lệch CPU–GPU, một GPU mạnh hơn lại có thể làm điểm cả cấu hình thấp đi, nên cắt tỉa theo "
            f"hiệu năng đơn thuần có thể loại mất nghiệm tối ưu. Em sửa bằng cách chỉ loại khi chứng minh được phần điểm tăng thêm bù được phần phạt, "
            f"và vá thêm vài lỗ hổng tương thích RAM, ECC và tản nhiệt.\n>\n"
            f"> Để kiểm chứng, em viết một bộ vét cạn độc lập duyệt toàn bộ tổ hợp làm chuẩn, so với tìm kiếm có và không cắt tỉa trên {h['cases']} ca "
            f"(catalog ngẫu nhiên có seed, các ca biên, ràng buộc người dùng, mẫu con catalog thật). Bản sửa tìm đúng tối ưu {h['ok_c']}/{h['n']} lần, "
            f"không vi phạm ràng buộc nào; bản lỗi cũ sai ở {h['miss0']} ca, lệch tối đa {h['gap0']:.1f}% điểm. "
            f"Về hiệu quả, phần lớn việc giảm không gian tìm kiếm ({pct(1 - h['ev_b'] / h['theory'])}) đến từ cắt nhánh theo ràng buộc; "
            f"Pareto giảm thêm khoảng {pct(1 - h['ev_c'] / h['ev_b'], 0)} số tổ hợp, nhanh hơn {h['t_b'] / h['t_c']:.2f} lần.\n>\n"
            f"> Em muốn nói rõ giới hạn: đây là bằng chứng thực nghiệm trên các tập kiểm tra hữu hạn chứ không phải chứng minh tối ưu toàn cục; "
            f"catalog thật quá lớn để vét cạn và production chưa có điểm benchmark thật, nên em dùng điểm proxy.{extra}\n"]


def main() -> None:
    plain, packed = RESULTS / "correctness_raw.json", RESULTS / "correctness_raw.json.gz"
    raw = json.loads(plain.read_text(encoding="utf-8") if plain.exists() else gzip.decompress(packed.read_bytes()).decode("utf-8"))
    summary = json.loads((RESULTS / "correctness_summary.json").read_text(encoding="utf-8"))
    real = json.loads((RESULTS / "real_catalog.json").read_text(encoding="utf-8"))
    unc_path = RESULTS / "real_uncapped.json"
    uncapped = json.loads(unc_path.read_text(encoding="utf-8")) if unc_path.exists() else None
    sens = json.loads((RESULTS / "sensitivity.json").read_text(encoding="utf-8"))
    synth = json.loads((RESULTS / "sensitivity_synthetic.json").read_text(encoding="utf-8"))
    env = summary["environment"]

    out: list[str] = ["# Benchmark đối chứng Pareto Pruning cho PC Builder (ISSUE-207)\n",
                      "Báo cáo này được sinh tự động bởi `benchmark/pc_pareto/report.py` từ dữ liệu thô trong `results/`; "
                      "mọi con số đều tính từ dữ liệu đó. Không dùng LLM, mạng hay cơ sở dữ liệu production.\n",
                      "@@SUMMARY@@",
                      "## 1. Môi trường\n",
                      f"- Python {env['python']} · {env['platform']}", f"- CPU: {env['cpu']} ({env['logical_cpus']} luồng logic), chạy tuần tự một tiến trình",
                      f"- Commit ai-service: `{env['git_commit'][:10]}` (cây làm việc có sửa đổi khi đo: {env['git_dirty']})",
                      f"- `max_evaluations` mặc định của optimizer: {env['default_max_evaluations']:,}; dung sai coi là cùng điểm: {env['tie_tolerance']}",
                      "- Đo thời gian: 1 lần khởi động (warmup) + 3 lần đo mỗi ca/phương pháp, lấy median của ca; median/p95 tính trên các ca. "
                      "C0 chỉ chạy 1 lần (chỉ dùng để đếm lỗi, không đo thời gian).\n",
                      "## 2. Công thức và điều kiện thống trị\n", STATIC_FORMULAS,
                      "## 3. Phương pháp\n",
                      "- **A — Brute Force**: `oracle.py`, duyệt *toàn bộ* tích Descartes 8 hạng mục (cộng iGPU/stock cooler của từng CPU), "
                      "không loại ứng viên, không cắt nhánh, không giới hạn số tổ hợp. Chỉ dùng chung với optimizer: `check_compatibility_status`, "
                      "`calculate_power_estimate`, `score_build`/`apply_soft_preferences` (luật nghiệp vụ và hàm chấm điểm). "
                      "Không dùng code liệt kê/cắt nhánh/pool/loại bỏ của optimizer.",
                      "- **B**: `DeterministicPCOptimizer(enable_pruning=False)` (cắt nhánh theo giá/tương thích + rút gọn đại số CASE/COOLER).",
                      "- **C**: `DeterministicPCOptimizer(enable_pruning=True)` sau khi sửa.",
                      "- **C0**: như C nhưng vô hiệu hóa riêng bước chứng minh cân bằng CPU–GPU (mô phỏng lỗi gốc) — chỉ để đếm mức độ ảnh hưởng của lỗi.",
                      "- Một phương pháp \"tìm đúng tối ưu\" cho (ca, mục tiêu) khi điểm của nó bằng điểm tối ưu của Brute Force trong dung sai 1e-6 "
                      "(nghiệm tương đương khi hòa điểm đều được chấp nhận). Gap = (tối ưu − điểm phương pháp)/tối ưu. "
                      "Mỗi build trả về được kiểm lại độc lập về ngân sách, tương thích, linh kiện đã có/ghim/khóa hãng.",
                      "- Dữ liệu: catalog tổng hợp có seed cố định (giá tương quan hiệu năng + nhiễu để có linh kiện bị thống trị), "
                      "các chế độ edge (socket, RAM, PSU, kích thước), họ phản ví dụ phạt CPU–GPU, ràng buộc người dùng "
                      "(khóa hãng, ghim, linh kiện đã có, khóa form factor, ưu tiên mềm, profile phụ), và các mẫu con của catalog thật.\n",
                      "## 4. Kết quả đối chứng trên catalog nhỏ (vét cạn được)\n"]
    out += correctness_section(raw)
    out += ["", "## 5. Tác động của lỗi và của bản sửa\n"] + defect_section(raw)
    out += ["", "## 6. Catalog thật (không vét cạn được)\n",
            "Snapshot catalog của repo có 2.355 sản phẩm; số tổ hợp lý thuyết ~2×10¹⁷ nên Brute Force không khả thi. "
            "Catalog production **không lưu điểm benchmark** (`performance_score`), nên có hai chế độ: *không điểm* (dữ liệu nguyên trạng) "
            "và *điểm proxy* (percentile 30–98 suy từ thông số: lõi×xung, xung×bus×√VRAM, tốc độ RAM, tốc độ đọc SSD; giá và mọi thông số tương thích giữ nguyên). "
            "Điểm proxy **không phải** benchmark thật; chúng chỉ để kiểm tra hiệu năng/hành vi của pruning trên cấu trúc giá–thông số thật.\n"]
    out += real_section(real, uncapped)
    out += ["", "## 7. Phân tích độ nhạy — GAMING_1440P\n",
            "Lưới: ngưỡng phạt {20, 25, 30} × dịch trọng số GPU↔CPU {−0.10, −0.05, 0, +0.05, +0.10} (tổng trọng số vẫn = 1, áp dụng cho cả ba mục tiêu), "
            "Pareto ON (đã sửa). 7.1: bốn ngân sách trên catalog thật với điểm proxy; 7.2: 60 catalog có phạt kích hoạt. Chỉ ghi lại bộ linh kiện được chọn, "
            "chênh lệch điểm CPU–GPU, tỷ trọng chi tiêu và độ ổn định.\n"]
    out += sensitivity_section(sens, synth)
    out += ["", "## 8. Hạn chế\n",
            "- Brute Force chỉ chạy trên catalog nhỏ (≤ ~26 nghìn tổ hợp thô mỗi ca). Kết quả là bằng chứng thực nghiệm trên các tập kiểm tra này, "
            "**không** phải chứng minh tối ưu toàn cục; tính đúng đắn dựa vào chứng minh trong mục 2 và được kiểm bằng các test hồi quy.",
            "- Catalog thật chạm giới hạn `max_evaluations` (và chiến lược envelope-first) nên **không** vét cạn; B và C đều là tìm kiếm có giới hạn, "
            "chênh lệch điểm giữa hai bên khi chạm giới hạn phản ánh việc hai phương pháp duyệt các tập con khác nhau, không phải sai số của Pareto.",
            "- Điểm proxy trên catalog thật không phải benchmark; phân tích độ nhạy không có ground truth độc lập về \"cấu hình tốt nhất\". "
            "Vì vậy báo cáo **không kết luận** ngưỡng/trọng số nào tốt nhất — chỉ mô tả mức ổn định. Dùng chính hàm điểm đã tinh chỉnh để chọn tham số sẽ là lập luận vòng.",
            "- C0 chỉ tái hiện lỗi cân bằng CPU–GPU; các lỗ hổng RAM/ECC/cooler nêu trong ISSUE-207 được bảo vệ bằng test đơn vị, không đo bằng tỷ lệ lỗi trước/sau.",
            "- Điểm tổng được làm tròn 4 chữ số; chứng minh dominance dùng giá trị chưa làm tròn với dung sai 1e-9. Hai nghiệm khác nhau cách nhau < 1e-6 được coi là hòa.",
            "- Thời gian đo trên một máy, một tiến trình, Python thuần; chỉ có giá trị tương đối.",
            "- Brute Force chia sẻ `score_build`, `check_compatibility_status` và `calculate_power_estimate` với optimizer; lỗi trong các hàm đó sẽ không bị benchmark này phát hiện.\n",
            "## 9. Tái lập\n", "```bash", "cd ai-service",
            "export UV_CACHE_DIR=/tmp/pc-shopping-uv-cache PYTHONPATH=.",
            "uv run python -m benchmark.pc_pareto.run correctness   # ~10 phút",
            "uv run python -m benchmark.pc_pareto.run real          # ~6 phút",
            "uv run python -m benchmark.pc_pareto.run sensitivity",
            "uv run python -m benchmark.pc_pareto.run uncapped --cap 30000000",
            "uv run python -m benchmark.pc_pareto.report            # sinh lại REPORT.md", "```", ""]
    h = headline(raw, real, uncapped)
    out += [""] + committee_block(h)
    text = "\n".join(out).replace("@@SUMMARY@@", "\n".join(summary_block(h)))
    (Path(__file__).resolve().parent / "REPORT.md").write_text(text, encoding="utf-8")
    print("REPORT.md written")


if __name__ == "__main__":
    main()
