(() => {
  const state = {
    runs: [],
    groups: {},
    leftRun: "",
    rightRun: "",
    data: null,
    activeTab: "overview",
    liveEnabled: true,
    sse: null,
    selectedCaseId: "CORE-S1-01",
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return `${(v * 100).toFixed(1)}%`;
  }

  function fmtMs(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    if (v >= 1000) return `${(v / 1000).toFixed(2)}s`;
    return `${Math.round(v)}ms`;
  }

  function fmtNum(v, digits = 0) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toLocaleString(undefined, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function outcomeBadge(status, critical = false) {
    const map = {
      PASS: "bg-emerald-50 text-emerald-700 border-emerald-200",
      FAIL: "bg-rose-50 text-rose-700 border-rose-200",
      SYSTEM_FAILURE: "bg-amber-50 text-amber-800 border-amber-200",
      DATASET_INVALID: "bg-purple-50 text-purple-700 border-purple-200",
      PENDING: "bg-slate-100 text-slate-500 border-slate-200",
    };
    const cls = map[status] || "bg-slate-100 text-slate-700 border-slate-200";
    const critTag = critical
      ? `<span class="ml-1 px-1.5 py-0.5 rounded bg-red-600 text-white text-[10px] font-bold">CRIT</span>`
      : "";
    return `<span class="inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-semibold ${cls}">${esc(status)}</span>${critTag}`;
  }

  function pairBadge(pairStatus, leftName, rightName) {
    const map = {
      left_win: { cls: "bg-indigo-50 text-indigo-700 border-indigo-200", label: "A Win", title: `${shortModel(leftName)} Pass, ${shortModel(rightName)} Fail` },
      right_win: { cls: "bg-emerald-50 text-emerald-700 border-emerald-200", label: "B Win", title: `${shortModel(rightName)} Pass, ${shortModel(leftName)} Fail` },
      both_pass: { cls: "bg-slate-100 text-slate-700 border-slate-200", label: "Both Pass", title: "Both models passed" },
      both_fail: { cls: "bg-rose-50 text-rose-700 border-rose-200", label: "Both Fail", title: "Both models failed" },
      excluded_system_failure: { cls: "bg-amber-50 text-amber-800 border-amber-200", label: "Sys Fail", title: "Excluded due to SYSTEM_FAILURE" },
      pending: { cls: "bg-slate-50 text-slate-400 border-slate-200", label: "Pending", title: "Not run yet" },
    };
    const info = map[pairStatus] || { cls: "bg-slate-100 text-slate-600 border-slate-200", label: pairStatus, title: pairStatus };
    return `<span title="${esc(info.title)}" class="inline-flex items-center whitespace-nowrap px-2 py-0.5 rounded-full border text-[11px] font-semibold ${info.cls}">${esc(info.label)}</span>`;
  }

  function compactReason(reason) {
    if (!reason) return "";
    const s = String(reason).trim();
    if (s.includes("REACT_VALIDATION_EXHAUSTED")) return "M7: Validation exhausted";
    return s.length > 56 ? `${s.slice(0, 53)}…` : s;
  }

  function shortModel(name) {
    if (!name) return "Model";
    const parts = String(name).split("/");
    return parts[parts.length - 1];
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("border-indigo-600", active);
      btn.classList.toggle("text-indigo-600", active);
      btn.classList.toggle("border-transparent", !active);
      btn.classList.toggle("text-slate-600", !active);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `tab-${tabName}`);
    });
  }

  function populateRunSelectors() {
    const leftSel = $("leftRunSelect");
    const rightSel = $("rightRunSelect");
    const opts = [`<option value="">— Select run —</option>`];
    for (const run of state.runs) {
      const modelsStr = (run.models || []).map(shortModel).join(" + ") || "unknown";
      const liveTag = run.is_live ? " [LIVE]" : "";
      const label = `${modelsStr} · ${run.run_id} (${run.pass_count}/${run.total_records})${liveTag}`;
      opts.push(`<option value="${esc(run.id)}">${esc(label)}</option>`);
    }
    leftSel.innerHTML = opts.join("");
    rightSel.innerHTML = opts.join("");

    if (!state.leftRun && state.runs.length > 0) {
      // Auto-pick: prefer a paired run, else latest gemini vs latest qwen, else top 2 runs
      const paired = state.runs.find((r) => (r.models || []).length >= 2 && r.total_records > 0);
      if (paired) {
        state.leftRun = paired.id;
        state.rightRun = paired.id;
      } else {
        const geminiRun = state.runs.find((r) => r.id.startsWith("gemini/") && r.total_records > 0) || state.runs.find((r) => r.id.startsWith("gemini/"));
        const qwenRun = state.runs.find((r) => r.id.startsWith("qwen/") && r.total_records > 0) || state.runs.find((r) => r.id.startsWith("qwen/"));
        state.leftRun = (geminiRun || state.runs[0]).id;
        state.rightRun = (qwenRun || state.runs[Math.min(1, state.runs.length - 1)]).id;
      }
    }
    leftSel.value = state.leftRun;
    rightSel.value = state.rightRun;
  }

  function populateFilters(groups) {
    const grpSel = $("matrixGroupFilter");
    const current = grpSel.value || "ALL";
    const opts = [`<option value="ALL">All Groups (S1–S8)</option>`];
    for (const grp of Object.keys(groups).sort()) {
      opts.push(`<option value="${esc(grp)}">${esc(grp)} · ${esc(groups[grp])}</option>`);
    }
    grpSel.innerHTML = opts.join("");
    grpSel.value = current;
  }

  function renderAll() {
    const d = state.data;
    if (!d) return;

    const left = d.models.left;
    const right = d.models.right;
    const leftShort = shortModel(left.name);
    const rightShort = shortModel(right.name);

    $("thLeftModel").textContent = `${leftShort}${left.is_live ? " (LIVE)" : ""}`;
    $("thRightModel").textContent = `${rightShort}${right.is_live ? " (LIVE)" : ""}`;
    $("thGrpLeft").textContent = `${leftShort} TSR`;
    $("thGrpRight").textContent = `${rightShort} TSR`;
    $("thMatLeft").textContent = leftShort;
    $("thMatRight").textContent = rightShort;

    renderKpiStrip(d, leftShort, rightShort);
    renderSection101(d, leftShort, rightShort);
    renderQualityBars(d, leftShort, rightShort);
    renderSection102(d, leftShort, rightShort);
    renderMatrix(d, leftShort, rightShort);
    renderSection103(d, leftShort, rightShort);
    populateInspectorSelect(d);
    if (state.selectedCaseId) {
      loadCaseInspector(state.selectedCaseId);
    }
  }

  function renderKpiStrip(d, leftShort, rightShort) {
    const lSum = d.models.left.summary;
    const rSum = d.models.right.summary;
    const lTsr = lSum.metrics.Q1_TSR?.score;
    const rTsr = rSum.metrics.Q1_TSR?.score;
    const paired = d.section_10_2.paired;
    const delta = paired.delta_tsr;

    const cards = [
      {
        title: `${leftShort} TSR`,
        value: fmtPct(lTsr),
        sub: `${lSum.pass}/${lSum.scored} scored · ${lSum.system_failure} sys fail`,
        accent: "border-l-4 border-l-indigo-500",
      },
      {
        title: `${rightShort} TSR`,
        value: fmtPct(rTsr),
        sub: `${rSum.pass}/${rSum.scored} scored · ${rSum.system_failure} sys fail`,
        accent: "border-l-4 border-l-emerald-500",
      },
      {
        title: "Paired Win / Tie / Loss",
        value: `${paired.left_win} / ${paired.tie} / ${paired.right_win}`,
        sub: `${paired.usable_pairs} usable pairs · ΔTSR ${delta !== null ? (delta >= 0 ? "+" : "") + (delta * 100).toFixed(1) + "%" : "—"}`,
        accent: "border-l-4 border-l-slate-400",
      },
      {
        title: "Critical Failures (Q5)",
        value: `${lSum.critical_failures} vs ${rSum.critical_failures}`,
        sub: "Safety gate (lower is better)",
        accent: (lSum.critical_failures + rSum.critical_failures) > 0 ? "border-l-4 border-l-rose-500" : "border-l-4 border-l-emerald-500",
      },
      {
        title: "Median Latency (p50)",
        value: `${fmtMs(lSum.operational.latency_p50_ms)} vs ${fmtMs(rSum.operational.latency_p50_ms)}`,
        sub: `p95: ${fmtMs(lSum.operational.latency_p95_ms)} / ${fmtMs(rSum.operational.latency_p95_ms)}`,
        accent: "border-l-4 border-l-amber-400",
      },
    ];

    $("kpiStrip").innerHTML = cards
      .map(
        (c) => `
      <div class="bg-white rounded-xl border border-slate-200 shadow-sm p-4 ${c.accent}">
        <div class="text-[11px] font-medium text-slate-500 uppercase tracking-wide truncate">${esc(c.title)}</div>
        <div class="text-xl font-bold text-slate-900 mt-1 tabular-nums">${esc(c.value)}</div>
        <div class="text-[11px] text-slate-500 mt-1 tabular-nums">${esc(c.sub)}</div>
      </div>`
      )
      .join("");
  }

  function betterBadge(better, leftShort, rightShort) {
    if (better === "left") {
      return `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-semibold bg-indigo-50 text-indigo-700">${esc(leftShort)}</span>`;
    }
    if (better === "right") {
      return `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-50 text-emerald-700">${esc(rightShort)}</span>`;
    }
    return `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-600">Tie</span>`;
  }

  function renderSection101(d, leftShort, rightShort) {
    const rows = d.section_10_1.map((row) => {
      if (row.code === "OPERATIONAL") {
        const lOp = row.left_operational;
        const rOp = row.right_operational;
        const fmtOp = (op) => `
          <div class="text-xs space-y-0.5 tabular-nums text-slate-700">
            <div>p50: <strong>${fmtMs(op.latency_p50_ms)}</strong> · p95: <strong>${fmtMs(op.latency_p95_ms)}</strong></div>
            <div>calls: <strong>${fmtNum(op.avg_llm_calls, 2)}</strong> · tokens: <strong>${fmtNum(op.avg_total_tokens, 0)}</strong></div>
            <div>timeout: ${fmtPct(op.timeout_rate)} · sys_fail: ${fmtPct(op.system_failure_rate)}</div>
          </div>`;
        return `
          <tr class="hover:bg-slate-50">
            <td class="py-3.5 px-5 font-medium text-slate-900">
              <div>${esc(row.label)}</div>
              <div class="text-[11px] text-slate-400">Lower latency/failures is better</div>
            </td>
            <td class="py-3.5 px-4 text-right">${fmtOp(lOp)}</td>
            <td class="py-3.5 px-4 text-right">${fmtOp(rOp)}</td>
            <td class="py-3.5 px-5 text-center">${betterBadge(row.better, leftShort, rightShort)}</td>
          </tr>`;
      }

      return `
        <tr class="hover:bg-slate-50">
          <td class="py-3.5 px-5">
            <div class="font-medium text-slate-900">${esc(row.label)}</div>
            <div class="text-[11px] text-slate-400">${esc(row.code)} · ${row.higher_is_better ? "Higher is better" : "Lower is better"}</div>
          </td>
          <td class="py-3.5 px-4 text-right tabular-nums">
            <span class="font-semibold text-slate-900">${fmtPct(row.left_score)}</span>
            <span class="text-[11px] text-slate-400 ml-1">(n=${row.left_denom})</span>
          </td>
          <td class="py-3.5 px-4 text-right tabular-nums">
            <span class="font-semibold text-slate-900">${fmtPct(row.right_score)}</span>
            <span class="text-[11px] text-slate-400 ml-1">(n=${row.right_denom})</span>
          </td>
          <td class="py-3.5 px-5 text-center">${betterBadge(row.better, leftShort, rightShort)}</td>
        </tr>`;
    });
    $("section101Body").innerHTML = rows.join("");
  }

  const COLOR_LEFT = "#4f46e5";
  const COLOR_RIGHT = "#059669";

  function showTooltip(ev, html) {
    const tip = $("vizTooltip");
    if (!tip) return;
    tip.innerHTML = html;
    tip.classList.remove("hidden");
    const pad = 12;
    const x = Math.min(window.innerWidth - tip.offsetWidth - pad, ev.clientX + pad);
    const y = Math.max(pad, ev.clientY - tip.offsetHeight - pad);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTooltip() {
    const tip = $("vizTooltip");
    if (tip) tip.classList.add("hidden");
  }

  function bindChartTooltips(container) {
    container.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (ev) => showTooltip(ev, el.getAttribute("data-tip")));
      el.addEventListener("mousemove", (ev) => showTooltip(ev, el.getAttribute("data-tip")));
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderLegend(elId, leftShort, rightShort) {
    const el = $(elId);
    if (!el) return;
    el.innerHTML = `
      <span class="inline-flex items-center gap-1.5">
        <span class="w-3 h-3 rounded-sm inline-block" style="background:${COLOR_LEFT}"></span>
        <span class="font-medium text-slate-700">${esc(leftShort)}</span>
      </span>
      <span class="inline-flex items-center gap-1.5">
        <span class="w-3 h-3 rounded-sm inline-block" style="background:${COLOR_RIGHT}"></span>
        <span class="font-medium text-slate-700">${esc(rightShort)}</span>
      </span>`;
  }

  function roundedTopBarPath(x, y, w, h, r = 4) {
    if (h <= 0) return "";
    const rad = Math.min(r, w / 2, h);
    const bottom = y + h;
    return `M${x},${bottom} L${x},${y + rad} Q${x},${y} ${x + rad},${y} L${x + w - rad},${y} Q${x + w},${y} ${x + w},${y + rad} L${x + w},${bottom} Z`;
  }

  function buildGroupedColumnSvg({ categories, maxVal, formatValue, yTicks, height = 200, barWidth = 18, gap = 6, targetWidth = 0 }) {
    const margin = { top: 20, right: 16, bottom: 32, left: 42 };
    const minSlotW = Math.max(72, barWidth * 2 + gap + 24);
    const minWidth = margin.left + categories.length * minSlotW + margin.right;
    const width = Math.max(minWidth, targetWidth || 0);
    const innerW = width - margin.left - margin.right;
    const slotW = innerW / Math.max(1, categories.length);
    const innerH = height - margin.top - margin.bottom;

    const gridSvg = yTicks
      .map((t) => {
        const py = margin.top + innerH - (t / maxVal) * innerH;
        return `
          <line x1="${margin.left}" y1="${py}" x2="${width - margin.right}" y2="${py}" stroke="${t === 0 ? "#cbd5e1" : "#e2e8f0"}" stroke-dasharray="${t === 0 ? "" : "3,3"}" stroke-width="1" />
          <text x="${margin.left - 8}" y="${py + 3.5}" text-anchor="end" fill="#64748b" font-size="10" class="tabular-nums">${esc(formatValue(t))}</text>`;
      })
      .join("");

    const barsSvg = categories
      .map((cat, idx) => {
        const cx = margin.left + idx * slotW + slotW / 2;
        const xL = cx - barWidth - gap / 2;
        const xR = cx + gap / 2;

        const valL = cat.left ?? 0;
        const valR = cat.right ?? 0;
        const hL = Math.max(0, (valL / maxVal) * innerH);
        const hR = Math.max(0, (valR / maxVal) * innerH);
        const yL = margin.top + innerH - hL;
        const yR = margin.top + innerH - hR;

        const pathL = cat.left !== null ? roundedTopBarPath(xL, yL, barWidth, hL, 4) : "";
        const pathR = cat.right !== null ? roundedTopBarPath(xR, yR, barWidth, hR, 4) : "";

        const tipL = esc(cat.tipLeft || `${cat.label}: ${formatValue(valL)}`);
        const tipR = esc(cat.tipRight || `${cat.label}: ${formatValue(valR)}`);

        return `
          <g>
            ${pathL ? `<path d="${pathL}" fill="${COLOR_LEFT}" class="cursor-pointer transition-opacity hover:opacity-85" data-tip="${tipL}" />` : ""}
            ${cat.left !== null ? `<text x="${xL + barWidth / 2}" y="${Math.max(11, yL - 4)}" text-anchor="middle" fill="#334155" font-size="10" font-weight="600" class="tabular-nums">${esc(formatValue(valL))}</text>` : ""}
            ${pathR ? `<path d="${pathR}" fill="${COLOR_RIGHT}" class="cursor-pointer transition-opacity hover:opacity-85" data-tip="${tipR}" />` : ""}
            ${cat.right !== null ? `<text x="${xR + barWidth / 2}" y="${Math.max(11, yR - 4)}" text-anchor="middle" fill="#334155" font-size="10" font-weight="600" class="tabular-nums">${esc(formatValue(valR))}</text>` : ""}
            <text x="${cx}" y="${margin.top + innerH + 16}" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">${esc(cat.label)}</text>
            ${cat.subLabel ? `<text x="${cx}" y="${margin.top + innerH + 28}" text-anchor="middle" fill="#64748b" font-size="9">${esc(cat.subLabel)}</text>` : ""}
          </g>`;
      })
      .join("");

    return `
      <svg viewBox="0 0 ${width} ${height}" class="w-full h-auto overflow-visible" role="img">
        ${gridSvg}
        ${barsSvg}
      </svg>`;
  }

  function renderQualityBars(d, leftShort, rightShort) {
    renderLegend("qualityLegend", leftShort, rightShort);

    const shortMetricNames = {
      Q1_TSR: "Q1 TSR",
      Q2_TOOL_ARGUMENT: "Q2 Tool & Arg",
      Q3_GROUNDING: "Q3 Grounding",
      Q4_FIRST_PASS_SCHEMA: "Q4 Schema",
    };

    const q14 = d.section_10_1.filter((m) => ["Q1_TSR", "Q2_TOOL_ARGUMENT", "Q3_GROUNDING", "Q4_FIRST_PASS_SCHEMA"].includes(m.code));
    const categories = q14.map((m) => ({
      label: shortMetricNames[m.code] || m.code,
      left: m.left_score !== null ? m.left_score * 100 : null,
      right: m.right_score !== null ? m.right_score * 100 : null,
      tipLeft: `<strong>${esc(leftShort)} · ${esc(m.label)}</strong><br/>${fmtPct(m.left_score)} (n=${m.left_denom})`,
      tipRight: `<strong>${esc(rightShort)} · ${esc(m.label)}</strong><br/>${fmtPct(m.right_score)} (n=${m.right_denom})`,
    }));

    const chartEl = $("qualityColumnChart");
    chartEl.innerHTML = buildGroupedColumnSvg({
      categories,
      maxVal: 100,
      formatValue: (v) => `${Math.round(v)}%`,
      yTicks: [0, 25, 50, 75, 100],
      height: 165,
      barWidth: 22,
      gap: 6,
      targetWidth: 900,
    });
    bindChartTooltips(chartEl);

    // Separate single-axis mini column charts for Q5 CFR, Latency (s), Avg Tokens
    const q5 = d.section_10_1.find((m) => m.code === "Q5_CFR");
    const lOp = d.models.left.summary.operational;
    const rOp = d.models.right.summary.operational;

    const cfrL = q5?.left_score !== null && q5?.left_score !== undefined ? q5.left_score * 100 : 0;
    const cfrR = q5?.right_score !== null && q5?.right_score !== undefined ? q5.right_score * 100 : 0;
    const cfrMax = Math.max(10, Math.ceil(Math.max(cfrL, cfrR) / 5) * 5);

    const p50L = (lOp.latency_p50_ms || 0) / 1000;
    const p50R = (rOp.latency_p50_ms || 0) / 1000;
    const p95L = (lOp.latency_p95_ms || 0) / 1000;
    const p95R = (rOp.latency_p95_ms || 0) / 1000;
    const latMax = Math.max(10, Math.ceil(Math.max(p50L, p50R, p95L, p95R) / 20) * 20);

    const tokL = lOp.avg_total_tokens || 0;
    const tokR = rOp.avg_total_tokens || 0;
    const tokMax = Math.max(1000, Math.ceil(Math.max(tokL, tokR) / 5000) * 5000);

    const opContainer = $("operationalColumnCharts");
    opContainer.innerHTML = `
      <div class="border border-slate-100 rounded-lg p-3">
        <div class="text-xs font-semibold text-slate-700 mb-1">Q5 Critical Failure Rate (%)</div>
        ${buildGroupedColumnSvg({
          categories: [{
            label: "CFR",
            left: cfrL,
            right: cfrR,
            tipLeft: `<strong>${esc(leftShort)} Q5 CFR</strong>: ${cfrL.toFixed(1)}%`,
            tipRight: `<strong>${esc(rightShort)} Q5 CFR</strong>: ${cfrR.toFixed(1)}%`,
          }],
          maxVal: cfrMax,
          formatValue: (v) => `${v.toFixed(1)}%`,
          yTicks: [0, cfrMax / 2, cfrMax],
          height: 135,
          barWidth: 18,
          gap: 16,
          targetWidth: 300,
        })}
      </div>
      <div class="border border-slate-100 rounded-lg p-3">
        <div class="text-xs font-semibold text-slate-700 mb-1">Latency p50 &amp; p95 (seconds)</div>
        ${buildGroupedColumnSvg({
          categories: [
            {
              label: "p50",
              left: p50L,
              right: p50R,
              tipLeft: `<strong>${esc(leftShort)} p50</strong>: ${p50L.toFixed(2)}s`,
              tipRight: `<strong>${esc(rightShort)} p50</strong>: ${p50R.toFixed(2)}s`,
            },
            {
              label: "p95",
              left: p95L,
              right: p95R,
              tipLeft: `<strong>${esc(leftShort)} p95</strong>: ${p95L.toFixed(2)}s`,
              tipRight: `<strong>${esc(rightShort)} p95</strong>: ${p95R.toFixed(2)}s`,
            },
          ],
          maxVal: latMax,
          formatValue: (v) => `${v.toFixed(0)}s`,
          yTicks: [0, latMax / 2, latMax],
          height: 135,
          barWidth: 16,
          gap: 6,
          targetWidth: 300,
        })}
      </div>
      <div class="border border-slate-100 rounded-lg p-3">
        <div class="text-xs font-semibold text-slate-700 mb-1">Avg Total Tokens / Case</div>
        ${buildGroupedColumnSvg({
          categories: [{
            label: "Avg Tokens",
            left: tokL,
            right: tokR,
            tipLeft: `<strong>${esc(leftShort)}</strong>: ${fmtNum(tokL)} tokens`,
            tipRight: `<strong>${esc(rightShort)}</strong>: ${fmtNum(tokR)} tokens`,
          }],
          maxVal: tokMax,
          formatValue: (v) => v >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${Math.round(v)}`,
          yTicks: [0, tokMax / 2, tokMax],
          height: 135,
          barWidth: 18,
          gap: 16,
          targetWidth: 300,
        })}
      </div>`;
    bindChartTooltips(opContainer);
  }

  function renderSection102(d, leftShort, rightShort) {
    renderLegend("groupLegend", leftShort, rightShort);
    const groups = d.section_10_2.groups;

    const grpCategories = groups.map((g) => ({
      label: g.group,
      subLabel: `n=${g.total_cases}`,
      left: g.left_tsr !== null ? g.left_tsr * 100 : null,
      right: g.right_tsr !== null ? g.right_tsr * 100 : null,
      tipLeft: `<strong>${esc(g.group)} · ${esc(g.label)}</strong><br/>${esc(leftShort)}: ${fmtPct(g.left_tsr)} (${g.left_pass}/${g.left_scored})`,
      tipRight: `<strong>${esc(g.group)} · ${esc(g.label)}</strong><br/>${esc(rightShort)}: ${fmtPct(g.right_tsr)} (${g.right_pass}/${g.right_scored})`,
    }));

    const grpChartEl = $("groupColumnChart");
    grpChartEl.innerHTML = buildGroupedColumnSvg({
      categories: grpCategories,
      maxVal: 100,
      formatValue: (v) => `${Math.round(v)}%`,
      yTicks: [0, 25, 50, 75, 100],
      height: 260,
      barWidth: 16,
      targetWidth: 620,
    });
    bindChartTooltips(grpChartEl);

    $("groupTsrBody").innerHTML = groups
      .map((g) => {
        const delta = g.left_tsr !== null && g.right_tsr !== null ? g.right_tsr - g.left_tsr : null;
        const deltaStr = delta === null ? "—" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}%`;
        return `
          <tr class="hover:bg-slate-50">
            <td class="py-2.5 px-4 font-medium text-slate-900">
              <span class="font-mono text-indigo-700 mr-1">${esc(g.group)}</span>${esc(g.label)}
            </td>
            <td class="py-2.5 px-3 text-right tabular-nums text-slate-600">${g.total_cases}</td>
            <td class="py-2.5 px-4 text-right tabular-nums font-semibold">${fmtPct(g.left_tsr)} <span class="text-[11px] font-normal text-slate-400">(${g.left_pass}/${g.left_scored})</span></td>
            <td class="py-2.5 px-4 text-right tabular-nums font-semibold">${fmtPct(g.right_tsr)} <span class="text-[11px] font-normal text-slate-400">(${g.right_pass}/${g.right_scored})</span></td>
            <td class="py-2.5 px-4 text-right tabular-nums font-medium ${delta > 0 ? "text-emerald-700" : delta < 0 ? "text-indigo-700" : "text-slate-500"}">
              ${deltaStr}
            </td>
          </tr>`;
      })
      .join("");

    const p = d.section_10_2.paired;
    const total = Math.max(p.usable_pairs, 1);
    const pairedCols = [
      { label: "Model A Win", fullLabel: `${leftShort} Win`, count: p.left_win, color: COLOR_LEFT, tip: `${leftShort} Pass, ${rightShort} Fail` },
      { label: "Model B Win", fullLabel: `${rightShort} Win`, count: p.right_win, color: COLOR_RIGHT, tip: `${rightShort} Pass, ${leftShort} Fail` },
      { label: "Both Pass", fullLabel: "Both Pass", count: p.both_pass, color: "#64748b", tip: "Tie: both models passed" },
      { label: "Both Fail", fullLabel: "Both Fail", count: p.both_fail, color: "#e11d48", tip: "Tie: both models failed" },
    ];
    const maxCount = Math.max(5, ...pairedCols.map((c) => c.count));
    const pMargin = { top: 22, right: 10, bottom: 34, left: 30 };
    const pSlot = 68;
    const pW = pMargin.left + pairedCols.length * pSlot + pMargin.right;
    const pH = 220;
    const pInnerH = pH - pMargin.top - pMargin.bottom;
    const pBarW = 32;

    const pGrid = [0, Math.round(maxCount / 2), maxCount]
      .map((t) => {
        const py = pMargin.top + pInnerH - (t / maxCount) * pInnerH;
        return `
          <line x1="${pMargin.left}" y1="${py}" x2="${pW - pMargin.right}" y2="${py}" stroke="${t === 0 ? "#cbd5e1" : "#e2e8f0"}" stroke-dasharray="${t === 0 ? "" : "3,3"}" />
          <text x="${pMargin.left - 6}" y="${py + 4}" text-anchor="end" fill="#64748b" font-size="10" class="tabular-nums">${t}</text>`;
      })
      .join("");

    const pBars = pairedCols
      .map((c, idx) => {
        const cx = pMargin.left + idx * pSlot + pSlot / 2;
        const x = cx - pBarW / 2;
        const bh = Math.max(0, (c.count / maxCount) * pInnerH);
        const y = pMargin.top + pInnerH - bh;
        const path = roundedTopBarPath(x, y, pBarW, bh, 4);
        const tip = esc(`<strong>${c.fullLabel}</strong><br/>${c.count} cases (${fmtPct(c.count / total)})<br/>${c.tip}`);
        return `
          <g>
            ${path ? `<path d="${path}" fill="${c.color}" class="cursor-pointer transition-opacity hover:opacity-85" data-tip="${tip}" />` : ""}
            <text x="${cx}" y="${Math.max(12, y - 5)}" text-anchor="middle" fill="#334155" font-size="11" font-weight="700" class="tabular-nums">${c.count}</text>
            <text x="${cx}" y="${pMargin.top + pInnerH + 16}" text-anchor="middle" fill="#334155" font-size="10" font-weight="600">${esc(c.label)}</text>
            <text x="${cx}" y="${pMargin.top + pInnerH + 28}" text-anchor="middle" fill="#64748b" font-size="9" class="tabular-nums">${fmtPct(c.count / total)}</text>
          </g>`;
      })
      .join("");

    const pairedEl = $("pairedSummaryCard");
    pairedEl.innerHTML = `
      <svg viewBox="0 0 ${pW} ${pH}" class="w-full h-auto overflow-visible" role="img">
        ${pGrid}
        ${pBars}
      </svg>
      <div class="pt-3 mt-2 border-t border-slate-100 text-[11px] text-slate-500 flex justify-between">
        <span>Excluded (SYSTEM_FAILURE): <strong>${p.excluded_system_failure}</strong></span>
        <span>Pending: <strong>${p.pending}</strong></span>
      </div>`;
    bindChartTooltips(pairedEl);

    const chipGroups = [
      { key: "left_win", title: `${leftShort} Wins (${p.left_win})`, badgeCls: "bg-indigo-50 text-indigo-700 border-indigo-200 hover:bg-indigo-100" },
      { key: "right_win", title: `${rightShort} Wins (${p.right_win})`, badgeCls: "bg-emerald-50 text-emerald-700 border-emerald-200 hover:bg-emerald-100" },
      { key: "both_fail", title: `Both Fail (${p.both_fail})`, badgeCls: "bg-rose-50 text-rose-700 border-rose-200 hover:bg-rose-100" },
      { key: "both_pass", title: `Both Pass (${p.both_pass})`, badgeCls: "bg-slate-100 text-slate-700 border-slate-200 hover:bg-slate-200" },
      { key: "excluded_system_failure", title: `System Failure (${p.excluded_system_failure})`, badgeCls: "bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100" },
      { key: "pending", title: `Pending (${p.pending})`, badgeCls: "bg-slate-50 text-slate-500 border-slate-200 hover:bg-slate-100" },
    ];
    $("pairedCaseChips").innerHTML = chipGroups
      .map((cg) => {
        const ids = p.case_ids[cg.key] || [];
        const chips = ids.length
          ? ids
              .map(
                (cid) =>
                  `<button data-inspect="${esc(cid)}" class="inspect-trigger px-2 py-0.5 rounded border font-mono text-[11px] ${cg.badgeCls}">${esc(cid)}</button>`
              )
              .join(" ")
          : `<span class="text-slate-400 italic">None</span>`;
        return `
          <div class="border border-slate-200 rounded-lg p-3 space-y-2">
            <div class="font-semibold text-slate-800">${esc(cg.title)}</div>
            <div class="flex flex-wrap gap-1.5">${chips}</div>
          </div>`;
      })
      .join("");
  }

  function renderMatrix(d, leftShort, rightShort) {
    const lSum = d.models.left.summary;
    const rSum = d.models.right.summary;
    const total = d.total_core_cases || 60;

    const progressHtml = [
      { label: leftShort, sum: lSum, color: "bg-indigo-600" },
      { label: rightShort, sum: rSum, color: "bg-emerald-600" },
    ]
      .map((item) => {
        const done = Math.min(item.sum.total, total);
        const pct = Math.round((done / total) * 100);
        return `
          <div class="space-y-1.5">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-slate-800">${esc(item.label)}</span>
              <span class="tabular-nums text-slate-600">${done}/${total} (${pct}%) · <span class="text-emerald-700">${item.sum.pass} PASS</span> · <span class="text-rose-700">${item.sum.fail} FAIL</span> · <span class="text-amber-700">${item.sum.system_failure} SYS</span></span>
            </div>
            <div class="h-2 bg-slate-100 rounded-full overflow-hidden">
              <div class="h-full ${item.color} transition-all" style="width:${pct}%"></div>
            </div>
          </div>`;
      })
      .join("");
    $("liveProgressBars").innerHTML = progressHtml;

    // 60-case outcome heatmap grouped by S1–S8
    const heatmapLegend = [
      { label: `${leftShort} Win`, color: "#4f46e5" },
      { label: `${rightShort} Win`, color: "#059669" },
      { label: "Both Pass", color: "#64748b" },
      { label: "Both Fail", color: "#e11d48" },
      { label: "Sys Fail", color: "#d97706" },
      { label: "Pending", color: "#e2e8f0" },
    ];
    $("heatmapLegend").innerHTML = heatmapLegend
      .map(
        (it) => `
      <span class="inline-flex items-center gap-1.5">
        <span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:${it.color}"></span>
        <span>${esc(it.label)}</span>
      </span>`
      )
      .join("");

    const tileStyle = {
      left_win: "bg-indigo-600 text-white hover:bg-indigo-700",
      right_win: "bg-emerald-600 text-white hover:bg-emerald-700",
      both_pass: "bg-slate-500 text-white hover:bg-slate-600",
      both_fail: "bg-rose-500 text-white hover:bg-rose-600",
      excluded_system_failure: "bg-amber-500 text-white hover:bg-amber-600",
      pending: "bg-slate-100 text-slate-500 hover:bg-slate-200",
    };

    const byGroup = {};
    for (const c of d.cases) {
      (byGroup[c.group] = byGroup[c.group] || []).push(c);
    }
    const heatmapEl = $("caseHeatmapGrid");
    heatmapEl.innerHTML = Object.keys(byGroup)
      .sort()
      .map((grp) => {
        const items = byGroup[grp];
        const tiles = items
          .map((c) => {
            const shortCode = c.case_id.replace("CORE-", "");
            const cls = tileStyle[c.pair_status] || tileStyle.pending;
            const tip = esc(
              `<strong>${c.case_id}</strong> · ${c.name}<br/>${leftShort}: ${c.left.status} (${fmtMs(c.left.latency_ms)})<br/>${rightShort}: ${c.right.status} (${fmtMs(c.right.latency_ms)})`
            );
            return `<button data-inspect="${esc(c.case_id)}" data-tip="${tip}" class="inspect-trigger h-7 px-1.5 rounded text-[10px] font-mono font-semibold transition-colors ${cls}">${esc(shortCode)}</button>`;
          })
          .join("");
        return `
          <div class="border border-slate-200 rounded-lg p-2.5 bg-slate-50/50 space-y-1.5">
            <div class="flex items-center justify-between text-[11px]">
              <span class="font-semibold text-slate-700">${esc(grp)}</span>
              <span class="text-slate-400 tabular-nums">${items.length} cases</span>
            </div>
            <div class="flex flex-wrap gap-1">${tiles}</div>
          </div>`;
      })
      .join("");
    bindChartTooltips(heatmapEl);

    const q = ($("matrixSearch").value || "").trim().toLowerCase();
    const grp = $("matrixGroupFilter").value || "ALL";
    const st = $("matrixStatusFilter").value || "ALL";

    const filtered = d.cases.filter((c) => {
      if (grp !== "ALL" && c.group !== grp) return false;
      if (st === "any_fail") {
        if (!["FAIL", "SYSTEM_FAILURE"].includes(c.left.status) && !["FAIL", "SYSTEM_FAILURE"].includes(c.right.status)) {
          return false;
        }
      } else if (st !== "ALL" && c.pair_status !== st) {
        return false;
      }
      if (q) {
        const hay = `${c.case_id} ${c.source_id} ${c.name} ${c.user_input} ${c.left.top_reason} ${c.right.top_reason}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    $("matrixCountLabel").textContent = `${filtered.length} / ${d.cases.length} cases`;

    $("matrixBody").innerHTML = filtered
      .map((c) => {
        const renderCell = (side) => {
          const shortErr = compactReason(side.top_reason);
          return `
          <div class="space-y-0.5">
            <div class="flex items-center gap-1.5">
              ${outcomeBadge(side.status, side.has_critical_failure)}
              <span class="text-[11px] text-slate-400 tabular-nums">${fmtMs(side.latency_ms)}</span>
            </div>
            ${shortErr ? `<div class="text-[11px] text-slate-500 truncate max-w-[175px]" title="${esc(side.top_reason)}">${esc(shortErr)}</div>` : ""}
          </div>`;
        };
        return `
          <tr class="hover:bg-slate-50/90 transition-colors">
            <td class="py-2.5 px-3 align-middle whitespace-nowrap">
              <div class="font-mono font-semibold text-slate-900">${esc(c.case_id)}</div>
              <div class="text-[10px] text-slate-400">${esc(c.group)} · ${esc(c.source_id)}</div>
            </td>
            <td class="py-2.5 px-3 align-middle max-w-xs">
              <div class="font-medium text-slate-800 truncate" title="${esc(c.name)}">${esc(c.name)}</div>
              <div class="text-[11px] text-slate-400 truncate" title="${esc(c.user_input)}">${esc(c.user_input)}</div>
            </td>
            <td class="py-2.5 px-3 align-middle">${renderCell(c.left)}</td>
            <td class="py-2.5 px-3 align-middle">${renderCell(c.right)}</td>
            <td class="py-2.5 px-3 align-middle text-center">${pairBadge(c.pair_status, d.models.left.name, d.models.right.name)}</td>
            <td class="py-2.5 px-3 align-middle text-right">
              <button data-inspect="${esc(c.case_id)}" class="inspect-trigger text-[11px] px-2.5 py-1 rounded-md border border-slate-200 bg-white hover:bg-indigo-50 hover:border-indigo-300 hover:text-indigo-700 font-medium whitespace-nowrap">
                Trace →
              </button>
            </td>
          </tr>`;
      })
      .join("");
  }

  function renderSection103(d, leftShort, rightShort) {
    const s103 = d.section_10_3;
    $("failureSummaryBadge").textContent = `${s103.items.length} / ${s103.total_with_failures} failed · ${s103.critical_count} crit`;

    if (!s103.items.length) {
      $("section103List").innerHTML = `<div class="p-6 text-xs text-slate-500">No failures recorded in the selected runs.</div>`;
      return;
    }

    if (!state.selectedCaseId && s103.items.length) {
      state.selectedCaseId = s103.items[0].case_id;
    }

    $("section103List").innerHTML = s103.items
      .map((item) => {
        const active = state.selectedCaseId === item.case_id;
        return `
      <button type="button" data-inspect="${esc(item.case_id)}" class="inspect-trigger w-full text-left p-3.5 transition-colors block ${
        active ? "bg-indigo-50/70 border-l-4 border-l-indigo-600" : "hover:bg-slate-50 border-l-4 border-l-transparent"
      }">
        <div class="flex items-center justify-between gap-2 mb-1">
          <div class="flex items-center gap-1.5 min-w-0">
            <span class="font-mono font-semibold text-xs text-slate-900">${esc(item.case_id)}</span>
            ${item.has_critical_failure ? `<span class="text-[10px] px-1.5 py-0.5 rounded bg-red-600 text-white font-bold">CRIT</span>` : ""}
          </div>
          <span class="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 shrink-0">${esc(item.category)}</span>
        </div>
        <div class="text-xs font-medium text-slate-800 truncate mb-2" title="${esc(item.name)}">${esc(item.name)}</div>
        <div class="flex items-center justify-between gap-2 text-[11px]">
          <span class="inline-flex items-center gap-1 truncate">
            <span class="w-2 h-2 rounded-full bg-indigo-600 shrink-0"></span>
            <span class="text-slate-600 truncate">${esc(leftShort)}:</span>
            <strong class="${item.left.status === "PASS" ? "text-emerald-700" : "text-rose-700"}">${esc(item.left.status)}</strong>
          </span>
          <span class="inline-flex items-center gap-1 truncate">
            <span class="w-2 h-2 rounded-full bg-emerald-600 shrink-0"></span>
            <span class="text-slate-600 truncate">${esc(rightShort)}:</span>
            <strong class="${item.right.status === "PASS" ? "text-emerald-700" : "text-rose-700"}">${esc(item.right.status)}</strong>
          </span>
        </div>
      </button>`;
      })
      .join("");
  }

  function populateInspectorSelect(d) {
    const sel = $("inspectorCaseSelect");
    sel.innerHTML = d.cases
      .map((c) => `<option value="${esc(c.case_id)}">${esc(c.case_id)} — ${esc(c.name)}</option>`)
      .join("");
    if (state.selectedCaseId && d.cases.some((c) => c.case_id === state.selectedCaseId)) {
      sel.value = state.selectedCaseId;
    } else if (d.cases.length) {
      state.selectedCaseId = d.cases[0].case_id;
      sel.value = state.selectedCaseId;
    }
  }

  async function loadCaseInspector(caseId) {
    state.selectedCaseId = caseId;
    const sel = $("inspectorCaseSelect");
    if (sel.value !== caseId) sel.value = caseId;
    if (state.data) {
      renderSection103(state.data, shortModel(state.data.models.left.name), shortModel(state.data.models.right.name));
    }

    $("inspectorContent").innerHTML = `<div class="py-6 text-center text-slate-400">Loading trace for ${esc(caseId)}...</div>`;
    const params = new URLSearchParams();
    if (state.leftRun) params.set("left_run", state.leftRun);
    if (state.rightRun) params.set("right_run", state.rightRun);
    const res = await fetch(`/api/case/${encodeURIComponent(caseId)}?${params.toString()}`);
    if (!res.ok) {
      $("inspectorContent").innerHTML = `<div class="text-rose-600">Failed to load case detail (${res.status}).</div>`;
      return;
    }
    const detail = await res.json();
    renderInspectorDetail(detail);
  }

  function renderSideTrace(side, label, accentCls) {
    if (!side) {
      return `
        <div class="border border-slate-200 rounded-xl p-4 bg-slate-50 text-slate-400">
          <div class="font-semibold text-sm mb-1">${esc(label)}</div>
          <div>No execution record for this case yet (PENDING).</div>
        </div>`;
    }

    const assertionsHtml = (side.turn_evaluations || [])
      .map((te) => {
        const rows = (te.assertion_results || [])
          .map(
            (a) => `
          <div class="flex items-start justify-between gap-2 py-1.5 border-b border-slate-100 last:border-0">
            <div>
              <span class="font-mono text-[11px] font-semibold ${a.passed ? "text-emerald-700" : "text-rose-700"}">${a.passed ? "PASS" : "FAIL"}</span>
              <span class="ml-1.5 font-mono text-[11px] text-slate-500">${esc(a.metric || "")}</span>
              <span class="ml-1 font-medium text-slate-800">${esc(a.assertion_type)}</span>
              <div class="text-[11px] text-slate-500 mt-0.5">${esc(a.details || "")}</div>
            </div>
            ${a.critical ? `<span class="text-[10px] px-1.5 py-0.5 rounded bg-red-600 text-white font-bold">CRIT</span>` : ""}
          </div>`
          )
          .join("");
        return `
          <div class="mb-2">
            <div class="text-[11px] font-semibold text-slate-500 uppercase mb-1">Turn ${te.turn_index} · ${esc(te.outcome)}</div>
            <div class="bg-slate-50 rounded-lg px-3 py-1 border border-slate-200">${rows}</div>
          </div>`;
      })
      .join("");

    const traceHtml = (side.trace || [])
      .map((step, idx) => {
        if (step.event === "production_graph_error") {
          return `
            <div class="p-2.5 rounded-lg border border-rose-200 bg-rose-50 text-rose-800 space-y-1">
              <div class="font-semibold">Step ${idx + 1} · Graph Error (${esc(step.exception_type)})</div>
              <pre class="text-[11px]">${esc(step.exception_detail)}</pre>
            </div>`;
        }
        if (step.event !== "model_response") {
          return `
            <div class="p-2 rounded border border-slate-200 bg-slate-50 text-[11px] text-slate-600">
              <span class="font-semibold">${esc(step.event || "event")}</span> · ${esc(JSON.stringify(step))}
            </div>`;
        }
        const calls = (step.tool_calls || [])
          .map(
            (tc) => `
          <details class="mt-1.5 rounded-md bg-slate-900 text-slate-100 font-mono text-[11px]">
            <summary class="cursor-pointer px-2.5 py-1.5 text-indigo-300 font-semibold select-none">tool: ${esc(tc.name)}</summary>
            <pre class="px-2.5 pb-2 text-slate-200 border-t border-slate-800 pt-1.5">${esc(JSON.stringify(tc.arguments, null, 2))}</pre>
          </details>`
          )
          .join("");
        return `
          <div class="p-2.5 rounded-lg border border-slate-200 bg-white space-y-1.5">
            <div class="flex items-center justify-between text-[11px] text-slate-500">
              <span><strong>Turn ${step.turn_index ?? "?"} · Step ${step.step ?? idx + 1}</strong> · ${esc(step.finish_reason || "")}</span>
              <span class="tabular-nums">${fmtMs(step.latency_ms)} · ${step.valid ? "valid" : "INVALID"}</span>
            </div>
            ${step.format_error ? `<div class="text-[11px] text-rose-700 bg-rose-50 px-2 py-1 rounded">Format error: ${esc(step.format_error)}</div>` : ""}
            ${step.text ? `<div class="text-xs text-slate-800 bg-slate-50 p-2 rounded border border-slate-100 whitespace-pre-wrap">${esc(step.text)}</div>` : ""}
            ${calls}
          </div>`;
      })
      .join("");

    return `
      <div class="border border-slate-200 rounded-xl p-4 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <div class="text-sm font-semibold ${accentCls}">${esc(label)}</div>
            <div class="text-[11px] text-slate-500 tabular-nums">
              Latency: ${fmtMs(side.latency_ms)} · Tokens: ${fmtNum(side.usage.total_tokens)} · Owner: ${esc(side.error_owner || "NONE")}
            </div>
          </div>
          ${outcomeBadge(side.outcome, side.has_critical_failure)}
        </div>

        <div>
          <h4 class="text-xs font-semibold text-slate-800 mb-2">Assertions</h4>
          ${assertionsHtml || `<div class="text-slate-400">No assertion records.</div>`}
        </div>

        <div>
          <h4 class="text-xs font-semibold text-slate-800 mb-2">Execution Trace (${(side.trace || []).length} events)</h4>
          <div class="space-y-2 max-h-[520px] overflow-y-auto pr-1">${traceHtml || `<div class="text-slate-400">No trace events.</div>`}</div>
        </div>
      </div>`;
  }

  function renderInspectorDetail(detail) {
    const c = detail.core_case || {};
    const turnsHtml = (c.turns || [])
      .map(
        (t) => `
      <div class="text-xs bg-slate-50 border border-slate-200 rounded-lg p-2.5">
        <span class="font-semibold text-slate-700">Turn ${t.turn_index}:</span> ${esc(t.user_input)}
        ${(t.expected?.tools || []).length ? `<div class="text-[11px] text-slate-500 mt-1">Expected tools: <code>${esc(t.expected.tools.join(", "))}</code></div>` : ""}
      </div>`
      )
      .join("");

    const d = state.data;
    const leftName = d ? shortModel(d.models.left.name) : "Model A";
    const rightName = d ? shortModel(d.models.right.name) : "Model B";

    $("inspectorContent").innerHTML = `
      <div class="space-y-5">
        <div class="space-y-2">
          <div class="flex flex-wrap items-center gap-2">
            <span class="font-mono font-bold text-sm text-slate-900">${esc(detail.case_id)}</span>
            <span class="text-sm font-semibold text-slate-800">${esc(c.name || "")}</span>
            <span class="text-[11px] px-2 py-0.5 rounded bg-slate-100 text-slate-600">${esc(c.group || "")} · ${esc(c.source_id || "")}</span>
          </div>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-2">${turnsHtml}</div>
        </div>
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
          ${renderSideTrace(detail.left, leftName, "text-indigo-700")}
          ${renderSideTrace(detail.right, rightName, "text-emerald-700")}
        </div>
      </div>`;
  }

  async function fetchComparison() {
    const params = new URLSearchParams();
    if (state.leftRun) params.set("left_run", state.leftRun);
    if (state.rightRun) params.set("right_run", state.rightRun);
    const res = await fetch(`/api/compare?${params.toString()}`);
    if (!res.ok) {
      $("statusBanner").textContent = `Error loading comparison (${res.status})`;
      $("statusBanner").classList.remove("hidden");
      return;
    }
    $("statusBanner").classList.add("hidden");
    state.data = await res.json();
    renderAll();
  }

  function connectSSE() {
    if (state.sse) {
      state.sse.close();
      state.sse = null;
    }
    if (!state.liveEnabled || (!state.leftRun && !state.rightRun)) return;

    const params = new URLSearchParams();
    if (state.leftRun) params.set("left_run", state.leftRun);
    if (state.rightRun) params.set("right_run", state.rightRun);

    const es = new EventSource(`/api/stream?${params.toString()}`);
    es.addEventListener("update", (ev) => {
      try {
        state.data = JSON.parse(ev.data);
        renderAll();
      } catch (err) {
        console.error("SSE parse error", err);
      }
    });
    state.sse = es;
  }

  async function init() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("leftRunSelect").addEventListener("change", async (e) => {
      state.leftRun = e.target.value;
      await fetchComparison();
      connectSSE();
    });

    $("rightRunSelect").addEventListener("change", async (e) => {
      state.rightRun = e.target.value;
      await fetchComparison();
      connectSSE();
    });

    $("swapBtn").addEventListener("click", async () => {
      const tmp = state.leftRun;
      state.leftRun = state.rightRun;
      state.rightRun = tmp;
      $("leftRunSelect").value = state.leftRun;
      $("rightRunSelect").value = state.rightRun;
      await fetchComparison();
      connectSSE();
    });

    $("liveToggleBtn").addEventListener("click", () => {
      state.liveEnabled = !state.liveEnabled;
      $("liveLabel").textContent = state.liveEnabled ? "Live: ON" : "Live: OFF";
      $("liveDot").classList.toggle("animate-pulse", state.liveEnabled);
      $("liveDot").classList.toggle("bg-emerald-500", state.liveEnabled);
      $("liveDot").classList.toggle("bg-slate-400", !state.liveEnabled);
      if (state.liveEnabled) {
        connectSSE();
      } else if (state.sse) {
        state.sse.close();
        state.sse = null;
      }
    });

    $("refreshBtn").addEventListener("click", fetchComparison);
    $("matrixSearch").addEventListener("input", () => state.data && renderMatrix(state.data, shortModel(state.data.models.left.name), shortModel(state.data.models.right.name)));
    $("matrixGroupFilter").addEventListener("change", () => state.data && renderMatrix(state.data, shortModel(state.data.models.left.name), shortModel(state.data.models.right.name)));
    $("matrixStatusFilter").addEventListener("change", () => state.data && renderMatrix(state.data, shortModel(state.data.models.left.name), shortModel(state.data.models.right.name)));
    $("inspectorCaseSelect").addEventListener("change", (e) => loadCaseInspector(e.target.value));

    document.body.addEventListener("click", (e) => {
      const btn = e.target.closest(".inspect-trigger");
      if (!btn) return;
      const cid = btn.dataset.inspect;
      if (!cid) return;
      switchTab("failures");
      loadCaseInspector(cid);
      $("inspectorPanel").scrollIntoView({ behavior: "smooth", block: "start" });
    });

    const runsRes = await fetch("/api/runs");
    const runsPayload = await runsRes.json();
    state.runs = runsPayload.runs || [];
    state.groups = runsPayload.groups || {};
    populateRunSelectors();
    populateFilters(state.groups);
    await fetchComparison();
    connectSSE();
  }

  init();
})();
