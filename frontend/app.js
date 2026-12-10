/* IFRS Point-in-Time Terminal — Interactive EDA & Forensic Frontend */

const STATE = {
  tickers: [],
  currentTicker: null,
  asOf: "",
  unit: "mln", // "mln" | "bln"
  activeTab: "overview",
  sensMode: "np", // "np" | "dy"
  data: null,
};

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
};

const COLORS = {
  cyan: "#38bdf8",
  blue: "#60a5fa",
  emerald: "#34d399",
  amber: "#fbbf24",
  coral: "#f87171",
  violet: "#a78bfa",
  orange: "#fb923c",
  slate: "#94a3b8",
  grid: "rgba(148, 163, 184, 0.12)",
  zero: "rgba(148, 163, 184, 0.35)",
  paper: "rgba(0,0,0,0)",
  plot: "rgba(0,0,0,0)",
  text: "#e2e8f0",
  muted: "#94a3b8",
};

const STMT_LABELS = {
  balance_sheet: "Баланс",
  income_statement: "ОПУ",
  cash_flow: "ДДС",
  debt_note: "Долг (прим.)",
};

function baseLayout(extra = {}) {
  return {
    paper_bgcolor: COLORS.paper,
    plot_bgcolor: COLORS.plot,
    font: { family: "Inter, sans-serif", color: COLORS.text, size: 12 },
    margin: { l: 56, r: 24, t: 22, b: 44 },
    legend: {
      orientation: "h",
      y: 1.13,
      x: 0,
      font: { size: 11, color: COLORS.muted },
      bgcolor: "rgba(0,0,0,0)",
    },
    xaxis: {
      gridcolor: COLORS.grid,
      zerolinecolor: COLORS.zero,
      tickfont: { color: COLORS.muted, size: 11 },
    },
    yaxis: {
      gridcolor: COLORS.grid,
      zerolinecolor: COLORS.zero,
      tickfont: { color: COLORS.muted, size: 11 },
    },
    hovermode: "x unified",
    hoverlabel: {
      bgcolor: "#0f172a",
      bordercolor: "#334155",
      font: { family: "JetBrains Mono, monospace", size: 11.5, color: "#f8fafc" },
    },
    ...extra,
  };
}

function scaleMoney(valMln) {
  if (valMln === null || valMln === undefined || Number.isNaN(Number(valMln))) return null;
  const v = Number(valMln);
  return STATE.unit === "bln" ? v / 1000.0 : v;
}

function unitSuffix() {
  return STATE.unit === "bln" ? "млрд ₽" : "млн ₽";
}

function fmtMoney(valMln, digits = null) {
  const s = scaleMoney(valMln);
  if (s === null) return "—";
  const d = digits !== null ? digits : (STATE.unit === "bln" ? (Math.abs(s) >= 100 ? 1 : 2) : (Math.abs(s) >= 1000 ? 0 : 1));
  return s.toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
}

function fmtNum(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const v = Number(val);
  return v.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits }) + suffix;
}

function fmtPct(val, digits = 1) {
  return fmtNum(val, digits, "%");
}

function setLoading(on) {
  const bar = document.getElementById("loadingBar");
  bar.classList.toggle("hidden", !on);
}

function emptyPlot(divId, message) {
  Plotly.newPlot(
    divId,
    [],
    baseLayout({
      xaxis: { visible: false },
      yaxis: { visible: false },
      annotations: [
        {
          text: message,
          xref: "paper",
          yref: "paper",
          x: 0.5,
          y: 0.5,
          showarrow: false,
          font: { size: 13, color: COLORS.muted },
        },
      ],
    }),
    PLOTLY_CONFIG
  );
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// ============================================================
// API & INITIALIZATION
// ============================================================

async function loadTickers() {
  const res = await fetch("/api/tickers");
  const json = await res.json();
  STATE.tickers = json.tickers || [];
  renderTickerControls();

  const hashTicker = window.location.hash.replace("#", "").toUpperCase();
  const preferred =
    STATE.tickers.find((t) => t.ticker === hashTicker)?.ticker ||
    STATE.tickers.find((t) => t.ticker === "IRKT")?.ticker ||
    STATE.tickers[0]?.ticker;

  if (preferred) {
    await selectTicker(preferred);
  }
}

function renderTickerControls() {
  const pillsEl = document.getElementById("tickerPills");
  const selEl = document.getElementById("tickerSelect");
  pillsEl.innerHTML = "";
  selEl.innerHTML = "";

  STATE.tickers.forEach((t) => {
    const btn = document.createElement("button");
    btn.className = `ticker-pill${t.ticker === STATE.currentTicker ? " active" : ""}`;
    btn.innerHTML = `${escapeHtml(t.ticker)} <span class="pill-count">${t.periods_count}п</span>`;
    btn.title = `${t.company_name} (${t.min_period} … ${t.max_period})`;
    btn.addEventListener("click", () => selectTicker(t.ticker));
    pillsEl.appendChild(btn);

    const opt = document.createElement("option");
    opt.value = t.ticker;
    opt.textContent = `${t.ticker} — ${t.company_name} (${t.periods_count} пер.)`;
    if (t.ticker === STATE.currentTicker) opt.selected = true;
    selEl.appendChild(opt);
  });
}

async function selectTicker(ticker, { asOf = "", refreshMoex = false } = {}) {
  STATE.currentTicker = ticker.toUpperCase();
  STATE.asOf = asOf;
  window.location.hash = STATE.currentTicker;
  renderTickerControls();
  setLoading(true);
  try {
    const qs = new URLSearchParams();
    if (asOf) qs.set("as_of", asOf);
    if (refreshMoex) qs.set("refresh_moex", "1");
    const res = await fetch(`/api/dashboard/${encodeURIComponent(STATE.currentTicker)}?${qs.toString()}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    STATE.data = await res.json();
    populateAsOfDropdown();
    populateSimInputs(STATE.data.valuation.params);
    renderAll();
  } catch (err) {
    console.error("Dashboard load error:", err);
    document.getElementById("heroCompanyName").textContent = `Ошибка загрузки ${STATE.currentTicker}: ${err.message}`;
  } finally {
    setLoading(false);
  }
}

function populateAsOfDropdown() {
  const sel = document.getElementById("asOfSelect");
  const dates = STATE.data?.all_publication_dates || [];
  sel.innerHTML = `<option value="">Актуальный (все ${dates.length} публ.)</option>`;
  dates.forEach((d) => {
    const opt = document.createElement("option");
    opt.value = d;
    opt.textContent = `as_of ≤ ${d}`;
    if (d === STATE.asOf) opt.selected = true;
    sel.appendChild(opt);
  });
}

function renderAll() {
  if (!STATE.data) return;
  renderHero();
  renderOverviewTab();
  renderForensicTab();
  renderScoringTab();
  renderValuationTab();
  renderMarketTab();
  renderCorrelationsTab();
  renderBenchmarkTab();
  renderExplorerTab();
}

// ============================================================
// HERO & KPI STRIP
// ============================================================

function renderHero() {
  const d = STATE.data;
  const k = d.financials.summary_kpis || {};
  const audit = d.audit;
  const mkt = d.market;

  document.getElementById("heroCompanyName").textContent = d.company_name;
  document.getElementById("heroTickerBadge").textContent = d.ticker;
  document.getElementById("heroSectorBadge").textContent = d.sector;

  const periods = d.financials.periods || [];
  const span = periods.length ? `${periods[0].period_end} → ${periods[periods.length - 1].period_end}` : "нет данных";
  const pitTxt = d.as_of ? ` | Point-in-Time срез ≤ ${d.as_of}` : "";
  document.getElementById("heroMetaLine").textContent =
    `Периодов в БД: ${periods.length} (${span}) | База потоков KPI: ${k.flow_basis_label || "—"}${pitTxt}`;

  const badges = [];
  const auditCls = audit.passed_reports === audit.total_reports ? "badge-emerald" : "badge-amber";
  badges.push(`<span class="badge ${auditCls}">Аудит: ${audit.passed_reports}/${audit.total_reports} OK</span>`);
  if (audit.is_redacted_any) {
    badges.push(`<span class="badge badge-amber">ПП РФ № 1102 (часть строк скрыта)</span>`);
  }
  if (mkt.available && mkt.latest_price !== null) {
    const retCls = (mkt.total_return_pct || 0) >= 0 ? "badge-emerald" : "badge-coral";
    const sign = (mkt.total_return_pct || 0) >= 0 ? "+" : "";
    badges.push(`<span class="badge ${retCls}">MOEX: ${fmtNum(mkt.latest_price, 2, " ₽")} (${sign}${fmtPct(mkt.total_return_pct)})</span>`);
  } else {
    badges.push(`<span class="badge badge-muted">MOEX: нет кэша</span>`);
  }
  document.getElementById("heroBadges").innerHTML = badges.join("");

  const u = unitSuffix();
  const kpis = [
    {
      label: `Выручка (${k.flow_basis_label || "—"})`,
      val: k.revenue !== null && k.revenue !== undefined ? `${fmtMoney(k.revenue)} ${u}` : "Скрыто",
      cls: k.revenue !== null && k.revenue !== undefined ? "" : "warn",
      sub: k.ebitda_margin_pct !== null && k.ebitda_margin_pct !== undefined ? `EBITDA маржа: ${fmtPct(k.ebitda_margin_pct)}` : "Выручка не раскрыта",
    },
    {
      label: `${k.ebitda_is_proxy ? "EBIT (proxy)" : "EBITDA"} (${k.flow_basis_label || "—"})`,
      val: k.ebitda !== null && k.ebitda !== undefined ? `${fmtMoney(k.ebitda)} ${u}` : "—",
      cls: (k.ebitda ?? 0) > 0 ? "pos" : ((k.ebitda ?? 0) < 0 ? "neg" : ""),
      sub: k.ebitda_is_proxy ? "D&A не раскрыт в БД" : "EBIT + D&A",
    },
    {
      label: `Чистая прибыль (${k.flow_basis_label || "—"})`,
      val: k.net_profit !== null && k.net_profit !== undefined ? `${fmtMoney(k.net_profit)} ${u}` : "—",
      cls: (k.net_profit ?? 0) > 0 ? "pos" : ((k.net_profit ?? 0) < 0 ? "neg" : ""),
      sub: k.fcf !== null && k.fcf !== undefined ? `FCF: ${fmtMoney(k.fcf)} ${u}` : "FCF не раскрыт",
    },
    {
      label: `Активы (${k.latest_label || "—"})`,
      val: k.total_assets !== null && k.total_assets !== undefined ? `${fmtMoney(k.total_assets)} ${u}` : "—",
      cls: "",
      sub: k.cash !== null && k.cash !== undefined ? `Кэш: ${fmtMoney(k.cash)} ${u}` : "Кэш скрыт / Н/Д",
    },
    {
      label: `Собств. капитал (${k.latest_label || "—"})`,
      val: k.total_equity !== null && k.total_equity !== undefined ? `${fmtMoney(k.total_equity)} ${u}` : "—",
      cls: (k.total_equity ?? 0) > 0 ? "" : "neg",
      sub: k.equity_ratio_pct !== null && k.equity_ratio_pct !== undefined ? `Доля капитала: ${fmtPct(k.equity_ratio_pct)}` : "—",
    },
    {
      label: `Чистый долг (${k.latest_label || "—"})`,
      val: k.net_debt !== null && k.net_debt !== undefined ? `${fmtMoney(k.net_debt)} ${u}` : "Скрыто",
      cls: (k.nd_ebitda ?? 0) > 3.5 ? "neg" : ((k.nd_ebitda ?? 0) > 2 ? "warn" : ""),
      sub:
        k.nd_ebitda !== null && k.nd_ebitda !== undefined
          ? `ND / EBITDA: ${fmtNum(k.nd_ebitda, 2, "x")}`
          : (k.current_ratio !== null && k.current_ratio !== undefined ? `Current Ratio: ${fmtNum(k.current_ratio, 2, "x")}` : "Долг не раскрыт"),
    },
  ];

  document.getElementById("kpiGrid").innerHTML = kpis
    .map(
      (item) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(item.label)}</div>
        <div class="kpi-val ${item.cls}">${escapeHtml(item.val)}</div>
        <div class="kpi-sub">${escapeHtml(item.sub)}</div>
      </div>`
    )
    .join("");
}

// ============================================================
// TAB 1: OVERVIEW & FINANCIAL TRAJECTORY
// ============================================================

function renderOverviewTab() {
  const fin = STATE.data.financials;
  const periods = fin.periods || [];
  const derived = fin.derived_periods || [];
  const u = unitSuffix();
  document.getElementById("finTableUnitHint").textContent = `Значения в ${u} (проценты и мультипликаторы без масштабирования)`;

  // 1A: Scale & Profit (Annual + LTM; если годовых нет — все периоды)
  const annRows = [
    ...periods.filter((r) => r.flow_months === 12),
    ...derived.filter((r) => r.period_end.startsWith("LTM_")),
  ];
  const scaleRows = annRows.length >= 2 ? annRows : periods;
  const xScale = scaleRows.map((r) => r.label);
  const hasRev = scaleRows.some((r) => r.revenue !== null);

  if (scaleRows.length) {
    const traces = [];
    if (hasRev) {
      traces.push({
        name: "Выручка",
        type: "bar",
        x: xScale,
        y: scaleRows.map((r) => scaleMoney(r.revenue)),
        marker: { color: COLORS.blue },
      });
    } else {
      traces.push({
        name: "Прибыль до налога (PBT)",
        type: "bar",
        x: xScale,
        y: scaleRows.map((r) => scaleMoney(r.profit_before_tax)),
        marker: { color: COLORS.blue },
      });
    }
    traces.push({
      name: scaleRows.some((r) => !r.ebitda_is_proxy) ? "EBITDA" : "Операц. прибыль (EBIT)",
      type: "bar",
      x: xScale,
      y: scaleRows.map((r) => scaleMoney(r.ebitda)),
      marker: { color: COLORS.emerald },
    });
    traces.push({
      name: "Чистая прибыль",
      type: "bar",
      x: xScale,
      y: scaleRows.map((r) => scaleMoney(r.net_profit)),
      marker: { color: COLORS.amber },
    });
    Plotly.newPlot(
      "chartScale",
      traces,
      baseLayout({ barmode: "group", yaxis: { title: u, gridcolor: COLORS.grid, zerolinecolor: COLORS.zero } }),
      PLOTLY_CONFIG
    );
  } else {
    emptyPlot("chartScale", "Недостаточно данных ОПУ");
  }

  // 1B: Margins (or PBT / Tax / Net Profit if revenue redacted)
  const h2Rows = derived.filter((r) => r.period_end.startsWith("H2_"));
  const marginRows = [...periods, ...h2Rows].sort((a, b) => {
    const ka = a.period_end.startsWith("H2_") ? a.period_end.replace("H2_", "") + "-12-30" : a.period_end;
    const kb = b.period_end.startsWith("H2_") ? b.period_end.replace("H2_", "") + "-12-30" : b.period_end;
    return ka.localeCompare(kb);
  });
  const hasMargins = marginRows.some((r) => r.ebitda_margin_pct !== null || r.gross_margin_pct !== null);
  if (hasMargins) {
    const xm = marginRows.map((r) => r.label);
    const traces = [
      { name: "Валовая %", x: xm, y: marginRows.map((r) => r.gross_margin_pct), mode: "lines+markers", line: { color: COLORS.cyan, width: 2.5 } },
      { name: "EBITDA %", x: xm, y: marginRows.map((r) => r.ebitda_margin_pct), mode: "lines+markers", line: { color: COLORS.emerald, width: 2.5 } },
      { name: "EBIT %", x: xm, y: marginRows.map((r) => r.ebit_margin_pct), mode: "lines+markers", line: { color: COLORS.orange, width: 2, dash: "dash" } },
      { name: "Чистая %", x: xm, y: marginRows.map((r) => r.net_margin_pct), mode: "lines+markers", line: { color: COLORS.violet, width: 2, dash: "dot" } },
    ].filter((tr) => tr.y.some((v) => v !== null));
    Plotly.newPlot(
      "chartMargins",
      traces,
      baseLayout({ yaxis: { ticksuffix: "%", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero } }),
      PLOTLY_CONFIG
    );
  } else {
    // Fallback для закрытых отчётов (IRKT): PBT, Налоговый эффект и Чистая прибыль по всем срезам
    const xm = periods.map((r) => r.label);
    Plotly.newPlot(
      "chartMargins",
      [
        { name: "Прибыль до налога", type: "bar", x: xm, y: periods.map((r) => scaleMoney(r.profit_before_tax)), marker: { color: COLORS.cyan } },
        { name: "Налог на прибыль (вкл. ОНА)", type: "bar", x: xm, y: periods.map((r) => scaleMoney(r.income_tax_expense)), marker: { color: COLORS.violet } },
        { name: "Чистая прибыль", type: "scatter", mode: "lines+markers", x: xm, y: periods.map((r) => scaleMoney(r.net_profit)), line: { color: COLORS.amber, width: 2.8 } },
      ],
      baseLayout({ barmode: "group", yaxis: { title: u, gridcolor: COLORS.grid, zerolinecolor: COLORS.zero } }),
      PLOTLY_CONFIG
    );
  }

  // 1C: Cash Flows (OCF / CapEx / FCF / Net Profit)
  const hasCf = periods.some((r) => r.operating_cash_flow !== null || r.investing_cash_flow !== null || r.financing_cash_flow !== null);
  if (hasCf) {
    const xcf = periods.map((r) => r.label);
    const traces = [];
    if (periods.some((r) => r.operating_cash_flow !== null)) {
      traces.push({ name: "OCF", type: "bar", x: xcf, y: periods.map((r) => scaleMoney(r.operating_cash_flow)), marker: { color: COLORS.emerald } });
    }
    if (periods.some((r) => r.capex !== null)) {
      traces.push({ name: "CapEx", type: "bar", x: xcf, y: periods.map((r) => scaleMoney(r.capex)), marker: { color: COLORS.coral } });
    } else if (periods.some((r) => r.investing_cash_flow !== null)) {
      traces.push({ name: "Инвест. поток (ICF)", type: "bar", x: xcf, y: periods.map((r) => scaleMoney(r.investing_cash_flow)), marker: { color: COLORS.coral } });
    }
    if (periods.some((r) => r.fcf !== null)) {
      traces.push({ name: "FCF", type: "scatter", mode: "lines+markers", x: xcf, y: periods.map((r) => scaleMoney(r.fcf)), line: { color: COLORS.cyan, width: 2.6 } });
    } else if (periods.some((r) => r.financing_cash_flow !== null)) {
      traces.push({ name: "Финанс. поток (FCF)", type: "bar", x: xcf, y: periods.map((r) => scaleMoney(r.financing_cash_flow)), marker: { color: COLORS.violet } });
    }
    traces.push({ name: "Чистая прибыль", type: "scatter", mode: "lines+markers", x: xcf, y: periods.map((r) => scaleMoney(r.net_profit)), line: { color: COLORS.amber, width: 2, dash: "dot" } });
    Plotly.newPlot(
      "chartCashFlow",
      traces,
      baseLayout({ barmode: "group", yaxis: { title: u, gridcolor: COLORS.grid, zerolinecolor: COLORS.zero } }),
      PLOTLY_CONFIG
    );
  } else {
    emptyPlot("chartCashFlow", "Строки ДДС скрыты или отсутствуют в БД");
  }

  // 1D: Balance Sheet & Leverage
  if (periods.length) {
    const xb = periods.map((r) => r.label);
    const hasDebt = periods.some((r) => r.total_debt !== null);
    const traces = hasDebt
      ? [
          { name: "Валовый долг", type: "bar", x: xb, y: periods.map((r) => scaleMoney(r.total_debt)), marker: { color: COLORS.coral } },
          { name: "Кэш", type: "bar", x: xb, y: periods.map((r) => scaleMoney(r.cash_and_equivalents)), marker: { color: COLORS.emerald } },
          { name: "Чистый долг", type: "bar", x: xb, y: periods.map((r) => scaleMoney(r.net_debt)), marker: { color: COLORS.amber } },
          { name: "ND / EBITDA (x)", type: "scatter", mode: "lines+markers", x: xb, y: periods.map((r) => r.nd_ebitda), yaxis: "y2", line: { color: COLORS.cyan, width: 2.5 } },
        ]
      : [
          { name: "Всего активы", type: "bar", x: xb, y: periods.map((r) => scaleMoney(r.total_assets)), marker: { color: COLORS.blue } },
          { name: "Обязательства", type: "bar", x: xb, y: periods.map((r) => scaleMoney(r.total_liabilities)), marker: { color: COLORS.coral } },
          { name: "Собств. капитал", type: "bar", x: xb, y: periods.map((r) => scaleMoney(r.total_equity)), marker: { color: COLORS.emerald } },
          { name: "Доля капитала %", type: "scatter", mode: "lines+markers", x: xb, y: periods.map((r) => r.equity_ratio_pct), yaxis: "y2", line: { color: COLORS.amber, width: 2.5 } },
        ];
    Plotly.newPlot(
      "chartBalance",
      traces,
      baseLayout({
        barmode: "group",
        margin: { l: 56, r: 54, t: 22, b: 44 },
        yaxis: { title: u, gridcolor: COLORS.grid, zerolinecolor: COLORS.zero },
        yaxis2: {
          overlaying: "y",
          side: "right",
          showgrid: false,
          ticksuffix: hasDebt ? "x" : "%",
          tickfont: { color: COLORS.cyan, size: 11 },
        },
      }),
      PLOTLY_CONFIG
    );
  }

  // 1E & 1F: Debt Note (if available)
  const dnSec = document.getElementById("debtNoteSection");
  const dn = fin.debt_note;
  if (dn && (dn.fixed_rate_debt || dn.floating_rate_debt || (dn.maturity_buckets && dn.maturity_buckets.length))) {
    dnSec.classList.remove("hidden");
    document.getElementById("debtNotePeriodSub").textContent = `Срез на ${dn.period_end} (${u})`;
    if (dn.fixed_rate_debt || dn.floating_rate_debt) {
      Plotly.newPlot(
        "chartDebtRates",
        [
          {
            type: "pie",
            hole: 0.56,
            labels: ["Фиксированная ставка", "Плавающая ставка"],
            values: [scaleMoney(dn.fixed_rate_debt || 0), scaleMoney(dn.floating_rate_debt || 0)],
            marker: { colors: [COLORS.cyan, COLORS.coral] },
            textinfo: "label+percent",
            textfont: { color: "#f8fafc", size: 11.5 },
          },
        ],
        baseLayout({ showlegend: true, margin: { l: 16, r: 16, t: 16, b: 16 } }),
        PLOTLY_CONFIG
      );
    } else {
      emptyPlot("chartDebtRates", "Разбивка фикс/плавающая ставка не раскрыта");
    }

    if (dn.maturity_buckets && dn.maturity_buckets.length) {
      Plotly.newPlot(
        "chartDebtMaturity",
        [
          {
            type: "bar",
            x: dn.maturity_buckets.map((b) => b.bucket),
            y: dn.maturity_buckets.map((b) => scaleMoney(b.value)),
            marker: { color: [COLORS.coral, COLORS.amber, COLORS.blue, COLORS.emerald] },
            text: dn.maturity_buckets.map((b) => fmtMoney(b.value)),
            textposition: "outside",
            textfont: { color: COLORS.text, size: 11 },
          },
        ],
        baseLayout({ yaxis: { title: u, gridcolor: COLORS.grid }, showlegend: false }),
        PLOTLY_CONFIG
      );
    } else {
      emptyPlot("chartDebtMaturity", "График погашения не раскрыт");
    }
  } else {
    dnSec.classList.add("hidden");
  }

  // Summary Table
  const allRows = [...periods, ...derived];
  const cols = [
    ["label", "Период", "text"],
    ["publication_date", "Публикация", "text"],
    ["revenue", "Выручка", "money"],
    ["operating_profit", "EBIT", "money"],
    ["ebitda", "EBITDA", "money"],
    ["net_profit", "Чист. прибыль", "money"],
    ["ebitda_margin_pct", "EBITDA %", "pct"],
    ["operating_cash_flow", "OCF", "money"],
    ["fcf", "FCF", "money"],
    ["total_assets", "Активы", "money"],
    ["total_equity", "Капитал", "money"],
    ["net_debt", "Чистый долг", "money"],
    ["nd_ebitda", "ND/EBITDA", "mult"],
  ];
  renderGenericTable("finSummaryTable", cols, allRows, (r) => (r.is_derived ? "row-highlight" : ""));
}

// ============================================================
// TAB 2: FORENSIC & AUDIT
// ============================================================

function renderForensicTab() {
  const f = STATE.data.forensic;
  const audit = STATE.data.audit;
  const notesBox = document.getElementById("forensicNotesBox");

  if (f.notes && f.notes.length) {
    notesBox.classList.remove("hidden");
    notesBox.innerHTML = `<h4>Ключевые форензик-наблюдения по ${escapeHtml(STATE.data.ticker)}</h4><ul>${f.notes
      .map((n) => `<li>${escapeHtml(n)}</li>`)
      .join("")}</ul>`;
  } else {
    notesBox.classList.add("hidden");
  }

  const rows = f.rows || [];
  const x = rows.map((r) => r.label);

  // 2A: Sloan Accruals & Cash Conversion
  if (f.has_sloan) {
    Plotly.newPlot(
      "chartSloan",
      [
        {
          name: "Sloan Accruals (% активов)",
          type: "bar",
          x,
          y: rows.map((r) => r.sloan_accruals_pct),
          marker: {
            color: rows.map((r) =>
              r.sloan_accruals_pct === null ? COLORS.slate : Math.abs(r.sloan_accruals_pct) > 10 ? COLORS.coral : COLORS.emerald
            ),
          },
        },
        {
          name: "Cash Conversion (OCF/NI)",
          type: "scatter",
          mode: "lines+markers",
          x,
          y: rows.map((r) => r.cash_conversion),
          yaxis: "y2",
          line: { color: COLORS.cyan, width: 2.5 },
        },
      ],
      baseLayout({
        margin: { l: 56, r: 54, t: 22, b: 44 },
        yaxis: { title: "Sloan %", ticksuffix: "%", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero },
        yaxis2: { overlaying: "y", side: "right", showgrid: false, ticksuffix: "x", tickfont: { color: COLORS.cyan } },
        shapes: [
          { type: "line", xref: "paper", x0: 0, x1: 1, y0: 10, y1: 10, line: { color: COLORS.coral, width: 1, dash: "dash" } },
          { type: "line", xref: "paper", x0: 0, x1: 1, y0: -10, y1: -10, line: { color: COLORS.coral, width: 1, dash: "dash" } },
        ],
      }),
      PLOTLY_CONFIG
    );
  } else {
    // Если OCF скрыт (как у IRKT), показываем ОНА % капитала и долю краткосрочных обязательств
    Plotly.newPlot(
      "chartSloan",
      [
        { name: "Краткосрочные обяз-ва / Все обяз-ва %", type: "bar", x, y: rows.map((r) => r.st_liab_share_pct), marker: { color: COLORS.coral } },
        { name: "ОНА (DTA) / Капитал %", type: "scatter", mode: "lines+markers", x, y: rows.map((r) => r.dta_to_equity_pct), line: { color: COLORS.amber, width: 2.6 } },
      ],
      baseLayout({ yaxis: { ticksuffix: "%", gridcolor: COLORS.grid } }),
      PLOTLY_CONFIG
    );
  }

  // 2B: Working Capital Cycle OR Capital Decomposition
  const u = unitSuffix();
  if (f.has_working_capital) {
    document.getElementById("chartForensicRightTitle").textContent = "Цикл оборотного капитала (CCC, дни)";
    document.getElementById("chartForensicRightSub").textContent = f.has_shareholder_overlay
      ? "DSO очищен от дебиторки акционера; DIO / DPO / CCC"
      : "DSO, DIO, DPO и чистый цикл CCC (дни)";
    Plotly.newPlot(
      "chartForensicRight",
      [
        { name: "DSO (чистый)", type: "bar", x, y: rows.map((r) => r.dso_clean_days), marker: { color: COLORS.cyan } },
        { name: "DIO (запасы)", type: "bar", x: x, y: rows.map((r) => r.dio_days), marker: { color: COLORS.amber } },
        { name: "DPO (кредиторка)", type: "bar", x: x, y: rows.map((r) => r.dpo_days), marker: { color: COLORS.violet } },
        { name: "CCC (дни)", type: "scatter", mode: "lines+markers", x, y: rows.map((r) => r.ccc_clean_days), line: { color: COLORS.emerald, width: 2.8 } },
      ],
      baseLayout({ barmode: "group", yaxis: { title: "Дни", gridcolor: COLORS.grid } }),
      PLOTLY_CONFIG
    );
  } else {
    document.getElementById("chartForensicRightTitle").textContent = `Форензик-декомпозиция капитала (${u})`;
    document.getElementById("chartForensicRightSub").textContent = "Уставный капитал vs Накопленный убыток vs Итого капитал";
    Plotly.newPlot(
      "chartForensicRight",
      [
        { name: "Уставный капитал", type: "bar", x, y: rows.map((r) => scaleMoney(r.share_capital)), marker: { color: COLORS.blue } },
        { name: "Нераспред. прибыль / убыток", type: "bar", x, y: rows.map((r) => scaleMoney(r.retained_earnings)), marker: { color: COLORS.coral } },
        { name: "Итого капитал", type: "scatter", mode: "lines+markers", x, y: rows.map((r) => scaleMoney(r.equity_reported)), line: { color: COLORS.emerald, width: 2.8 } },
      ],
      baseLayout({ barmode: "relative", yaxis: { title: u, gridcolor: COLORS.grid } }),
      PLOTLY_CONFIG
    );
  }

  // Forensic Table
  const fCols = [
    ["label", "Период", "text"],
    ["sloan_accruals_pct", "Sloan %", "pct"],
    ["cash_conversion", "OCF / NI", "mult"],
    ["dso_clean_days", "DSO (дн)", "num1"],
    ["dio_days", "DIO (дн)", "num1"],
    ["dpo_days", "DPO (дн)", "num1"],
    ["ccc_clean_days", "CCC (дн)", "num1"],
    ["equity_reported", "Капитал отч.", "money"],
    ["equity_forensic_adj", "Капитал скорр.", "money"],
    ["dta_to_equity_pct", "ОНА / Капитал %", "pct"],
    ["st_liab_share_pct", "Кратк. обяз. %", "pct"],
  ];
  renderGenericTable("forensicTable", fCols, rows);

  // Live Audit Table
  document.getElementById("auditSummarySub").textContent =
    `Проверено отчётов: ${audit.total_reports} | Прошли без ошибок: ${audit.passed_reports}`;
  const aEl = document.getElementById("auditTable");
  aEl.innerHTML = `
    <thead>
      <tr>
        <th>Период</th>
        <th>Публикация</th>
        <th>Формы</th>
        <th class="num">Строк</th>
        <th>Статус БД</th>
        <th>Живая проверка</th>
        <th>Замечания / ошибки</th>
      </tr>
    </thead>
    <tbody>
      ${audit.reports
        .map((r) => {
          const badge = r.live_valid
            ? `<span class="badge badge-emerald">VALID (0 err)</span>`
            : `<span class="badge badge-coral">FAIL (${r.error_count} err)</span>`;
          const redBadge = r.is_redacted ? ` <span class="badge badge-amber">ПП 1102</span>` : "";
          const msgs = [
            ...r.errors.map((e) => `<div class="val-neg">✗ [${escapeHtml(e.rule_id)}] ${escapeHtml(e.message)}</div>`),
            ...r.warnings.slice(0, 2).map((w) => `<div class="val-warn">⚠ [${escapeHtml(w.rule_id)}] ${escapeHtml(w.message)}</div>`),
          ].join("");
          return `
            <tr>
              <td><strong>${escapeHtml(r.period_end)}</strong> (${r.period_months}M)</td>
              <td class="num">${escapeHtml(r.publication_date)}</td>
              <td>${r.statements.map((s) => STMT_LABELS[s] || s).join(", ")}</td>
              <td class="num">${r.row_count}</td>
              <td>${escapeHtml(r.db_statuses.join(", "))}${redBadge}</td>
              <td>${badge}</td>
              <td class="wrap">${msgs || '<span class="val-muted">Ошибок нет</span>'}</td>
            </tr>`;
        })
        .join("")}
    </tbody>`;
}

// ============================================================
// TAB 3: SCORING (ALTMAN Z'' & PIOTROSKI F-SCORE)
// ============================================================

function renderScoringTab() {
  const sc = STATE.data.scoring;
  const alt = sc.altman || [];
  const eff = sc.efficiency || [];
  const pio = sc.piotroski || {};

  const lastAlt = [...alt].reverse().find((r) => r.z_score !== null) || {};
  const lastEff = eff[eff.length - 1] || {};

  const zCls = lastAlt.z_score >= 5.85 ? "badge-emerald" : lastAlt.z_score >= 4.15 ? "badge-amber" : "badge-coral";
  const fRatio = pio.max_evaluable ? pio.score / pio.max_evaluable : 0;
  const fCls = fRatio >= 0.7 ? "badge-emerald" : fRatio >= 0.4 ? "badge-amber" : "badge-coral";

  const segs = (pio.criteria || [])
    .map((c) => `<div class="fscore-seg ${c.passed === true ? "pass" : c.passed === false ? "fail" : ""}" title="${escapeHtml(c.id)}: ${escapeHtml(c.name)}"></div>`)
    .join("");

  document.getElementById("scoreHeroGrid").innerHTML = `
    <div class="score-card">
      <div class="score-card-top">
        <span class="kpi-label">Altman Z''-Score (EM) — ${escapeHtml(lastAlt.label || "—")}</span>
        <span class="badge ${zCls}">${escapeHtml(lastAlt.zone || "Н/Д")}</span>
      </div>
      <div class="score-big">${fmtNum(lastAlt.z_score, 2)}</div>
      <div class="kpi-sub">X1=${fmtNum(lastAlt.x1_wc_ta, 2)} | X2=${fmtNum(lastAlt.x2_re_ta, 2)} | X3=${fmtNum(lastAlt.x3_ebit_ta, 2)} | X4=${fmtNum(lastAlt.x4_eq_tl, 2)}</div>
    </div>
    <div class="score-card">
      <div class="score-card-top">
        <span class="kpi-label">Piotroski F-Score (${escapeHtml(pio.period_label || "—")})</span>
        <span class="badge ${fCls}">${pio.score ?? "—"} / ${pio.max_evaluable || 9}</span>
      </div>
      <div class="score-big">${pio.score !== null && pio.score !== undefined ? `${pio.score} из ${pio.max_evaluable}` : "—"}</div>
      <div class="fscore-bars">${segs}</div>
    </div>
    <div class="score-card">
      <div class="score-card-top">
        <span class="kpi-label">Эффективность (${escapeHtml(lastEff.label || "—")})</span>
        <span class="badge badge-cyan">КС ЦБ: ${fmtPct(lastEff.cbr_key_rate_pct, 1)}</span>
      </div>
      <div class="score-big">${lastEff.roic_pct !== null && lastEff.roic_pct !== undefined ? `ROIC ${fmtPct(lastEff.roic_pct)}` : `ROE ${fmtPct(lastEff.roe_pct)}`}</div>
      <div class="kpi-sub">ROA: ${fmtPct(lastEff.roa_pct)} | ROE: ${fmtPct(lastEff.roe_pct)} | Ставка долга: ${fmtPct(lastEff.eff_debt_rate_pct)}</div>
    </div>`;

  // 3A: Altman trajectory with Safe / Grey / Distress bands
  if (alt.some((r) => r.z_score !== null)) {
    const zVals = alt.map((r) => r.z_score).filter((v) => v !== null);
    const yMin = Math.min(0, ...zVals) - 1;
    const yMax = Math.max(7.5, ...zVals) + 1;
    Plotly.newPlot(
      "chartAltman",
      [
        {
          name: "Altman Z'' (EM)",
          type: "scatter",
          mode: "lines+markers+text",
          x: alt.map((r) => r.label),
          y: alt.map((r) => r.z_score),
          text: alt.map((r) => (r.z_score !== null ? r.z_score.toFixed(2) : "")),
          textposition: "top center",
          textfont: { color: COLORS.text, size: 11 },
          line: { color: COLORS.cyan, width: 3 },
          marker: {
            size: 10,
            color: alt.map((r) => (r.z_score >= 5.85 ? COLORS.emerald : r.z_score >= 4.15 ? COLORS.amber : COLORS.coral)),
          },
        },
      ],
      baseLayout({
        yaxis: { range: [yMin, yMax], gridcolor: COLORS.grid, title: "Z''-Score" },
        shapes: [
          { type: "rect", xref: "paper", x0: 0, x1: 1, y0: yMin, y1: 4.15, fillcolor: "rgba(248,113,113,0.10)", line: { width: 0 } },
          { type: "rect", xref: "paper", x0: 0, x1: 1, y0: 4.15, y1: 5.85, fillcolor: "rgba(251,191,36,0.09)", line: { width: 0 } },
          { type: "rect", xref: "paper", x0: 0, x1: 1, y0: 5.85, y1: yMax, fillcolor: "rgba(52,211,153,0.08)", line: { width: 0 } },
          { type: "line", xref: "paper", x0: 0, x1: 1, y0: 4.15, y1: 4.15, line: { color: COLORS.coral, dash: "dash", width: 1 } },
          { type: "line", xref: "paper", x0: 0, x1: 1, y0: 5.85, y1: 5.85, line: { color: COLORS.emerald, dash: "dash", width: 1 } },
        ],
      }),
      PLOTLY_CONFIG
    );
  } else {
    emptyPlot("chartAltman", "Недостаточно данных баланса для Altman Z''");
  }

  // 3B: ROE / ROA / ROIC / Effective Debt Rate vs CBR Key Rate
  const xe = eff.map((r) => r.label);
  const effTraces = [
    { name: "ROIC %", x: xe, y: eff.map((r) => r.roic_pct), mode: "lines+markers", line: { color: COLORS.emerald, width: 2.5 } },
    { name: "ROE %", x: xe, y: eff.map((r) => r.roe_pct), mode: "lines+markers", line: { color: COLORS.cyan, width: 2.5 } },
    { name: "ROA %", x: xe, y: eff.map((r) => r.roa_pct), mode: "lines+markers", line: { color: COLORS.violet, width: 2 } },
    { name: "Эфф. ставка долга %", x: xe, y: eff.map((r) => r.eff_debt_rate_pct), mode: "lines+markers", line: { color: COLORS.coral, width: 2.2, dash: "dash" } },
    { name: "КС ЦБ %", x: xe, y: eff.map((r) => r.cbr_key_rate_pct), mode: "lines+markers", line: { color: COLORS.amber, width: 2, dash: "dot" } },
  ].filter((tr) => tr.y.some((v) => v !== null));
  Plotly.newPlot(
    "chartEfficiency",
    effTraces,
    baseLayout({ yaxis: { ticksuffix: "%", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero } }),
    PLOTLY_CONFIG
  );

  // Piotroski Checklist
  document.getElementById("piotroskiSub").textContent = pio.prev_label
    ? `Сравнение ${pio.period_label} vs ${pio.prev_label} — доступно ${pio.max_evaluable} из 9 критериев`
    : `Одиночный период ${pio.period_label || "—"} — доступно ${pio.max_evaluable} из 9 критериев`;

  document.getElementById("piotroskiChecklist").innerHTML = (pio.criteria || [])
    .map((c) => {
      const cls = c.passed === true ? "pass" : c.passed === false ? "fail" : "na";
      const sym = c.passed === true ? "✓" : c.passed === false ? "✗" : "—";
      return `
        <div class="check-item">
          <div class="check-icon ${cls}">${sym}</div>
          <div>
            <div class="check-title">${escapeHtml(c.id)}. ${escapeHtml(c.name)}</div>
            <div class="check-detail">${escapeHtml(c.detail)}</div>
          </div>
        </div>`;
    })
    .join("");
}

// ============================================================
// TAB 4: VALUATION, SENSITIVITY & MONTE CARLO
// ============================================================

function populateSimInputs(p) {
  if (!p) return;
  document.getElementById("simRev").value = p.revenue_base_m ?? "";
  document.getElementById("simMargin").value = p.ebitda_margin_pct ?? "";
  document.getElementById("simKs").value = p.key_rate_pct ?? "";
  document.getElementById("simMult").value = p.target_ev_ebitda ?? "";
  document.getElementById("simDebt").value = p.gross_debt_m ?? "";
  document.getElementById("simCash").value = p.cash_m ?? "";
  document.getElementById("simPayout").value = p.payout_ratio_pct ?? "";
  document.getElementById("simPrice").value = p.current_price ?? "";
}

async function runLiveSimulation() {
  if (!STATE.currentTicker) return;
  setLoading(true);
  try {
    const body = {
      as_of: STATE.asOf || null,
      revenue_base_m: Number(document.getElementById("simRev").value),
      ebitda_margin_pct: Number(document.getElementById("simMargin").value),
      key_rate_pct: Number(document.getElementById("simKs").value),
      target_ev_ebitda: Number(document.getElementById("simMult").value),
      gross_debt_m: Number(document.getElementById("simDebt").value),
      cash_m: Number(document.getElementById("simCash").value),
      payout_ratio_pct: Number(document.getElementById("simPayout").value),
      current_price: Number(document.getElementById("simPrice").value),
    };
    const res = await fetch(`/api/simulate/${encodeURIComponent(STATE.currentTicker)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    STATE.data.valuation = await res.json();
    renderValuationTab();
  } catch (err) {
    console.error("Simulation error:", err);
  } finally {
    setLoading(false);
  }
}

function renderValuationTab() {
  const val = STATE.data.valuation;
  if (!val) return;
  const sens = val.sensitivity;
  const mc = val.monte_carlo;
  const u = unitSuffix();

  // 4A: Sensitivity Heatmap
  const isNp = STATE.sensMode === "np";
  const zRaw = isNp ? sens.net_profit_m : sens.div_yield_pct;
  const zPlot = isNp ? zRaw.map((row) => row.map((v) => scaleMoney(v))) : zRaw;
  const zText = isNp
    ? zRaw.map((row) => row.map((v) => fmtMoney(v, STATE.unit === "bln" ? 1 : 0)))
    : zRaw.map((row) => row.map((v) => `${v.toFixed(1)}%`));

  Plotly.newPlot(
    "chartSensitivity",
    [
      {
        type: "heatmap",
        x: sens.margin_grid.map((m) => `${m}%`),
        y: sens.ks_grid.map((k) => `КС ${k}%`),
        z: zPlot,
        text: zText,
        texttemplate: "%{text}",
        textfont: { family: "JetBrains Mono, monospace", size: 11, color: "#080c14" },
        colorscale: isNp
          ? [
              [0, "#f87171"],
              [0.45, "#fbbf24"],
              [1, "#34d399"],
            ]
          : [
              [0, "#1e293b"],
              [0.45, "#38bdf8"],
              [1, "#34d399"],
            ],
        hovertemplate: `Маржа: %{x}<br>%{y}<br>${isNp ? "Чистая прибыль" : "Див. дох."}: %{text}<extra></extra>`,
        colorbar: {
          title: { text: isNp ? u : "%", font: { color: COLORS.muted, size: 11 } },
          tickfont: { color: COLORS.muted, size: 10 },
        },
      },
    ],
    baseLayout({
      hovermode: "closest",
      margin: { l: 74, r: 24, t: 18, b: 48 },
      xaxis: { title: "EBITDA-маржа", tickfont: { color: COLORS.muted } },
      yaxis: { title: "Ключевая ставка ЦБ", autorange: "reversed", tickfont: { color: COLORS.muted } },
    }),
    PLOTLY_CONFIG
  );

  // 4B: Monte Carlo Distribution (3 regimes)
  const regs = mc.regimes;
  const curP = mc.current_price;
  Plotly.newPlot(
    "chartMonteCarlo",
    [
      {
        name: `Стресс (мед. ${regs.bear.median} ₽)`,
        type: "bar",
        x: mc.bin_centers,
        y: regs.bear.counts,
        marker: { color: "rgba(248, 113, 113, 0.45)" },
      },
      {
        name: `Базовый (мед. ${regs.base.median} ₽)`,
        type: "bar",
        x: mc.bin_centers,
        y: regs.base.counts,
        marker: { color: "rgba(56, 189, 248, 0.55)" },
      },
      {
        name: `Оптимистичный (мед. ${regs.bull.median} ₽)`,
        type: "bar",
        x: mc.bin_centers,
        y: regs.bull.counts,
        marker: { color: "rgba(52, 211, 153, 0.42)" },
      },
    ],
    baseLayout({
      barmode: "overlay",
      xaxis: { title: "Справедливая цена акции (₽)", gridcolor: COLORS.grid },
      yaxis: { title: "Частота (из 10 000)", gridcolor: COLORS.grid },
      shapes: [
        {
          type: "line",
          x0: curP,
          x1: curP,
          yref: "paper",
          y0: 0,
          y1: 1,
          line: { color: COLORS.amber, width: 2.5, dash: "dash" },
        },
      ],
      annotations: [
        {
          x: curP,
          yref: "paper",
          y: 0.96,
          text: `Текущая: ${curP} ₽`,
          showarrow: false,
          xanchor: "left",
          xshift: 6,
          font: { color: COLORS.amber, size: 11.5, family: "JetBrains Mono, monospace" },
          bgcolor: "rgba(15, 22, 35, 0.85)",
        },
      ],
    }),
    PLOTLY_CONFIG
  );

  // Monte Carlo Quantile Table
  const mcRows = [regs.bear, regs.base, regs.bull];
  const mcCols = [
    ["name", "Сценарий", "text"],
    ["p10", "P10 (₽)", "num2"],
    ["p25", "P25 (₽)", "num2"],
    ["median", "Медиана (₽)", "num2"],
    ["mean", "Среднее (₽)", "num2"],
    ["p75", "P75 (₽)", "num2"],
    ["p90", "P90 (₽)", "num2"],
    ["upside_median_pct", "Апсайд к медиане", "signed_pct"],
    ["prob_upside_pct", "P(Цена > текущей)", "pct"],
  ];
  renderGenericTable("mcTable", mcCols, mcRows, (r) => (r.name === "Базовый" ? "row-highlight" : ""));
}

// ============================================================
// TAB 5: MOEX MARKET & MULTI-EVENT STUDY
// ============================================================

function renderMarketTab() {
  const m = STATE.data.market;
  const unavail = document.getElementById("marketUnavailableBox");
  const content = document.getElementById("marketContent");

  if (!m || !m.available) {
    unavail.classList.remove("hidden");
    content.classList.add("hidden");
    unavail.innerHTML = `
      <h3>Рыночные данные MOEX для ${escapeHtml(STATE.data.ticker)} ещё не загружены</h3>
      <p style="margin-bottom: 14px;">${escapeHtml(m?.message || "Кэш отсутствует.")}</p>
      <button class="btn btn-primary" onclick="selectTicker(STATE.currentTicker, { asOf: STATE.asOf, refreshMoex: true })">
        ↻ Попробовать загрузить с MOEX ISS
      </button>`;
    return;
  }

  unavail.classList.add("hidden");
  content.classList.remove("hidden");

  // Market KPI Strip
  const mkpis = [
    { label: `Последняя цена (${m.latest_date})`, val: `${fmtNum(m.latest_price, 2, " ₽")}`, cls: "", sub: `Торговых дней: ${m.n_days}` },
    { label: "Доходность за период", val: `${m.total_return_pct >= 0 ? "+" : ""}${fmtPct(m.total_return_pct)}`, cls: m.total_return_pct >= 0 ? "pos" : "neg", sub: "От начала доступной истории" },
    { label: "Макс. просадка (Drawdown)", val: fmtPct(m.max_drawdown_pct), cls: "neg", sub: `Волатильность (год.): ${fmtPct(m.ann_volatility_pct)}` },
    { label: "Средний оборот (60 дн.)", val: `${fmtNum(m.avg_turnover_60d_m, 1, " млн ₽")}`, cls: "", sub: `Событий публикации: ${m.event_study.table.length}` },
  ];
  document.getElementById("marketKpiGrid").innerHTML = mkpis
    .map(
      (k) => `<div class="kpi-card"><div class="kpi-label">${escapeHtml(k.label)}</div><div class="kpi-val ${k.cls}">${escapeHtml(k.val)}</div><div class="kpi-sub">${escapeHtml(k.sub)}</div></div>`
    )
    .join("");

  // 5A: Normalized trajectories + publication date markers
  const palette = [COLORS.cyan, COLORS.slate, COLORS.coral, COLORS.emerald, COLORS.violet];
  const normTraces = Object.entries(m.normalized).map(([sym, vals], idx) => ({
    name: sym,
    type: "scatter",
    mode: "lines",
    x: m.dates,
    y: vals,
    line: {
      color: palette[idx % palette.length],
      width: sym === STATE.data.ticker ? 3 : 1.8,
      dash: sym === "IMOEX" ? "dash" : "solid",
    },
  }));
  const pubShapes = (m.event_study.table || []).map((ev) => ({
    type: "line",
    x0: ev.t0_trade_date,
    x1: ev.t0_trade_date,
    yref: "paper",
    y0: 0,
    y1: 1,
    line: { color: "rgba(251, 191, 36, 0.45)", width: 1.2, dash: "dot" },
  }));
  Plotly.newPlot(
    "chartMarketNorm",
    normTraces,
    baseLayout({
      yaxis: { title: "Индекс (база = 100)", gridcolor: COLORS.grid },
      shapes: pubShapes,
    }),
    PLOTLY_CONFIG
  );

  // 5B: Drawdown & Daily Turnover
  Plotly.newPlot(
    "chartDrawdown",
    [
      {
        name: "Просадка %",
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        x: m.dates,
        y: m.drawdown_pct,
        line: { color: COLORS.coral, width: 1.6 },
        fillcolor: "rgba(248, 113, 113, 0.22)",
      },
      {
        name: "Оборот (млн ₽)",
        type: "bar",
        x: m.dates,
        y: m.turnover_m,
        yaxis: "y2",
        marker: { color: "rgba(56, 189, 248, 0.35)" },
      },
    ],
    baseLayout({
      margin: { l: 56, r: 56, t: 22, b: 44 },
      yaxis: { title: "Просадка %", ticksuffix: "%", gridcolor: COLORS.grid },
      yaxis2: { overlaying: "y", side: "right", showgrid: false, title: "млн ₽", tickfont: { color: COLORS.cyan } },
    }),
    PLOTLY_CONFIG
  );

  // 5C: Multi-Event Study CAR
  const es = m.event_study;
  if (es.events && es.events.length) {
    const evTraces = es.events.map((ev) => ({
      name: ev.period_end,
      type: "scatter",
      mode: "lines",
      x: es.rel_days,
      y: ev.car_pct,
      line: { width: 1.5 },
      opacity: 0.65,
    }));
    evTraces.push({
      name: "Средний CAR",
      type: "scatter",
      mode: "lines+markers",
      x: es.rel_days,
      y: es.avg_car_pct,
      line: { color: "#ffffff", width: 3.2 },
      marker: { size: 5, color: COLORS.amber },
    });
    Plotly.newPlot(
      "chartEventStudy",
      evTraces,
      baseLayout({
        xaxis: { title: "Торговые дни от даты публикации (T=0)", gridcolor: COLORS.grid },
        yaxis: { title: "CAR сверх IMOEX (%)", ticksuffix: "%", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero },
        shapes: [{ type: "line", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1, line: { color: COLORS.amber, width: 1.8, dash: "dash" } }],
      }),
      PLOTLY_CONFIG
    );
  } else {
    emptyPlot("chartEventStudy", "Даты публикаций вне диапазона доступных котировок MOEX");
  }

  // Event Study Table
  const evCols = [
    ["period_end", "Отчётный период", "text"],
    ["pub_date", "Дата публикации", "text"],
    ["t0_trade_date", "Торговый день T0", "text"],
    ["t0_price", "Цена T0 (₽)", "num2"],
    ["car_t1", "CAR T+1", "signed_pct"],
    ["car_t5", "CAR T+5", "signed_pct"],
    ["car_t10", "CAR T+10", "signed_pct"],
    ["car_t20", "CAR T+20", "signed_pct"],
  ];
  renderGenericTable("eventTable", evCols, es.table || []);
}

// ============================================================
// TAB 6: CORRELATIONS & MULTIFACTOR OLS
// ============================================================

function renderCorrelationsTab() {
  const m = STATE.data.market;
  const unavail = document.getElementById("corrUnavailableBox");
  const content = document.getElementById("corrContent");

  if (!m || !m.available || !m.correlations.table.length) {
    unavail.classList.remove("hidden");
    content.classList.add("hidden");
    unavail.innerHTML = `
      <h3>Недостаточно рыночных данных MOEX для корреляционного и OLS-анализа</h3>
      <p>${escapeHtml(m?.message || "Загрузите котировки MOEX для выбранного тикера.")}</p>`;
    return;
  }

  unavail.classList.add("hidden");
  content.classList.remove("hidden");

  const corr = m.correlations;
  document.getElementById("corrMatrixSub").textContent = corr.matrix_freq;

  // 6A: Correlation Heatmap
  Plotly.newPlot(
    "chartCorrMatrix",
    [
      {
        type: "heatmap",
        x: corr.matrix_labels,
        y: corr.matrix_labels,
        z: corr.matrix_values,
        zmin: -1,
        zmax: 1,
        text: corr.matrix_values.map((r) => r.map((v) => (v !== null ? v.toFixed(2) : ""))),
        texttemplate: "%{text}",
        textfont: { family: "JetBrains Mono, monospace", size: 10 },
        colorscale: [
          [0, "#f87171"],
          [0.5, "#1e293b"],
          [1, "#34d399"],
        ],
      },
    ],
    baseLayout({
      hovermode: "closest",
      margin: { l: 70, r: 24, t: 18, b: 64 },
      yaxis: { autorange: "reversed", tickfont: { color: COLORS.muted, size: 10.5 } },
      xaxis: { tickfont: { color: COLORS.muted, size: 10.5 } },
    }),
    PLOTLY_CONFIG
  );

  // 6B: Ranked Correlation Bars
  const top = [...corr.table].slice(0, 12).reverse();
  Plotly.newPlot(
    "chartCorrBars",
    [
      {
        name: "Недельная Pearson",
        type: "bar",
        orientation: "h",
        y: top.map((r) => r.symbol),
        x: top.map((r) => r.pearson_weekly ?? r.pearson_daily),
        marker: { color: top.map((r) => ((r.pearson_weekly ?? r.pearson_daily) >= 0.5 ? COLORS.emerald : COLORS.cyan)) },
        text: top.map((r) => `r=${(r.pearson_weekly ?? r.pearson_daily).toFixed(2)} | β=${(r.beta_weekly ?? r.beta_daily).toFixed(2)}`),
        textposition: "outside",
        textfont: { color: COLORS.text, size: 10.5, family: "JetBrains Mono, monospace" },
      },
    ],
    baseLayout({
      margin: { l: 74, r: 105, t: 18, b: 44 },
      xaxis: { range: [-0.4, 1.15], title: "Корреляция Pearson", gridcolor: COLORS.grid },
      showlegend: false,
    }),
    PLOTLY_CONFIG
  );

  // 6C: Rolling Beta & Correlation
  const roll = corr.rolling;
  document.getElementById("rollingBetaSub").textContent = `Скользящее окно: ${roll.window} торговых дней (против IMOEX)`;
  if (roll.dates && roll.dates.length) {
    Plotly.newPlot(
      "chartRollingBeta",
      [
        { name: `Бета (${roll.window}д)`, type: "scatter", mode: "lines", x: roll.dates, y: roll.beta_vs_imoex, line: { color: COLORS.cyan, width: 2.2 } },
        { name: `Корреляция (${roll.window}д)`, type: "scatter", mode: "lines", x: roll.dates, y: roll.corr_vs_imoex, yaxis: "y2", line: { color: COLORS.emerald, width: 2, dash: "dot" } },
      ],
      baseLayout({
        margin: { l: 56, r: 54, t: 22, b: 44 },
        yaxis: { title: "Бета к IMOEX", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero },
        yaxis2: { overlaying: "y", side: "right", range: [-1, 1], showgrid: false, title: "Корреляция", tickfont: { color: COLORS.emerald } },
      }),
      PLOTLY_CONFIG
    );
  }

  // OLS Tables
  renderOlsTable("olsDailyTable", "olsDailySub", m.ols.daily);
  renderOlsTable("olsWeeklyTable", "olsWeeklySub", m.ols.weekly);
}

function renderOlsTable(tableId, subId, ols) {
  const el = document.getElementById(tableId);
  const sub = document.getElementById(subId);
  if (!ols) {
    sub.textContent = "Недостаточно наблюдений";
    el.innerHTML = `<tbody><tr><td class="val-muted">Нет данных для OLS</td></tr></tbody>`;
    return;
  }
  sub.textContent = `N = ${ols.n_obs} | R² = ${(ols.r2 * 100).toFixed(1)}% | Adj R² = ${(ols.adj_r2 * 100).toFixed(1)}%`;
  el.innerHTML = `
    <thead>
      <tr>
        <th>Фактор</th>
        <th class="num">Коэф. (β)</th>
        <th class="num">Std Err</th>
        <th class="num">t-stat</th>
        <th class="num">p-value</th>
        <th>Значимость</th>
      </tr>
    </thead>
    <tbody>
      ${ols.factors
        .map(
          (f) => `
          <tr class="${f.significant ? "row-highlight" : ""}">
            <td><strong>${escapeHtml(f.factor)}</strong></td>
            <td class="num ${f.coef > 0 ? "val-pos" : "val-neg"}">${f.coef.toFixed(4)}</td>
            <td class="num">${f.std_err.toFixed(4)}</td>
            <td class="num">${f.t_stat.toFixed(2)}</td>
            <td class="num">${f.p_value.toFixed(4)}</td>
            <td>${f.significant ? '<span class="badge badge-emerald">p &lt; 0.05</span>' : '<span class="badge badge-muted">н/з</span>'}</td>
          </tr>`
        )
        .join("")}
    </tbody>`;
}

// ============================================================
// TAB 7: PEER BENCHMARKING & CROSS-DB COMPARISON
// ============================================================

function renderBenchmarkTab() {
  const bm = STATE.data.benchmarking;
  const peers = bm.sector_peers || [];
  const med = bm.sector_medians || {};

  const chartsWrap = document.getElementById("peerChartsWrap");
  const peerCard = document.getElementById("sectorPeerTableCard");

  if (peers.length) {
    chartsWrap.classList.remove("hidden");
    peerCard.classList.remove("hidden");

    // 7A: Positioning Scatter (ND/EBITDA vs EBITDA Margin 26)
    Plotly.newPlot(
      "chartPeerScatter",
      [
        {
          type: "scatter",
          mode: "markers+text",
          x: peers.map((p) => p.nd_ebitda),
          y: peers.map((p) => p.ebitda_m_26),
          text: peers.map((p) => p.company),
          textposition: "top center",
          textfont: { color: COLORS.text, size: 11 },
          marker: {
            size: peers.map((p) => Math.max(16, Math.min(48, Math.sqrt(p.revenue_b) * 1.4 + 14))),
            color: peers.map((p) => (p.is_target ? COLORS.amber : COLORS.cyan)),
            line: { color: "#ffffff", width: 1.5 },
            opacity: 0.88,
          },
          hovertemplate: "<b>%{text}</b><br>ND/EBITDA: %{x:.2f}x<br>EBITDA-маржа 26: %{y:.1f}%<extra></extra>",
        },
      ],
      baseLayout({
        hovermode: "closest",
        showlegend: false,
        xaxis: { title: "Net Debt / EBITDA (x)", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero },
        yaxis: { title: "EBITDA-маржа 2026 (%)", ticksuffix: "%", gridcolor: COLORS.grid, zerolinecolor: COLORS.zero },
        shapes: med.nd_ebitda !== undefined
          ? [
              { type: "line", x0: med.nd_ebitda, x1: med.nd_ebitda, yref: "paper", y0: 0, y1: 1, line: { color: COLORS.muted, dash: "dash", width: 1.2 } },
              { type: "line", xref: "paper", x0: 0, x1: 1, y0: med.ebitda_m_26, y1: med.ebitda_m_26, line: { color: COLORS.muted, dash: "dash", width: 1.2 } },
            ]
          : [],
      }),
      PLOTLY_CONFIG
    );

    // 7B: Margin Shift 2025 -> 2026
    Plotly.newPlot(
      "chartPeerMarginShift",
      [
        { name: "EBITDA-маржа 2025", type: "bar", x: peers.map((p) => p.company), y: peers.map((p) => p.ebitda_m_25), marker: { color: "rgba(148, 163, 184, 0.45)" } },
        { name: "EBITDA-маржа 2026", type: "bar", x: peers.map((p) => p.company), y: peers.map((p) => p.ebitda_m_26), marker: { color: peers.map((p) => (p.is_target ? COLORS.amber : COLORS.emerald)) } },
      ],
      baseLayout({ barmode: "group", yaxis: { ticksuffix: "%", gridcolor: COLORS.grid } }),
      PLOTLY_CONFIG
    );

    document.getElementById("peerMediansSub").textContent =
      med.ebitda_m_26 !== undefined
        ? `Медиана аналогов: EBITDA-маржа ${med.ebitda_m_26}% | ND/EBITDA ${med.nd_ebitda}x | Рост выручки ${med.rev_growth_pct}%`
        : "";

    const pCols = [
      ["company", "Компания", "text"],
      ["segment", "Сегмент", "text"],
      ["revenue_b", "Выручка (млрд ₽)", "num1"],
      ["rev_growth_pct", "Рост выр. %", "signed_pct"],
      ["ebitda_m_25", "EBITDA 25 %", "pct"],
      ["ebitda_m_26", "EBITDA 26 %", "pct"],
      ["nd_ebitda", "ND / EBITDA", "mult"],
    ];
    renderGenericTable("sectorPeerTable", pCols, peers, (r) => (r.is_target ? "row-highlight" : ""));
  } else {
    chartsWrap.classList.add("hidden");
    peerCard.classList.add("hidden");
  }

  // Cross-DB Live Comparison (clickable rows to switch tickers!)
  const dbRows = bm.db_comparison || [];
  const u = unitSuffix();
  const el = document.getElementById("dbComparisonTable");
  el.innerHTML = `
    <thead>
      <tr>
        <th>Тикер</th>
        <th>Компания</th>
        <th>Период</th>
        <th class="num">Активы (${u})</th>
        <th class="num">Капитал (${u})</th>
        <th class="num">Выручка (${u})</th>
        <th class="num">EBITDA (${u})</th>
        <th class="num">Чист. приб. (${u})</th>
        <th class="num">EBITDA %</th>
        <th class="num">ND/EBITDA</th>
        <th class="num">Доля кап. %</th>
      </tr>
    </thead>
    <tbody>
      ${dbRows
        .map(
          (r) => `
          <tr class="clickable ${r.is_target ? "row-highlight" : ""}" onclick="selectTicker('${escapeHtml(r.ticker)}')">
            <td><span class="badge ${r.is_target ? "badge-cyan" : "badge-muted"}">${escapeHtml(r.ticker)}</span></td>
            <td>${escapeHtml(r.company_name)}</td>
            <td>${escapeHtml(r.latest_period || "—")} (${escapeHtml(r.flow_basis || "—")})</td>
            <td class="num">${fmtMoney(r.total_assets_m)}</td>
            <td class="num">${fmtMoney(r.total_equity_m)}</td>
            <td class="num">${fmtMoney(r.revenue_m)}</td>
            <td class="num">${fmtMoney(r.ebitda_m)}</td>
            <td class="num ${(r.net_profit_m ?? 0) < 0 ? "val-neg" : "val-pos"}">${fmtMoney(r.net_profit_m)}</td>
            <td class="num">${fmtPct(r.ebitda_margin_pct)}</td>
            <td class="num">${fmtNum(r.nd_ebitda, 2, "x")}</td>
            <td class="num">${fmtPct(r.equity_ratio_pct)}</td>
          </tr>`
        )
        .join("")}
    </tbody>`;
}

// ============================================================
// TAB 8: RAW SQLITE EXPLORER
// ============================================================

function renderExplorerTab() {
  const exp = STATE.data.explorer;
  const stmtSel = document.getElementById("explorerStmtFilter");
  const perSel = document.getElementById("explorerPeriodFilter");

  const prevStmt = stmtSel.value;
  const prevPer = perSel.value;

  stmtSel.innerHTML = `<option value="">Все формы</option>` +
    (exp.statements || []).map((s) => `<option value="${s}">${STMT_LABELS[s] || s}</option>`).join("");
  perSel.innerHTML = `<option value="">Все периоды</option>` +
    (exp.periods || []).map((p) => `<option value="${p}">${p}</option>`).join("");

  if ((exp.statements || []).includes(prevStmt)) stmtSel.value = prevStmt;
  if ((exp.periods || []).includes(prevPer)) perSel.value = prevPer;

  filterExplorerTable();
}

function filterExplorerTable() {
  const exp = STATE.data?.explorer;
  if (!exp) return;
  const q = (document.getElementById("explorerSearch").value || "").trim().toLowerCase();
  const stmt = document.getElementById("explorerStmtFilter").value;
  const per = document.getElementById("explorerPeriodFilter").value;

  const filtered = (exp.rows || []).filter((r) => {
    if (stmt && r.statement_type !== stmt) return false;
    if (per && r.period_end !== per) return false;
    if (q && !r.metric_name.toLowerCase().includes(q) && !r.raw_label.toLowerCase().includes(q)) return false;
    return true;
  });

  document.getElementById("explorerCountSub").textContent =
    `Показано ${filtered.length} из ${exp.rows.length} строк (единицы: ${unitSuffix()})`;

  const el = document.getElementById("explorerTable");
  el.innerHTML = `
    <thead>
      <tr>
        <th>Период</th>
        <th>Публикация</th>
        <th>Форма</th>
        <th>Метрика</th>
        <th class="num">Значение (${unitSuffix()})</th>
        <th>Оригинальная строка PDF</th>
        <th class="num">Стр.</th>
        <th>Статус</th>
      </tr>
    </thead>
    <tbody>
      ${filtered
        .map((r) => {
          const stBadge =
            r.validation_status === "validated"
              ? "badge-emerald"
              : r.validation_status === "healed"
              ? "badge-cyan"
              : "badge-amber";
          return `
            <tr>
              <td>${escapeHtml(r.period_end)}${r.period_months ? ` (${r.period_months}M)` : ""}</td>
              <td class="num">${escapeHtml(r.publication_date)}</td>
              <td>${escapeHtml(STMT_LABELS[r.statement_type] || r.statement_type)}</td>
              <td><code>${escapeHtml(r.metric_name)}</code></td>
              <td class="num ${(r.value_m ?? 0) < 0 ? "val-neg" : ""}">${fmtMoney(r.value_m)}</td>
              <td class="wrap">${escapeHtml(r.raw_label)}</td>
              <td class="num">${r.page_num || "—"}</td>
              <td><span class="badge ${stBadge}">${escapeHtml(r.validation_status)}</span></td>
            </tr>`;
        })
        .join("")}
    </tbody>`;
}

// ============================================================
// GENERIC TABLE HELPER
// ============================================================

function renderGenericTable(tableId, columns, rows, rowClassFn = null) {
  const el = document.getElementById(tableId);
  if (!el) return;
  const thead = `<thead><tr>${columns
    .map(([, title, kind]) => `<th class="${kind !== "text" ? "num" : ""}">${escapeHtml(title)}</th>`)
    .join("")}</tr></thead>`;

  const tbody = `<tbody>${rows
    .map((r) => {
      const rCls = rowClassFn ? rowClassFn(r) : "";
      const tds = columns
        .map(([key, , kind]) => {
          const v = r[key];
          if (kind === "text") return `<td>${escapeHtml(v ?? "—")}</td>`;
          let txt = "—";
          let cls = "num";
          if (v !== null && v !== undefined) {
            if (kind === "money") {
              txt = fmtMoney(v);
              if (Number(v) < 0) cls += " val-neg";
            } else if (kind === "pct") {
              txt = fmtPct(v);
              if (Number(v) < 0) cls += " val-neg";
            } else if (kind === "signed_pct") {
              txt = `${Number(v) >= 0 ? "+" : ""}${fmtPct(v)}`;
              cls += Number(v) >= 0 ? " val-pos" : " val-neg";
            } else if (kind === "mult") {
              txt = fmtNum(v, 2, "x");
            } else if (kind === "num1") {
              txt = fmtNum(v, 1);
            } else if (kind === "num2") {
              txt = fmtNum(v, 2);
            }
          } else {
            cls += " val-muted";
          }
          return `<td class="${cls}">${escapeHtml(txt)}</td>`;
        })
        .join("");
      return `<tr class="${rCls}">${tds}</tr>`;
    })
    .join("")}</tbody>`;

  el.innerHTML = thead + tbody;
}

// ============================================================
// EVENT WIRING
// ============================================================

document.addEventListener("DOMContentLoaded", () => {
  // Ticker select
  document.getElementById("tickerSelect").addEventListener("change", (e) => {
    selectTicker(e.target.value);
  });

  // Point-in-Time as_of select
  document.getElementById("asOfSelect").addEventListener("change", (e) => {
    selectTicker(STATE.currentTicker, { asOf: e.target.value });
  });

  // Units toggle
  document.querySelectorAll("[data-unit]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.unit = btn.dataset.unit;
      document.querySelectorAll("[data-unit]").forEach((b) => b.classList.toggle("active", b.dataset.unit === STATE.unit));
      renderAll();
    });
  });

  // Refresh MOEX & Export CSV
  document.getElementById("refreshMoexBtn").addEventListener("click", () => {
    if (STATE.currentTicker) selectTicker(STATE.currentTicker, { asOf: STATE.asOf, refreshMoex: true });
  });
  document.getElementById("exportCsvBtn").addEventListener("click", () => {
    if (!STATE.currentTicker) return;
    const qs = STATE.asOf ? `?as_of=${encodeURIComponent(STATE.asOf)}` : "";
    window.location.href = `/api/export/${encodeURIComponent(STATE.currentTicker)}.csv${qs}`;
  });

  // Tab navigation (resize Plotly charts when switching tabs!)
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      STATE.activeTab = target;
      document.querySelectorAll(".nav-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === target));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      // Trigger Plotly resize on newly visible plots
      requestAnimationFrame(() => {
        document.querySelectorAll(`#tab-${target} .js-plotly-plot`).forEach((el) => {
          if (window.Plotly) Plotly.Plots.resize(el);
        });
      });
    });
  });

  // Sensitivity mode toggle
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.sensMode = btn.dataset.mode;
      document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === STATE.sensMode));
      renderValuationTab();
    });
  });

  // Live simulation buttons
  document.getElementById("simRunBtn").addEventListener("click", runLiveSimulation);
  document.getElementById("simResetBtn").addEventListener("click", () => {
    if (STATE.currentTicker) selectTicker(STATE.currentTicker, { asOf: STATE.asOf });
  });

  // Explorer filters
  document.getElementById("explorerSearch").addEventListener("input", filterExplorerTable);
  document.getElementById("explorerStmtFilter").addEventListener("change", filterExplorerTable);
  document.getElementById("explorerPeriodFilter").addEventListener("change", filterExplorerTable);

  loadTickers();
});
