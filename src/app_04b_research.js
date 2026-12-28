  function metricValues(def) {
    if (!state.data) return null;
    const arr = state.data.research[def.source];
    if (!Array.isArray(arr)) return null;
    return arr.map((v) => (v == null ? null : Number(v)));
  }

  function metricAvailable(def) {
    const vals = metricValues(def);
    return !!vals && vals.some((v) => v != null && Number.isFinite(v));
  }

  function setupMetricTabs() {
    const wrap = $("#metricTabs");
    wrap.innerHTML = "";
    for (const def of METRICS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "metric-tab";
      btn.dataset.metric = def.key;
      btn.setAttribute("role", "tab");
      btn.textContent = def.label;
      btn.addEventListener("click", () => selectMetric(def.key));
      wrap.appendChild(btn);
    }
    const wrapChart = $("#chartWrap");
    if (!$("#chartEmpty")) {
      const empty = document.createElement("div");
      empty.id = "chartEmpty";
      empty.className = "chart-empty";
      empty.hidden = true;
      empty.textContent = "Für diesen Lauf nicht verfügbar.";
      wrapChart.appendChild(empty);
    }
  }

  function updateMetricTabs() {
    $$(".metric-tab").forEach((btn) => {
      const def = METRIC_BY_KEY[btn.dataset.metric];
      const avail = metricAvailable(def);
      btn.disabled = !avail;
      btn.classList.toggle("is-active", btn.dataset.metric === state.metric);
      btn.setAttribute("aria-selected", btn.dataset.metric === state.metric ? "true" : "false");
      btn.title = avail ? def.title : `${def.title} · für diesen Lauf nicht verfügbar`;
    });
  }

  function ensurePreferredMetric() {
    if (!state.data) return;
    const avail = METRICS.filter((d) => metricAvailable(d));
    if (!avail.length) {
      state.metric = "intrinsic";
      return;
    }
    if (!avail.some((d) => d.key === state.metric)) state.metric = avail[0].key;
  }

  function selectMetric(key, force = false) {
    const def = METRIC_BY_KEY[key];
    if (!def) return;
    if (!metricAvailable(def)) return;
    if (!force && state.metric === key && state.chart) return;
    state.metric = key;
    updateMetricTabs();
    renderMetricChart();
    updateMetricReadout(true);
  }

  function renderMetricChart() {
    const svg = $("#metricChart");
    const empty = $("#chartEmpty");
    const wrap = $("#chartWrap");
    const def = METRIC_BY_KEY[state.metric] || METRICS[0];
    const vals = metricValues(def);
    if (!vals || !vals.some((v) => v != null && Number.isFinite(v))) {
      svg.hidden = true;
      if (empty) empty.hidden = false;
      state.chart = null;
      return;
    }
    svg.hidden = false;
    if (empty) empty.hidden = true;
    wrap.style.color = def.color;
    const S = vals.length;
    const W = Math.max(250, Math.round(wrap.clientWidth || 326));
    const H = 122;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("preserveAspectRatio", "none");
    const padL = 34, padR = 10, padT = 12, padB = 22;
    const x = (i) => padL + (S <= 1 ? 0.5 : i / (S - 1)) * (W - padL - padR);
    const finite = vals.filter((v) => v != null && Number.isFinite(v));
    let vmin = Math.min(...finite), vmax = Math.max(...finite);
    if (!Number.isFinite(vmin) || !Number.isFinite(vmax)) {
      vmin = 0;
      vmax = 1;
    }
    if (Math.abs(vmax - vmin) < 1e-9) {
      const pad = Math.max(0.25, Math.abs(vmax) * 0.12);
      vmin -= pad;
      vmax += pad;
    } else {
      const pad = (vmax - vmin) * 0.16;
      vmin -= pad;
      vmax += pad;
    }
    const y = (v) => padT + (1 - (v - vmin) / (vmax - vmin)) * (H - padT - padB);

    let linePath = "";
    let open = false;
    let segments = [];
    let currentSeg = [];
    const dots = [];
    for (let i = 0; i < S; i++) {
      const v = vals[i];
      if (v == null || !Number.isFinite(v)) {
        open = false;
        if (currentSeg.length > 1) segments.push(currentSeg);
        currentSeg = [];
        continue;
      }
      const px = x(i), py = y(v);
      linePath += `${open ? "L" : "M"}${px.toFixed(2)} ${py.toFixed(2)} `;
      open = true;
      currentSeg.push([px, py]);
      dots.push([i, px, py]);
    }
    if (currentSeg.length > 1) segments.push(currentSeg);

    let areas = "";
    const base = H - padB;
    for (const seg of segments) {
      const pts = [
        `${seg[0][0].toFixed(2)} ${base.toFixed(2)}`,
        ...seg.map((p) => `${p[0].toFixed(2)} ${p[1].toFixed(2)}`),
        `${seg[seg.length - 1][0].toFixed(2)} ${base.toFixed(2)}`,
      ];
      areas += `<polygon class="chart-area" points="${pts.join(" ")}"/>`;
    }

    const gridLines = [vmax, (vmin + vmax) / 2, vmin]
      .map((v) => `<line x1="${padL}" y1="${y(v).toFixed(2)}" x2="${W - padR}" y2="${y(v).toFixed(2)}"/>`)
      .join("");
    const yLabels = [
      `<text x="${padL - 6}" y="${(y(vmax) + 3).toFixed(2)}" text-anchor="end">${fmt(vmax, def.decimals)}</text>`,
      `<text x="${padL - 6}" y="${(y(vmin) + 3).toFixed(2)}" text-anchor="end">${fmt(vmin, def.decimals)}</text>`,
    ].join("");
    const mid = Math.floor((S - 1) / 2);
    const xLabels = [
      `<text x="${x(0).toFixed(2)}" y="${H - 5}" text-anchor="start">E</text>`,
      S > 2 ? `<text x="${x(mid).toFixed(2)}" y="${H - 5}" text-anchor="middle">${mid}</text>` : "",
      S > 1 ? `<text x="${x(S - 1).toFixed(2)}" y="${H - 5}" text-anchor="end">${S - 1}</text>` : "",
    ].join("");
    const dotHtml = dots
      .map(([i, px, py]) => `<circle class="chart-dot" data-i="${i}" cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="2.2"/>`)
      .join("");

    svg.innerHTML = `
      <defs>
        <linearGradient id="chartFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="${def.color}" stop-opacity="0.32"/>
          <stop offset="1" stop-color="${def.color}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <g class="chart-grid">${gridLines}</g>
      <g class="chart-area-group">${areas}</g>
      <path class="chart-line" d="${linePath.trim()}"/>
      <g class="chart-dots">${dotHtml}</g>
      <g class="chart-marker" id="chartMarker">
        <line class="chart-marker-line" x1="0" y1="${padT}" x2="0" y2="${base}"/>
        <circle class="chart-marker-dot" cx="0" cy="${base}" r="4"/>
      </g>
      <g class="chart-axis">${yLabels}${xLabels}</g>
    `;
    const marker = svg.querySelector("#chartMarker");
    state.chart = {
      def,
      vals,
      S,
      W,
      H,
      x,
      y,
      marker,
      markerLine: marker ? marker.querySelector("line") : null,
      markerDot: marker ? marker.querySelector("circle") : null,
      dots: Array.from(svg.querySelectorAll(".chart-dot")),
    };
    updateChartMarker(true);
  }

  function updateChartMarker(forceReadout = false) {
    const chart = state.chart;
    if (!chart || !state.data) return;
    const pos = clamp(state.layerPos, 0, chart.S - 1);
    const i0 = Math.floor(pos);
    const i1 = Math.min(chart.S - 1, i0 + 1);
    const u = pos - i0;
    let v0 = chart.vals[i0], v1 = chart.vals[i1];
    if (v0 == null || !Number.isFinite(v0)) v0 = v1;
    if (v1 == null || !Number.isFinite(v1)) v1 = v0;
    const px = chart.x(pos);
    const py = v0 == null ? chart.H - 22 : chart.y(lerp(v0, v1, u));
    if (chart.markerLine) {
      chart.markerLine.setAttribute("x1", px.toFixed(2));
      chart.markerLine.setAttribute("x2", px.toFixed(2));
    }
    if (chart.markerDot) {
      chart.markerDot.setAttribute("cx", px.toFixed(2));
      chart.markerDot.setAttribute("cy", py.toFixed(2));
    }
    const nearest = Math.round(pos);
    for (const dot of chart.dots) {
      dot.classList.toggle("is-current", Number(dot.dataset.i) === nearest);
    }
    if (forceReadout || nearest !== state.nearest) {
      state.nearest = nearest;
      updateMetricReadout();
      renderBarcode(nearest);
    }
  }

  function updateMetricReadout(force = false) {
    const def = METRIC_BY_KEY[state.metric] || METRICS[0];
    const vals = metricValues(def);
    const valueEl = $("#metricValue");
    const unitEl = $("#metricUnit");
    const subEl = $("#metricSub");
    const noteEl = $("#metricNote");
    if (!state.data || !vals) {
      setText(valueEl, "–");
      setText(unitEl, "");
      setText(subEl, "kein Lauf");
      setText(noteEl, def.note);
      return;
    }
    const nearest = clamp(Math.round(state.layerPos), 0, vals.length - 1);
    const v = vals[nearest];
    setText(valueEl, v == null || !Number.isFinite(v) ? "–" : fmt(v, def.decimals));
    setText(unitEl, def.unit);
    const layerName = state.data.layers[nearest] ? state.data.layers[nearest].name : `Schicht ${nearest}`;
    setText(subEl, `${layerName} · ${def.sub}`);
    if (force || noteEl.dataset.key !== def.key) {
      noteEl.dataset.key = def.key;
      setText(noteEl, def.note);
    }
  }

  function renderBarcode(nearest) {
    const wrap = $("#barcodeWrap");
    const box = $("#barcode");
    const label = wrap ? wrap.querySelector(".barcode-label") : null;
    if (!state.data || !state.data.research || !Array.isArray(state.data.research.h1_bars)) {
      if (wrap) wrap.hidden = true;
      return;
    }
    const show = state.metric === "h1";
    if (wrap) wrap.hidden = !show;
    if (!show || !box) return;
    const raw = state.data.research.h1_bars[nearest] || [];
    const dmax = state.dmax || 1;
    const minLen = dmax * 0.002;
    let bars = raw
      .map(([b, d]) => ({ b: Number(b), d: Number(d), len: Number(d) - Number(b) }))
      .filter((x) => Number.isFinite(x.b) && Number.isFinite(x.d) && x.len > minLen);
    const total = bars.length;
    bars.sort((a, b) => b.len - a.len);
    bars = bars.slice(0, 90);
    bars.sort((a, b) => a.b - b.b);
    const lanes = [];
    for (const bar of bars) {
      let lane = lanes.findIndex((end) => bar.b >= end - 1e-7);
      if (lane < 0) {
        lane = lanes.length;
        lanes.push(0);
      }
      lanes[lane] = bar.d;
      bar.lane = lane;
    }
    const laneCount = Math.max(1, lanes.length);
    const laneH = Math.min(5, 30 / laneCount);
    const barH = Math.max(1.2, laneH - 1.2);
    if (!bars.length) {
      box.innerHTML = `<div class="micro-copy" style="padding-top:4px">Keine endlichen H₁-Bars in dieser Schicht.</div>`;
    } else {
      box.innerHTML = bars
        .map((bar) => {
          const left = clamp((bar.b / dmax) * 100, 0, 100);
          const width = clamp((bar.len / dmax) * 100, 0.6, 100 - left);
          const top = bar.lane * laneH;
          return `<div class="barcode-bar" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;top:${top.toFixed(2)}px;height:${barH.toFixed(2)}px"></div>`;
        })
        .join("");
    }
    if (label) {
      const suffix = total > 90 ? ` · 90 längste von ${total}` : ` · ${total} Balken`;
      label.textContent = `H₁-Barcode · aktuelle Schicht · volle Filtration${suffix}`;
    }
  }

  function renderNextToken() {
    const body = $("#nextTokenBody");
    const meta = $("#nextMeta");
    if (!body) return;
    const nt = state.data ? state.data.nextToken : null;
    if (!nt || !Array.isArray(nt.top)) {
      setText(meta, state.data && state.data.source === "synthetic" ? "Kontrollfall" : "Logits · letzte Schicht");
      body.innerHTML = `<div class="notice">${
        state.data && state.data.source === "synthetic"
          ? "Der synthetische Kontrollfall hat kein Sprachmodell und damit keine Tokenverteilung. Wähle ein echtes Modell für den Nächste-Token-Readout."
          : "Für dieses Modell konnte keine Tokenverteilung gelesen werden."
      }</div>`;
      return;
    }
    setText(meta, "Logits · letzte Schicht");
    const top1 = Math.max(1e-6, Number(nt.top[0].p) || 1e-6);
    const rows = nt.top
      .map((item) => {
        const pct = (Number(item.p) * 100).toFixed(2).replace(".", ",");
        const rel = clamp((Number(item.p) / top1) * 100, 2, 100);
        return `<div class="token-bar-row">
          <span class="token-bar-name" title="${esc(item.token)}">${esc(item.token)}</span>
          <div class="token-bar-track"><span class="token-bar-fill" data-w="${rel.toFixed(1)}"></span></div>
          <span class="token-bar-pct">${pct} %</span>
        </div>`;
      })
      .join("");
    body.innerHTML = `<div class="entropy-pill"><span>Entropie</span><strong>${fmt(nt.entropy, 2)} nats</strong></div><div class="token-bars">${rows}</div>`;
    requestAnimationFrame(() => {
      $$(".token-bar-fill", body).forEach((el) => {
        el.style.width = `${el.dataset.w}%`;
      });
    });
  }

  function renderCitations() {
    const list = $("#litList");
    if (!list) return;
    list.innerHTML = (BOOT.citations || [])
      .map(
        (c) => `<a class="lit-card" href="${esc(c.url)}" target="_blank" rel="noopener noreferrer">
          <div class="lit-meta"><span class="lit-tag">${esc(c.tag)}</span><span>${esc(c.authors)} · ${esc(c.year)}</span></div>
          <div class="lit-title">${esc(c.title)}</div>
          <div class="lit-finding">${esc(c.finding)}</div>
        </a>`
      )
      .join("");
  }
