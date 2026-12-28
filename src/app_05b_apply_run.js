  function layerNameAt(i) {
    const L = state.data && state.data.layers[i];
    return L ? L.name : `Schicht ${i}`;
  }

  function updatePlayButton() {
    const btn = $("#playBtn");
    if (!btn) return;
    btn.classList.toggle("is-playing", state.playing);
    btn.setAttribute("aria-label", state.playing ? "Pause" : "Play");
    btn.title = state.playing ? "Pause (Leertaste)" : "Play (Leertaste)";
  }

  function updateTogglesUI() {
    $$("#toggleRow .chip-toggle").forEach((btn) => {
      const on = !!state.toggles[btn.dataset.toggle];
      btn.classList.toggle("is-on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  function setEpsPresetActive(name) {
    $$("#epsPresets button").forEach((b) => b.classList.toggle("is-active", b.dataset.eps === name));
  }

  function syncEpsPresetFromValue() {
    const q = state.data && state.data.geometry ? state.data.geometry.epsQuantiles : null;
    if (!q) return;
    let best = null, bestDiff = 0.012;
    for (const key of Object.keys(q)) {
      const diff = Math.abs(state.epsNorm - Number(q[key]));
      if (diff < bestDiff) {
        bestDiff = diff;
        best = key;
      }
    }
    setEpsPresetActive(best);
  }

  function buildTicks() {
    const wrap = $("#layerTicks");
    wrap.innerHTML = "";
    const S = state.S;
    if (!S) return;
    const labelEvery = S <= 16 ? 1 : 5;
    for (let i = 0; i < S; i++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tick";
      btn.dataset.index = String(i);
      btn.style.left = `${S > 1 ? (i / (S - 1)) * 100 : 50}%`;
      btn.title = layerNameAt(i);
      btn.setAttribute("aria-label", layerNameAt(i));
      const showLabel = i === 0 || i === S - 1 || i % labelEvery === 0;
      if (showLabel) {
        const span = document.createElement("span");
        span.className = "tick-label";
        span.textContent = i === 0 ? "E" : String(i);
        btn.appendChild(span);
      }
      btn.addEventListener("click", () => {
        state.playing = false;
        state.hold = 0;
        state.layerPos = i;
        state.forceGeom = true;
        state.forceBetti = true;
        updatePlayButton();
        updateStageUI(true);
      });
      wrap.appendChild(btn);
    }
  }

  function stageEyebrow(data) {
    const name = data.model && data.model.name ? data.model.name.toUpperCase() : "MODELL";
    if (data.source === "synthetic") {
      return data.preview ? "VORSCHAU · SYNTHETISCHER KONTROLLFALL" : "KONTROLLFALL · SYNTHETISCH";
    }
    return `PRÄPARAT · ${name}`;
  }

  function sourceLine(data) {
    const isNumpy = !!(data.model && data.model.backend && String(data.model.backend).startsWith("numpy"));
    const backend = isNumpy ? " · NumPy-Fallback" : "";
    if (data.source === "synthetic") {
      return data.preview
        ? "Vorschau · synthetischer Kontrollfall · keine Modellgewichte geladen"
        : "Synthetischer Kontrollfall · deterministisch aus Seed und Prompt";
    }
    return `Echtes Sprachmodell · ${data.model.name} · ${data.model.layers} Schichten · ${data.model.hidden}d${backend}`;
  }

  function fillRunFacts(data) {
    const facts = [];
    if (data.preview) facts.push(`<span class="fact-pill">Vorschau</span>`);
    if (data.source === "llm") {
      facts.push(`<span class="fact-pill"><strong>${esc(data.model.params)}</strong> Parameter</span>`);
    }
    facts.push(`<span class="fact-pill"><strong>${state.S}</strong> Ebenen</span>`);
    facts.push(`<span class="fact-pill"><strong>${data.model.hidden}</strong> d</span>`);
    facts.push(`<span class="fact-pill"><strong>${state.T}</strong> Tokens</span>`);
    facts.push(`<span class="fact-pill">${data.elapsedMs} ms</span>`);
    if (data.model.backend && String(data.model.backend).startsWith("numpy")) {
      facts.push(`<span class="fact-pill">${data.model.backend === "numpy-gptneo" ? "NumPy-GPT-Neo" : "NumPy-GPT-2"}</span>`);
    }
    if (data.truncated) facts.push(`<span class="fact-pill warn">auf ${BOOT.maxTokens} Tokens gekürzt</span>`);
    if (data.geometry && data.geometry.fallbackLayers && data.geometry.fallbackLayers.length) {
      facts.push(`<span class="fact-pill warn">${data.geometry.fallbackLayers.length}× PCA-Fallback</span>`);
    }
    $("#runFacts").innerHTML = facts.join("");
  }

  function updateStageUI(force = false) {
    if (!state.data) return;
    const S = state.S;
    if (!S) return;
    const pos = clamp(state.layerPos, 0, S - 1);
    let i = Math.floor(pos);
    if (i >= S - 1) i = S - 1;
    const u = i >= S - 1 ? 0 : clamp(pos - i, 0, 1);
    const nearest = clamp(Math.round(pos), 0, S - 1);
    const a = layerNameAt(i);
    let title = a;
    let readout = a;
    let pct = 0;
    if (i < S - 1 && u >= 0.015) {
      const b = layerNameAt(i + 1);
      title = `${a} → ${b}`;
      readout = `${a} → ${b}`;
      pct = Math.round(u * 100);
    } else if (i === S - 1) {
      title = a;
      readout = a;
      pct = 0;
    }
    const key = `${title}|${pct}|${nearest}|${state.playing}|${S}`;
    if (!force && key === state.lastStageKey) return;
    state.lastStageKey = key;
    setText($("#stageEyebrow"), stageEyebrow(state.data));
    setText($("#stageTitle"), title);
    setText($("#stageSub"), `${S} Ebenen · Morph ${pct} % · Zentrum fixiert`);
    setText($("#layerReadout"), state.playing ? readout : `${readout} · pausiert`);
    setText($("#morphPct"), `${pct} %`);
    const layerSlider = $("#layerSlider");
    const val = S > 1 ? pos / (S - 1) : 0;
    if (Math.abs(parseFloat(layerSlider.value) - val) > 0.0005) layerSlider.value = val.toFixed(4);
    updateRangeFill(layerSlider);
    $$("#layerTicks .tick").forEach((t) => t.classList.toggle("is-active", Number(t.dataset.index) === nearest));
    updateChartMarker();
  }

  function applyRun(data, opts = {}) {
    const keepView = !!opts.keepView;
    state.data = data;
    state.S = data.layers.length;
    state.T = data.tokens.length;
    state.dmax = Math.max(1e-6, Number(data.geometry.dmax) || 1);
    state.layersCoords = data.layers.map((layer) => {
      const arr = new Float32Array(state.T * 3);
      for (let t = 0; t < state.T; t++) {
        const c = layer.coords[t];
        arr[t * 3] = c[0];
        arr[t * 3 + 1] = c[1];
        arr[t * 3 + 2] = c[2];
      }
      return arr;
    });
    state.tokenColors = data.tokens.map((_, i) => tokenColor(state.T <= 1 ? 0.5 : i / (state.T - 1)));
    state.coords = null;
    state.complex = null;
    state.epsNorm = clamp(Number(data.geometry.epsDefaultNorm) || 0.5, 0, 1);
    state.epsBase = state.epsNorm * state.dmax;
    state.epsEff = state.epsBase;
    const epsSlider = $("#epsSlider");
    epsSlider.value = state.epsNorm.toFixed(4);
    updateRangeFill(epsSlider);
    syncEpsPresetFromValue();

    if (!keepView) {
      state.layerPos = 0;
      state.direction = 1;
      state.hold = 0;
      state.playing = !reduceMotion;
      state.hover = -1;
      state.phase = ((Number(data.seed) || 0) % 997) * 0.013 + 0.4;
      const cam = state.camera;
      cam.yaw = 0.62;
      cam.targetYaw = 0.62;
      cam.pitch = -0.12;
      cam.targetPitch = -0.12;
      refreshBaseDist(false);
      cam.targetDist = cam.baseDist;
      cam.dist = cam.baseDist;
      state.tideMix = state.toggles.tide ? 1 : 0;
    } else {
      state.phase = ((Number(data.seed) || 0) % 997) * 0.013 + 0.4;
      refreshBaseDist(true);
    }

    allocateRunBuffers();
    buildLabelsDOM();
    buildTicks();
    updatePlayButton();
    updateTogglesUI();
    fillRunFacts(data);
    setText($("#sourceLine"), sourceLine(data));
    ensurePreferredMetric();
    updateMetricTabs();
    renderMetricChart();
    state.nearest = -1;
    updateMetricReadout(true);
    updateStageUI(true);
    renderNextToken();
    resizeGL();
    state.forceGeom = true;
    state.forceBetti = true;
    state.lastStageKey = "";
  }
