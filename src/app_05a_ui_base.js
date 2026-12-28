  const modelById = (id) => (BOOT.models || []).find((m) => m.id === id) || null;
  const reductionById = (id) => (BOOT.reductions || []).find((r) => r.id === id) || null;

  const numpyModelSupported = (m) =>
    !!m && !m.synthetic && (m.id === "gpt2" || m.id === "distilgpt2" || String(m.id).startsWith("roneneldan/TinyStories"));

  function modelOptionText(m) {
    if (m.synthetic) return `${m.label} · ohne Gewichte`;
    let suffix = ` · ${m.params} · ${m.layers}L`;
    if (BOOT.demoMode) suffix += " · Demo";
    else if (BOOT.numpyMode && !numpyModelSupported(m)) suffix += " · braucht PyTorch";
    return `${m.label}${suffix}`;
  }

  function updateModelNote() {
    const m = modelById($("#modelSelect").value);
    if (!m) return;
    let note = m.note;
    if (BOOT.demoMode && !m.synthetic) {
      note = "Demo-Modus: nur der synthetische Kontrollfall ist verfügbar. Starte ohne --demo für echte Modelle.";
    } else if (BOOT.numpyMode && !m.synthetic && !numpyModelSupported(m)) {
      note = "NumPy-Fallback aktiv – dieses Modell braucht PyTorch. Verfügbar sind hier GPT-2, DistilGPT-2 und TinyStories (GPT-Neo).";
    }
    setText($("#modelNote"), note);
  }

  function updateReductionNote() {
    const r = reductionById($("#reductionSelect").value);
    if (r) setText($("#reductionNote"), r.note);
  }

  function populateStaticUI() {
    const ms = $("#modelSelect");
    ms.innerHTML = "";
    for (const m of BOOT.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = modelOptionText(m);
      if ((BOOT.demoMode && !m.synthetic) || (BOOT.numpyMode && !m.synthetic && !numpyModelSupported(m))) {
        opt.disabled = true;
      }
      ms.appendChild(opt);
    }
    const preferredModel = BOOT.demoMode
      ? "synthetic"
      : modelById(BOOT.defaults.model)
        ? BOOT.defaults.model
        : BOOT.models[0].id;
    ms.value = preferredModel;

    const rs = $("#reductionSelect");
    rs.innerHTML = "";
    for (const r of BOOT.reductions) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = r.label;
      rs.appendChild(opt);
    }
    rs.value = reductionById(BOOT.defaults.reduction) ? BOOT.defaults.reduction : BOOT.reductions[0].id;

    $("#promptInput").value = BOOT.defaults.prompt;
    $("#seedInput").value = BOOT.defaults.seed;

    const chips = $("#promptChips");
    chips.innerHTML = "";
    for (const prompt of BOOT.chips || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-chip";
      const words = prompt.replace(/[.,;:!?]$/, "").split(" ");
      btn.textContent = words.slice(0, 4).join(" ") + (words.length > 4 ? " …" : "");
      btn.title = prompt;
      btn.addEventListener("click", () => {
        $("#promptInput").value = prompt;
        maybeAutoRunSynthetic();
      });
      chips.appendChild(btn);
    }

    renderCitations();
    setupMetricTabs();
    updateModelNote();
    updateReductionNote();
    $$("#toggleRow .chip-toggle").forEach((btn) => {
      const on = !!state.toggles[btn.dataset.toggle];
      btn.classList.toggle("is-on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  function clearLoaderTimers() {
    if (state.loaderTimer) {
      clearInterval(state.loaderTimer);
      state.loaderTimer = null;
    }
    if (state.loaderHideTimer) {
      clearTimeout(state.loaderHideTimer);
      state.loaderHideTimer = null;
    }
  }

  function updateLoaderProgress(p) {
    if (!p) return;
    const loader = $("#loader");
    if (typeof p.progress === "number" && Number.isFinite(p.progress)) {
      loader.style.setProperty("--loader-p", `${clamp(p.progress, 0, 1) * 100}%`);
    }
    if (p.message) setText($("#loaderMsg"), p.message);
    if (p.detail) setText($("#loaderNote"), p.detail);
  }

  function showLoader(opts = {}) {
    clearLoaderTimers();
    const loader = $("#loader");
    loader.hidden = false;
    loader.classList.remove("is-leaving");
    loader.classList.add("is-determinate");
    loader.style.setProperty("--loader-p", "4%");
    setText($("#loaderEyebrow"), opts.eyebrow || "MANTA · webt");
    setText($("#loaderTitle"), opts.title || "Geometrie wird gewoben");
    setText($("#loaderMsg"), opts.initialMessage || "Anfrage wird gesendet …");
    setText($("#loaderNote"), opts.note || "");
  }

  function hideLoader() {
    clearLoaderTimers();
    const loader = $("#loader");
    loader.classList.add("is-leaving");
    state.loaderHideTimer = setTimeout(() => {
      loader.hidden = true;
      loader.classList.remove("is-leaving");
      state.loaderHideTimer = null;
    }, 420);
  }

  function showToast(message, type = "error", timeout = 12000) {
    const toast = $("#toast");
    toast.textContent = message;
    toast.classList.toggle("is-info", type === "info");
    toast.classList.add("is-visible");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      toast.classList.remove("is-visible");
      state.toastTimer = null;
    }, timeout);
  }

  function setAnalyzeBalance() {
    const btn = $("#analyzeBtn");
    const busy = state.loading || state.reprojecting;
    btn.disabled = busy;
    btn.classList.toggle("is-loading", state.loading);
    setText($(".analyze-label", btn), state.loading ? "Geometrie entsteht …" : "Geometrie analysieren");
  }
