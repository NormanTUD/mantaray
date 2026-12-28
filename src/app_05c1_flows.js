  function getForm() {
    let seed = parseInt($("#seedInput").value, 10);
    if (!Number.isFinite(seed)) seed = Number(BOOT.defaults.seed) || 42;
    seed = ((seed % 2147483647) + 2147483647) % 2147483647;
    let prompt = normalizePrompt($("#promptInput").value);
    if (!prompt) {
      prompt = BOOT.prompts[seed % BOOT.prompts.length];
      $("#promptInput").value = prompt;
    }
    return {
      model: $("#modelSelect").value,
      prompt,
      seed,
      reduction: $("#reductionSelect").value,
    };
  }

  function formMatchesRun(ignoreReduction = false) {
    if (!state.data || state.data.source !== "llm" || state.data.preview) return false;
    const form = {
      model: $("#modelSelect").value,
      prompt: normalizePrompt($("#promptInput").value) || BOOT.prompts[Number($("#seedInput").value) % BOOT.prompts.length],
      seed: parseInt($("#seedInput").value, 10),
      reduction: $("#reductionSelect").value,
    };
    if (!Number.isFinite(form.seed)) form.seed = Number(BOOT.defaults.seed) || 42;
    return (
      state.data.model.id === form.model &&
      state.data.prompt === form.prompt &&
      Number(state.data.seed) === form.seed &&
      (ignoreReduction || state.data.reduction === form.reduction)
    );
  }

  function loaderCopyFor(modelId, preview) {
    const m = modelById(modelId);
    if (modelId === "synthetic") {
      return {
        eyebrow: "MANTA · Kontrollfall",
        title: preview ? "Vorschau wird gewoben" : "Kontrollfall wird gewoben",
        initialMessage: "Erzeuge synthetische Embeddings aus Seed und Prompt …",
        note: "Synthetisch · deterministisch aus Seed + Prompt · kein Download",
      };
    }
    const cached = !!(state.data && state.data.source === "llm" && state.data.model.id === modelId);
    const label = m ? m.label : modelId;
    const params = m ? m.params : "?";
    return {
      eyebrow: "MANTA · Modelllauf",
      title: "Geometrie wird gewoben",
      initialMessage: cached
        ? "Tokenisiere den Satz und starte den Forward-Pass …"
        : "Lade Tokenizer und Modellgewichte – der erste Lauf kann etwas dauern …",
      note: cached
        ? "Modell ist bereits im Speicher – Forward-Pass, Projektion und Topologie laufen jetzt."
        : `Erster Lauf lädt ${label} (${params} Parameter) von Hugging Face – danach bleibt das Modell im Speicher.`,
    };
  }

  async function readJsonResponse(res) {
    let data = null;
    try {
      data = await res.json();
    } catch (err) {
      throw new Error(`Server antwortete ohne gültiges JSON (HTTP ${res.status}).`);
    }
    if (!res.ok) throw new Error((data && data.error) || `Anfrage fehlgeschlagen (HTTP ${res.status}).`);
    return data;
  }

  async function runAnalysis(opts = {}) {
    if (state.loading) return false;
    const form = getForm();
    const modelId = opts.model || form.model;
    const preview = !!opts.preview;
    const prompt = opts.prompt || form.prompt;
    const seed = opts.seed != null ? opts.seed : form.seed;
    const reduction = opts.reduction || form.reduction;
    state.loading = true;
    setAnalyzeBalance();
    showLoader(loaderCopyFor(modelId, preview));
    const clientId = "c" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
    const pollTimer = setInterval(async () => {
      try {
        const pres = await fetch(`/api/progress?clientId=${encodeURIComponent(clientId)}`, { cache: "no-store" });
        if (!pres.ok) return;
        const progress = await pres.json();
        if (progress && progress.clientId === clientId) updateLoaderProgress(progress);
      } catch (err) {
        void err;
      }
    }, 220);
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: modelId, prompt, seed, reduction, preview, clientId }),
      });
      const data = await readJsonResponse(res);
      applyRun(data, { keepView: false });
      hideLoader();
      state.previewLoaded = true;
      return true;
    } catch (err) {
      hideLoader();
      showToast(err && err.message ? err.message : String(err), "error");
      return false;
    } finally {
      clearInterval(pollTimer);
      state.loading = false;
      setAnalyzeBalance();
    }
  }

  async function reproject(newReduction, trigger) {
    if (!state.data || state.reprojecting || state.loading) return false;
    if (state.data.source !== "llm" || !formMatchesRun(true)) return false;
    state.reprojecting = true;
    setAnalyzeBalance();
    const runId = state.data.runId;
    const seed = getForm().seed;
    try {
      const res = await fetch("/api/reproject", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ runId, reduction: newReduction, seed }),
      });
      const data = await readJsonResponse(res);
      applyRun(data, { keepView: true });
      return true;
    } catch (err) {
      const current = state.data ? state.data.reduction : BOOT.defaults.reduction;
      $("#reductionSelect").value = current;
      updateReductionNote();
      showToast((err && err.message ? err.message : String(err)) + " Die Projektion bleibt unverändert.", "error");
      return false;
    } finally {
      state.reprojecting = false;
      setAnalyzeBalance();
      void trigger;
    }
  }

  function maybeAutoRunSynthetic() {
    if ($("#modelSelect").value === "synthetic") return runAnalysis({ preview: false });
    return Promise.resolve(false);
  }

  function handleRoll() {
    const s = Math.floor(Math.random() * 1000000);
    $("#seedInput").value = String(s);
    $("#promptInput").value = BOOT.prompts[s % BOOT.prompts.length];
    if ($("#modelSelect").value === "synthetic") runAnalysis({ preview: false });
  }

  function handlePromptFromSeed() {
    let seed = parseInt($("#seedInput").value, 10);
    if (!Number.isFinite(seed)) seed = Number(BOOT.defaults.seed) || 42;
    seed = ((seed % 2147483647) + 2147483647) % 2147483647;
    $("#seedInput").value = String(seed);
    $("#promptInput").value = BOOT.prompts[seed % BOOT.prompts.length];
    if ($("#modelSelect").value === "synthetic") {
      runAnalysis({ preview: false });
    } else {
      showToast("Prompt aus Seed gesetzt – Analyse startet mit Klick auf „Geometrie analysieren“.", "info", 4500);
    }
  }

  function handleReductionChange() {
    updateReductionNote();
    if ($("#modelSelect").value === "synthetic") {
      runAnalysis({ preview: false });
      return;
    }
    if (state.data && state.data.source === "llm" && formMatchesRun(true)) {
      reproject($("#reductionSelect").value);
    }
  }
