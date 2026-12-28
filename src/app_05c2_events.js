  function togglePlay() {
    if (!state.data) return;
    if (!state.playing && state.layerPos >= state.S - 1 - 1e-4) {
      state.layerPos = 0;
      state.direction = 1;
      state.forceGeom = true;
      state.forceBetti = true;
      state.playing = true;
    } else {
      state.playing = !state.playing;
    }
    state.hold = 0;
    updatePlayButton();
    updateStageUI(true);
  }

  function stepLayer(delta) {
    if (!state.data) return;
    state.playing = false;
    const target = clamp(Math.round(state.layerPos) + delta, 0, state.S - 1);
    state.layerPos = target;
    state.hold = 0;
    state.forceBetti = true;
    updatePlayButton();
    updateStageUI(true);
  }

  function resetCamera() {
    const cam = state.camera;
    cam.targetYaw = 0.62;
    cam.targetPitch = -0.12;
    cam.targetDist = cam.baseDist;
    state.orbitPauseUntil = state.time + 2.5;
  }

  function closePanels() {
    $$(".panel").forEach((p) => p.classList.remove("is-open"));
    $$(".drawer-btn").forEach((b) => {
      b.classList.remove("is-active");
      b.setAttribute("aria-expanded", "false");
    });
  }

  function togglePanel(panelId, buttonId) {
    const panel = document.getElementById(panelId);
    const btn = document.getElementById(buttonId);
    if (!panel || !btn) return;
    const willOpen = !panel.classList.contains("is-open");
    closePanels();
    if (willOpen) {
      panel.classList.add("is-open");
      btn.classList.add("is-active");
      btn.setAttribute("aria-expanded", "true");
    }
  }

  function setEpsFromPreset(name) {
    if (!state.data) return;
    const q = state.data.geometry.epsQuantiles || {};
    if (q[name] == null) return;
    state.epsNorm = clamp(Number(q[name]), 0, 1);
    state.epsBase = state.epsNorm * state.dmax;
    const slider = $("#epsSlider");
    slider.value = state.epsNorm.toFixed(4);
    updateRangeFill(slider);
    setEpsPresetActive(name);
    state.forceGeom = true;
    state.forceBetti = true;
  }

  function bindCanvasEvents() {
    canvas.addEventListener("pointerdown", (e) => {
      if (window.innerWidth <= 1180) closePanels();
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch (err) {
        void err;
      }
      state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      state.orbitPauseUntil = state.time + 3.5;
      state.mouse.x = e.clientX;
      state.mouse.y = e.clientY;
      state.mouse.inside = true;
      if (state.pointers.size === 1) {
        state.dragging = true;
        state.dragMoved = 0;
        state.lastX = e.clientX;
        state.lastY = e.clientY;
        canvas.classList.add("is-dragging");
        canvas.classList.remove("is-hovering");
      } else if (state.pointers.size === 2) {
        const pts = Array.from(state.pointers.values());
        state.pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        state.dragging = false;
        canvas.classList.remove("is-dragging");
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      state.mouse.x = e.clientX;
      state.mouse.y = e.clientY;
      state.mouse.inside = true;
      if (state.pointers.has(e.pointerId)) {
        state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      if (state.pointers.size >= 2) {
        const pts = Array.from(state.pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (state.pinchDist > 0) {
          const delta = dist - state.pinchDist;
          const cam = state.camera;
          cam.targetDist = clamp(cam.targetDist * Math.exp(-delta * 0.006), cam.baseDist * 0.36, cam.baseDist * 2.6);
          state.orbitPauseUntil = state.time + 2.0;
        }
        state.pinchDist = dist;
        return;
      }
      if (state.dragging) {
        const dx = e.clientX - state.lastX;
        const dy = e.clientY - state.lastY;
        state.lastX = e.clientX;
        state.lastY = e.clientY;
        state.dragMoved += Math.abs(dx) + Math.abs(dy);
        const cam = state.camera;
        cam.targetYaw -= dx * 0.0052;
        cam.targetPitch = clamp(cam.targetPitch + dy * 0.0045, -1.25, 1.25);
        state.orbitPauseUntil = state.time + 3.0;
      }
    });

    const endPointer = (e) => {
      state.pointers.delete(e.pointerId);
      if (state.pointers.size === 0) {
        state.dragging = false;
        state.pinchDist = 0;
        canvas.classList.remove("is-dragging");
        state.orbitPauseUntil = state.time + 2.2;
      } else if (state.pointers.size === 1) {
        const remaining = Array.from(state.pointers.values())[0];
        state.lastX = remaining.x;
        state.lastY = remaining.y;
        state.dragging = true;
        state.pinchDist = 0;
        canvas.classList.add("is-dragging");
      }
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener("pointerleave", () => {
      if (!state.dragging) state.mouse.inside = false;
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (!state.data) return;
        const cam = state.camera;
        cam.targetDist = clamp(
          cam.targetDist * Math.exp(e.deltaY * 0.00105),
          cam.baseDist * 0.36,
          cam.baseDist * 2.6
        );
        state.orbitPauseUntil = state.time + 1.6;
      },
      { passive: false }
    );
    canvas.addEventListener("dblclick", (e) => {
      e.preventDefault();
      resetCamera();
    });
  }

  function bindUIEvents() {
    $("#analyzeBtn").addEventListener("click", () => runAnalysis({ preview: false }));
    $("#rollBtn").addEventListener("click", handleRoll);
    $("#promptFromSeed").addEventListener("click", handlePromptFromSeed);
    $("#modelSelect").addEventListener("change", () => {
      updateModelNote();
      if ($("#modelSelect").value === "synthetic") runAnalysis({ preview: false });
    });
    $("#reductionSelect").addEventListener("change", handleReductionChange);
    $("#seedInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        runAnalysis({ preview: false });
      }
    });
    $("#promptInput").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        runAnalysis({ preview: false });
      }
    });
    $("#playBtn").addEventListener("click", togglePlay);
    $("#exportBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleExportMenu();
    });
    $("#exportVideoBtn").addEventListener("click", () => {
      closeExportMenu();
      exportVideo();
    });
    $("#exportGifBtn").addEventListener("click", () => {
      closeExportMenu();
      exportGif();
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#exportMenu") && !e.target.closest("#exportBtn")) closeExportMenu();
    });
    const speeds = [0.5, 1, 2];
    $("#speedBtn").addEventListener("click", () => {
      const idx = speeds.indexOf(state.speed);
      state.speed = speeds[(idx + 1) % speeds.length];
      setText($("#speedBtn"), `${String(state.speed).replace(".", ",")}×`);
    });
    $("#layerSlider").addEventListener("input", (e) => {
      if (!state.data) return;
      state.playing = false;
      state.hold = 0;
      state.layerPos = clamp(parseFloat(e.target.value), 0, 1) * (state.S - 1);
      state.forceGeom = true;
      state.forceBetti = true;
      updatePlayButton();
      updateStageUI(true);
    });
    $("#epsSlider").addEventListener("input", (e) => {
      if (!state.data) return;
      state.epsNorm = clamp(parseFloat(e.target.value), 0, 1);
      state.epsBase = state.epsNorm * state.dmax;
      updateRangeFill(e.target);
      syncEpsPresetFromValue();
      state.forceGeom = true;
      state.forceBetti = true;
    });
    $("#epsPresets").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-eps]");
      if (btn) setEpsFromPreset(btn.dataset.eps);
    });
    $("#toggleRow").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-toggle]");
      if (!btn) return;
      const key = btn.dataset.toggle;
      state.toggles[key] = !state.toggles[key];
      updateTogglesUI();
      if (key === "breath") {
        state.forceGeom = true;
        state.forceBetti = true;
        updateCountsUI();
      }
    });
    $("#toast").addEventListener("click", () => {
      $("#toast").classList.remove("is-visible");
    });
    $("#toggleLeft").addEventListener("click", () => togglePanel("leftPanel", "toggleLeft"));
    $("#toggleRight").addEventListener("click", () => togglePanel("rightPanel", "toggleRight"));
    $$("[data-close-panel]").forEach((btn) => btn.addEventListener("click", closePanels));

    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName ? e.target.tagName : "").toLowerCase();
      const typing = tag === "textarea" || tag === "input" || tag === "select" || (e.target && e.target.isContentEditable);
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        runAnalysis({ preview: false });
        return;
      }
      if (typing) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepLayer(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepLayer(-1);
      } else if (e.key.toLowerCase() === "r") {
        handleRoll();
      } else if (e.key.toLowerCase() === "g") {
        toggleExportMenu();
      } else if (e.key === "0") {
        resetCamera();
      } else if (e.key === "Escape") {
        closeExportMenu();
        closePanels();
      }
    });

    let resizeRaf = 0;
    window.addEventListener("resize", () => {
      if (resizeRaf) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        resizeGL();
        refreshBaseDist(true);
        renderMetricChart();
        updateStageUI(true);
        ["#epsSlider", "#layerSlider"].forEach((sel) => updateRangeFill($(sel)));
      });
    });
  }
