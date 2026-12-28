  function frame(now) {
    if (state.exporting) {
      requestAnimationFrame(frame);
      return;
    }
    const nowMs = performance.now();
    const dt = Math.min(0.05, Math.max(0, (nowMs - state.lastFrame) / 1000));
    state.lastFrame = nowMs;
    state.time += dt;

    const camS = state.camera;
    if (!reduceMotion && !state.dragging && state.time > state.orbitPauseUntil) {
      camS.targetYaw += dt * 0.05;
    }
    const k = 1 - Math.exp(-dt * 8.5);
    camS.yaw += (camS.targetYaw - camS.yaw) * k;
    camS.pitch += (camS.targetPitch - camS.pitch) * k;
    camS.dist += (camS.targetDist - camS.dist) * k;

    const tideTarget = state.toggles.tide ? 1 : 0;
    state.tideMix += (tideTarget - state.tideMix) * Math.min(1, dt * 3.2);

    const breath = state.toggles.breath ? 1 + 0.055 * Math.sin(state.time * 0.82) : 1;
    state.epsEff = clamp(state.epsBase * breath, 0, state.dmax);

    if (state.data && state.playing && state.S > 1) {
      const layersPerSec = state.speed * Math.max(0.85, (state.S - 1) / 12);
      state.layerPos += layersPerSec * dt;
      if (state.layerPos >= state.S - 1) {
        state.layerPos = state.S - 1;
        state.playing = false;
        state.hold = 0;
        updatePlayButton();
        updateStageUI(true);
      }
    }

    if (state.data) {
      const movedLayer = Math.abs(state.layerPos - (state.lastLayerPos == null ? -999 : state.lastLayerPos)) > 1e-5;
      const movedEps = Math.abs(state.epsEff - (state.lastEpsEff == null ? -999 : state.lastEpsEff)) > 1e-6;
      if (!state.coords || state.forceGeom || movedLayer || movedEps) {
        state.coords = interpolateCoords(state.layerPos);
        state.lastLayerPos = state.layerPos;
        state.lastEpsEff = state.epsEff;
        state.forceGeom = false;
        updateStageUI(false);
        rebuildGeometry(nowMs);
      } else {
        updateStageUI(false);
      }
    }

    const cam = cameraMatrices();
    if (state.data) updateOverlay(cam);
    renderFrame(cam);
    requestAnimationFrame(frame);
  }

  function initApp() {
    try {
      initGL();
    } catch (err) {
      console.error(err);
      showToast("WebGL2 konnte nicht gestartet werden: " + (err && err.message ? err.message : err), "error", 30000);
    }
    setAnalyzeBalance();
    populateStaticUI();
    bindCanvasEvents();
    bindUIEvents();
    refreshBaseDist(false);
    state.camera.targetDist = state.camera.baseDist;
    state.camera.dist = state.camera.baseDist;
    state.lastFrame = performance.now();
    requestAnimationFrame(frame);
    const startModel = BOOT.demoMode ? "synthetic" : ($("#modelSelect").value || BOOT.defaults.model);
    runAnalysis({ model: startModel, preview: false });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})();
