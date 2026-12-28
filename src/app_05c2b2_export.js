  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 20000);
  }

  async function exportGif() {
    if (state.exporting || state.loading || state.reprojecting) return false;
    if (!state.data || !state.gl) {
      showToast("Kein Manifold-View vorhanden, der exportiert werden könnte.", "error");
      return false;
    }
    if (typeof GIFLib === "undefined") {
      showToast("GIF-Encoder ist nicht geladen.", "error");
      return false;
    }
    const gl = state.gl;
    state.exporting = true;
    const exportBtn = $("#exportBtn");
    if (exportBtn) exportBtn.disabled = true;
    const snap = captureExportSnapshot();
    state.playing = false;
    state.mouse.inside = false;
    state.hover = -1;
    state.direction = 1;

    const plan = exportFramePlan();
    const { ctx, EW, EH } = prepareExportSurface(960);
    showLoader({
      eyebrow: "MANTA · GIF-Export",
      title: "Der Flug wird gewebt",
      initialMessage: "Baue Farbpalette aus mehreren Schichten …",
      note: `GIF · ${EW}×${EH} · ${plan.total} Frames · 20 fps · 256 Farben · Labels ${state.toggles.labels ? "an" : "aus"}`,
    });
    updateLoaderProgress({ stage: "gif", message: "Baue Farbpalette aus mehreren Schichten …", progress: 0.02 });

    const baseCam = exportBaseCamera();
    const baseTime = state.time;
    let gif = null;
    let palette = null;
    let framesEncoded = 0;
    let bytes = null;
    let error = null;
    try {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      const sampleFrames = 4;
      const perFrameSamples = Math.floor((EW * EH) / 8);
      const samples = new Uint8Array(perFrameSamples * sampleFrames * 4);
      let sampleOffset = 0;
      for (let si = 0; si < sampleFrames; si++) {
        const f = si / (sampleFrames - 1);
        const ep = sstep(0, 1, f);
        const layerPos = (state.S - 1) * ep;
        const timeSec = baseTime + f * (plan.move / plan.fps);
        const cam = applyExportFrame(layerPos, timeSec, baseCam, ep);
        renderFrame(cam);
        gl.finish();
        drawExportCanvas(ctx, EW, EH, layerPos, cam);
        const rgba = ctx.getImageData(0, 0, EW, EH).data;
        for (let pi = 0; pi < EW * EH && sampleOffset < samples.length - 3; pi += 8) {
          const o = pi * 4;
          samples[sampleOffset++] = rgba[o];
          samples[sampleOffset++] = rgba[o + 1];
          samples[sampleOffset++] = rgba[o + 2];
          samples[sampleOffset++] = rgba[o + 3];
        }
        updateLoaderProgress({
          stage: "gif",
          message: `Baue Farbpalette aus Schicht ${si + 1} / ${sampleFrames} …`,
          progress: 0.02 + (0.12 * (si + 1)) / sampleFrames,
        });
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      palette = GIFLib.quantize(samples.subarray(0, sampleOffset), 236, { format: "rgb565" });
      for (const c of GIF_ANCHORS) {
        if (palette.length >= 256) break;
        if (!palette.some((p) => p[0] === c[0] && p[1] === c[1] && p[2] === c[2])) palette.push(c.slice());
      }
      gif = GIFLib.GIFEncoder();

      for (let k = 0; k < plan.total; k++) {
        const moveP = Math.min(1, k / Math.max(1, plan.move - 1));
        const ep = sstep(0, 1, moveP);
        const layerPos = (state.S - 1) * ep;
        const timeSec = baseTime + k / plan.fps;
        const cam = applyExportFrame(layerPos, timeSec, baseCam, ep);
        renderFrame(cam);
        gl.finish();
        drawExportCanvas(ctx, EW, EH, layerPos, cam);
        const rgba = ctx.getImageData(0, 0, EW, EH).data;
        const index = GIFLib.applyPalette(rgba, palette, "rgb565");
        if (k === 0) gif.writeFrame(index, EW, EH, { palette, delay: plan.delay, repeat: 0 });
        else gif.writeFrame(index, EW, EH, { delay: plan.delay });
        framesEncoded++;
        if (k % 2 === 0 || k === plan.total - 1) {
          updateLoaderProgress({
            stage: "gif",
            message: `Rendere Frame ${k + 1} / ${plan.total} …`,
            progress: 0.14 + (0.84 * (k + 1)) / plan.total,
          });
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      gif.finish();
      bytes = gif.bytes();
      updateLoaderProgress({ stage: "gif", message: "GIF wird fertiggestellt …", progress: 0.99 });
      const blob = new Blob([bytes], { type: "image/gif" });
      const modelId = String((state.data.model && state.data.model.id) || "model").replace(/[^a-zA-Z0-9]+/g, "-");
      const filename = `manta_${modelId}_seed${state.data.seed}_${state.data.reduction}.gif`;
      downloadBlob(blob, filename);
      state.lastGifInfo = {
        format: "gif",
        mime: "image/gif",
        filename,
        bytes: bytes.length,
        width: EW,
        height: EH,
        frames: framesEncoded,
        fps: plan.fps,
        labels: state.toggles.labels,
        durationMs: framesEncoded * plan.delay,
      };
      window.__MANTA_LAST_GIF__ = state.lastGifInfo;
      window.__MANTA_LAST_EXPORT__ = state.lastGifInfo;
    } catch (err) {
      error = err;
      console.error(err);
    } finally {
      restoreExportSnapshot(snap);
      if (exportBtn) exportBtn.disabled = false;
      hideLoader();
      if (error) {
        showToast("GIF-Export fehlgeschlagen: " + (error && error.message ? error.message : String(error)), "error", 15000);
      } else if (state.lastGifInfo) {
        const info = state.lastGifInfo;
        showToast(
          `GIF exportiert: ${info.filename} · ${info.width}×${info.height} · ${info.frames} Frames · ${(info.bytes / 1048576).toFixed(1)} MB`,
          "info",
          9000
        );
      }
    }
    return !error;
  }

  async function exportVideo() {
    if (state.exporting || state.loading || state.reprojecting) return false;
    if (!state.data || !state.gl) {
      showToast("Kein Manifold-View vorhanden, der exportiert werden könnte.", "error");
      return false;
    }
    const mime = pickVideoMime();
    if (!mime) {
      showToast("Dieser Browser kann kein Video aufnehmen. Nutze den GIF-Export.", "error", 12000);
      return false;
    }
    const gl = state.gl;
    state.exporting = true;
    const exportBtn = $("#exportBtn");
    if (exportBtn) exportBtn.disabled = true;
    const snap = captureExportSnapshot();
    state.playing = false;
    state.mouse.inside = false;
    state.hover = -1;
    state.direction = 1;

    const { out, ctx, EW, EH } = prepareExportSurface(1280);
    out.style.cssText = "position:fixed;left:-10000px;top:0;pointer-events:none;opacity:0;";
    document.body.appendChild(out);
    showLoader({
      eyebrow: "MANTA · Video-Export",
      title: "Der Flug wird gewebt",
      initialMessage: "Starte Videoaufnahme des Manifolds …",
      note: `Video · ${EW}×${EH} · 30 fps · Truecolor · Labels ${state.toggles.labels ? "an" : "aus"}`,
    });
    updateLoaderProgress({ stage: "video", message: "Starte Videoaufnahme des Manifolds …", progress: 0.02 });

    let recorder = null;
    let stream = null;
    let track = null;
    let error = null;
    let info = null;
    const chunks = [];
    try {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      stream = out.captureStream(30);
      track = stream.getVideoTracks()[0];
      const manualFrames = track && typeof track.requestFrame === "function";
      try {
        recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 9_000_000 });
      } catch (err) {
        void err;
        recorder = new MediaRecorder(stream, { mimeType: mime });
      }
      const stopped = new Promise((resolve, reject) => {
        recorder.onstop = () => resolve();
        recorder.onerror = (ev) => reject((ev && ev.error) || new Error("MediaRecorder-Fehler"));
      });
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size) chunks.push(ev.data);
      };
      recorder.start(250);
      await new Promise((resolve) => requestAnimationFrame(resolve));

      const S = state.S;
      const layersPerSec = state.speed * Math.max(0.85, (S - 1) / 12);
      const natural = S > 1 ? (S - 1) / Math.max(layersPerSec, 1e-3) + 0.6 : 2.2;
      const durationMs = clamp(natural * 1000, 5200, 7200);
      const holdMs = 650;
      const totalMs = durationMs + holdMs;
      const baseCam = exportBaseCamera();
      const baseTime = state.time;
      const t0 = performance.now();
      let framesDrawn = 0;
      let lastUi = 0;
      while (true) {
        const elapsed = performance.now() - t0;
        const p = clamp(elapsed / durationMs, 0, 1);
        const ep = sstep(0, 1, p);
        const layerPos = (S - 1) * ep;
        const timeSec = baseTime + elapsed / 1000;
        const cam = applyExportFrame(layerPos, timeSec, baseCam, ep);
        renderFrame(cam);
        gl.finish();
        drawExportCanvas(ctx, EW, EH, layerPos, cam);
        if (manualFrames) {
          try {
            track.requestFrame();
          } catch (err) {
            void err;
          }
        }
        framesDrawn++;
        if (elapsed - lastUi > 200 || elapsed >= totalMs) {
          lastUi = elapsed;
          updateLoaderProgress({
            stage: "video",
            message: `Nehme Video auf · ${Math.min(elapsed, totalMs) / 1000 >= 1 ? (Math.min(elapsed, totalMs) / 1000).toFixed(1) : "0,0"} s / ${(totalMs / 1000).toFixed(1)} s · Frame ${framesDrawn}`,
            progress: 0.03 + 0.9 * clamp(elapsed / totalMs, 0, 1),
          });
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        if (elapsed >= totalMs) break;
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      updateLoaderProgress({ stage: "video", message: "Video wird finalisiert …", progress: 0.97 });
      recorder.stop();
      await stopped;
      const baseMime = mime.split(";")[0] || "video/webm";
      const blob = new Blob(chunks, { type: baseMime });
      if (!blob.size) throw new Error("Der Browser lieferte keine Videodaten.");
      const ext = baseMime.startsWith("video/mp4") ? "mp4" : "webm";
      const modelId = String((state.data.model && state.data.model.id) || "model").replace(/[^a-zA-Z0-9]+/g, "-");
      const filename = `manta_${modelId}_seed${state.data.seed}_${state.data.reduction}.${ext}`;
      downloadBlob(blob, filename);
      info = {
        format: ext,
        mime: baseMime,
        filename,
        bytes: blob.size,
        width: EW,
        height: EH,
        frames: framesDrawn,
        fps: 30,
        labels: state.toggles.labels,
        durationMs: totalMs,
      };
      state.lastVideoInfo = info;
      window.__MANTA_LAST_VIDEO__ = info;
      window.__MANTA_LAST_EXPORT__ = info;
    } catch (err) {
      error = err;
      console.error(err);
    } finally {
      try {
        if (recorder && recorder.state !== "inactive") recorder.stop();
      } catch (err) {
        void err;
      }
      try {
        if (track) track.stop();
        if (stream) stream.getTracks().forEach((t) => t.stop());
      } catch (err) {
        void err;
      }
      if (out.parentNode) out.parentNode.removeChild(out);
      restoreExportSnapshot(snap);
      if (exportBtn) exportBtn.disabled = false;
      hideLoader();
      if (error) {
        showToast("Video-Export fehlgeschlagen: " + (error && error.message ? error.message : String(error)), "error", 15000);
      } else if (info) {
        showToast(
          `Video exportiert: ${info.filename} · ${info.width}×${info.height} · ${(info.bytes / 1048576).toFixed(1)} MB · ${info.format.toUpperCase()} (Truecolor)`,
          "info",
          9000
        );
      }
    }
    return !error;
  }
