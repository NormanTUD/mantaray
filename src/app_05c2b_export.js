  const GIF_ANCHORS = [
    [3, 7, 14], [6, 18, 30], [12, 36, 52], [20, 62, 82], [40, 90, 110],
    [94, 200, 255], [103, 244, 223], [147, 140, 255], [197, 139, 255],
    [255, 143, 168], [255, 210, 128], [255, 255, 255], [240, 248, 252],
  ];

  function exportLayerTitle(pos) {
    if (!state.data) return "";
    const S = state.S;
    const p = clamp(pos, 0, S - 1);
    let i = Math.floor(p);
    if (i >= S - 1) return layerNameAt(S - 1);
    const u = p - i;
    if (u < 0.015) return layerNameAt(i);
    return `${layerNameAt(i)} → ${layerNameAt(i + 1)}`;
  }

  function exportFramePlan() {
    const S = state.S;
    const fps = 12.5;
    const delay = 80;
    if (S <= 1) return { total: 1, move: 1, hold: 0, fps, delay };
    const layersPerSec = state.speed * Math.max(0.85, (S - 1) / 12);
    const natural = (S - 1) / Math.max(layersPerSec, 1e-3) + 0.55;
    const total = clamp(Math.round(natural * fps), 32, 76);
    const hold = Math.min(6, Math.max(2, Math.round(total * 0.08)));
    const move = Math.max(12, total - hold);
    return { total: move + hold, move, hold, fps, delay };
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawGifCaption(ctx, EW, EH, layerPos) {
    const cx = EW / 2;
    const eyebrow = stageEyebrow(state.data);
    const title = exportLayerTitle(layerPos);
    const eyebrowPx = Math.max(8, Math.round(EW * 0.0115));
    const titlePx = Math.max(20, Math.round(EW * 0.042));
    const haloRadius = Math.max(EW * 0.46, 240);
    const grad = ctx.createRadialGradient(cx, 44, 0, cx, 44, haloRadius);
    grad.addColorStop(0, "rgba(2,7,13,0.78)");
    grad.addColorStop(0.55, "rgba(2,7,13,0.36)");
    grad.addColorStop(1, "rgba(2,7,13,0)");
    ctx.save();
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, EW, Math.min(EH * 0.4, 180));
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.font = `600 ${eyebrowPx}px "SFMono-Regular","JetBrains Mono",ui-monospace,Menlo,Consolas,monospace`;
    ctx.fillStyle = "rgba(160,222,236,0.80)";
    ctx.fillText(eyebrow.length > 54 ? eyebrow.slice(0, 53) + "…" : eyebrow, cx, 24 + eyebrowPx);
    ctx.font = `italic 400 ${titlePx}px "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif`;
    ctx.shadowColor = "rgba(0,0,0,0.62)";
    ctx.shadowBlur = 16;
    ctx.fillStyle = "rgba(245,252,253,0.98)";
    const titleY = 24 + eyebrowPx + titlePx * 1.12;
    ctx.fillText(title, cx, titleY);
    ctx.restore();
    return Math.ceil(titleY + 8);
  }

  function drawGifLabels(ctx, cam, EW, EH, captionBottom) {
    if (!state.toggles.labels) return 0;
    const W = window.innerWidth, H = window.innerHeight;
    const sx = EW / W, sy = EH / H;
    const T = state.T;
    const fontPx = clamp(Math.round(EW / 68), 10, 14);
    ctx.save();
    ctx.font = `600 ${fontPx}px "SFMono-Regular","JetBrains Mono",ui-monospace,Menlo,Consolas,monospace`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const padX = Math.max(5, Math.round(fontPx * 0.52));
    const dot = Math.max(4, Math.round(fontPx * 0.42));
    const gap = Math.max(4, Math.round(fontPx * 0.36));
    const h = Math.round(fontPx * 1.62);
    const placed = [{ x: EW * 0.14, y: 0, w: EW * 0.72, h: captionBottom }];
    const items = [];
    for (let i = 0; i < T; i++) {
      const p = tidePointArr(state.coords, i);
      const pr = projectPoint(p[0], p[1], p[2], cam.vp, W, H);
      if (!pr) continue;
      const text = state.data.tokens[i].text;
      const tw = ctx.measureText(text).width;
      const w = Math.ceil(padX * 2 + dot + gap + tw);
      items.push({ i, text, x: pr.x * sx, y: pr.y * sy, w, color: cssRgb(state.tokenColors[i], 1) });
    }
    items.sort((a, b) => a.y - b.y);
    const margin = 4;
    const overlapArea = (r) => {
      let area = 0;
      for (const p of placed) {
        const ox = Math.max(0, Math.min(r.x + r.w, p.x + p.w) - Math.max(r.x, p.x));
        const oy = Math.max(0, Math.min(r.y + r.h, p.y + p.h) - Math.max(r.y, p.y));
        area += ox * oy;
      }
      return area;
    };
    for (const it of items) {
      const lift = Math.max(11, Math.round(fontPx * 0.95));
      const off = Math.max(7, Math.round(fontPx * 0.6));
      const cands = [
        [it.x - it.w / 2, it.y - lift - h],
        [it.x - it.w / 2, it.y + lift],
        [it.x + off, it.y - h / 2],
        [it.x - off - it.w, it.y - h / 2],
        [it.x - it.w / 2 - it.w * 0.38, it.y - lift - h * 0.35],
        [it.x - it.w / 2 + it.w * 0.38, it.y - lift - h * 0.35],
        [it.x - it.w / 2 - it.w * 0.52, it.y + lift * 0.55],
        [it.x - it.w / 2 + it.w * 0.52, it.y + lift * 0.55],
      ];
      let best = null;
      let bestScore = Infinity;
      for (const [cx0, cy0] of cands) {
        const r = {
          x: clamp(cx0, margin, Math.max(margin, EW - it.w - margin)),
          y: clamp(cy0, margin, Math.max(margin, EH - h - margin)),
          w: it.w,
          h,
        };
        const preferredX = it.x - it.w / 2;
        const preferredY = it.y - lift - h;
        const score = overlapArea(r) + Math.abs(r.x - preferredX) * 0.02 + Math.abs(r.y - preferredY) * 0.02;
        if (score < bestScore) {
          bestScore = score;
          best = r;
          if (overlapArea(r) === 0) break;
        }
      }
      if (!best) continue;
      placed.push(best);
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,0.36)";
      ctx.shadowBlur = 8;
      ctx.shadowOffsetY = 2;
      roundRectPath(ctx, best.x, best.y, best.w, h, Math.min(7, h * 0.38));
      ctx.fillStyle = "rgba(3,10,18,0.80)";
      ctx.fill();
      ctx.shadowColor = "transparent";
      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(156,220,240,0.28)";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(best.x + padX + dot / 2, best.y + h / 2, dot / 2, 0, Math.PI * 2);
      ctx.fillStyle = it.color;
      ctx.fill();
      ctx.fillStyle = "rgba(240,251,253,0.97)";
      ctx.fillText(it.text, best.x + padX + dot + gap, best.y + h / 2 + 0.5);
      ctx.restore();
    }
    ctx.restore();
    return items.length;
  }

  async function exportGif() {
    if (state.exporting || state.loading || state.reprojecting) return false;
    if (!state.data || !state.gl) {
      showToast("Kein Manifold-View vorhanden, der exportiert werden könnte.", "error");
      return false;
    }
    const gl = state.gl;
    state.exporting = true;
    const gifBtn = $("#gifBtn");
    if (gifBtn) gifBtn.disabled = true;
    const snap = {
      layerPos: state.layerPos,
      playing: state.playing,
      direction: state.direction,
      hold: state.hold,
      time: state.time,
      tideMix: state.tideMix,
      epsEff: state.epsEff,
      mouseInside: state.mouse.inside,
      forceGeom: state.forceGeom,
      forceBetti: state.forceBetti,
    };
    state.playing = false;
    state.mouse.inside = false;
    state.hover = -1;
    state.direction = 1;

    const plan = exportFramePlan();
    const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
    const maxSide = 800;
    let EW, EH;
    if (aspect >= 1) {
      EW = maxSide;
      EH = Math.max(2, Math.round(maxSide / aspect));
    } else {
      EH = maxSide;
      EW = Math.max(2, Math.round(maxSide * aspect));
    }
    EW -= EW % 2;
    EH -= EH % 2;
    const out = document.createElement("canvas");
    out.width = EW;
    out.height = EH;
    const ctx = out.getContext("2d", { alpha: false, willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";

    showLoader({
      eyebrow: "MANTA · GIF-Export",
      title: "Der Flug wird gewebt",
      initialMessage: "Rendere Frames aus dem aktuellen View …",
      note: `${EW}×${EH} · ${plan.total} Frames · 12,5 fps · Labels ${state.toggles.labels ? "an" : "aus"}`,
    });
    updateLoaderProgress({ stage: "gif", message: "Rendere Frames aus dem aktuellen View …", progress: 0.02 });

    let gif = null;
    let palette = null;
    let framesEncoded = 0;
    let error = null;
    let bytes = null;
    const baseTime = state.time;
    try {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      for (let k = 0; k < plan.total; k++) {
        const moveP = Math.min(1, k / Math.max(1, plan.move - 1));
        const layerPos = (state.S - 1) * sstep(0, 1, moveP);
        state.layerPos = layerPos;
        state.time = baseTime + k / plan.fps;
        state.tideMix = state.toggles.tide ? 1 : 0;
        const breath = state.toggles.breath ? 1 + 0.055 * Math.sin(state.time * 0.82) : 1;
        state.epsEff = clamp(state.epsBase * breath, 0, state.dmax);
        state.coords = interpolateCoords(state.layerPos);
        state.forceGeom = false;
        state.forceBetti = false;
        updateStageUI(true);
        rebuildGeometry(performance.now());
        const cam = cameraMatrices();
        renderFrame(cam);
        gl.finish();
        ctx.drawImage(canvas, 0, 0, EW, EH);
        const captionBottom = drawGifCaption(ctx, EW, EH, layerPos);
        drawGifLabels(ctx, cam, EW, EH, captionBottom);
        const rgba = ctx.getImageData(0, 0, EW, EH).data;
        if (!palette) {
          const count = Math.floor((EW * EH) / 4);
          const sample = new Uint8Array(count * 4);
          let si = 0;
          for (let pi = 0; pi < EW * EH; pi += 4) {
            const o = pi * 4;
            sample[si++] = rgba[o];
            sample[si++] = rgba[o + 1];
            sample[si++] = rgba[o + 2];
            sample[si++] = rgba[o + 3];
          }
          palette = GIFLib.quantize(sample, 128, { format: "rgb565" });
          for (const c of GIF_ANCHORS) {
            if (palette.length >= 256) break;
            if (!palette.some((p) => p[0] === c[0] && p[1] === c[1] && p[2] === c[2])) palette.push(c.slice());
          }
          gif = GIFLib.GIFEncoder();
        }
        const index = GIFLib.applyPalette(rgba, palette, "rgb565");
        if (k === 0) gif.writeFrame(index, EW, EH, { palette, delay: plan.delay, repeat: 0 });
        else gif.writeFrame(index, EW, EH, { delay: plan.delay });
        framesEncoded++;
        if (k % 2 === 0 || k === plan.total - 1) {
          updateLoaderProgress({
            stage: "gif",
            message: `Rendere Frame ${k + 1} / ${plan.total} …`,
            progress: 0.03 + (0.9 * (k + 1)) / plan.total,
          });
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      gif.finish();
      bytes = gif.bytes();
      updateLoaderProgress({ stage: "gif", message: "GIF wird fertiggestellt …", progress: 0.97 });
      const blob = new Blob([bytes], { type: "image/gif" });
      const modelId = String((state.data.model && state.data.model.id) || "model").replace(/[^a-zA-Z0-9]+/g, "-");
      const filename = `manta_${modelId}_seed${state.data.seed}_${state.data.reduction}.gif`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 15000);
      state.lastGifInfo = {
        filename,
        bytes: bytes.length,
        width: EW,
        height: EH,
        frames: framesEncoded,
        labels: state.toggles.labels,
        durationMs: framesEncoded * plan.delay,
      };
      window.__MANTA_LAST_GIF__ = state.lastGifInfo;
    } catch (err) {
      error = err;
      console.error(err);
    } finally {
      state.exporting = false;
      state.layerPos = snap.layerPos;
      state.playing = snap.playing;
      state.direction = snap.direction;
      state.hold = snap.hold;
      state.time = snap.time;
      state.tideMix = snap.tideMix;
      state.epsEff = snap.epsEff;
      state.mouse.inside = snap.mouseInside;
      state.forceGeom = true;
      state.forceBetti = true;
      state.lastLayerPos = null;
      state.lastEpsEff = null;
      if (gifBtn) gifBtn.disabled = false;
      updatePlayButton();
      updateStageUI(true);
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
