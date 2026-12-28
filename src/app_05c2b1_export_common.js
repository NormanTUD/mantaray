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
    const fps = 20;
    const delay = 50;
    if (S <= 1) return { total: 1, move: 1, hold: 0, fps, delay };
    const layersPerSec = state.speed * Math.max(0.85, (S - 1) / 12);
    const natural = (S - 1) / Math.max(layersPerSec, 1e-3) + 0.55;
    const total = clamp(Math.round(natural * fps), 40, 92);
    const hold = Math.min(6, Math.max(2, Math.round(total * 0.07)));
    const move = Math.max(20, total - hold);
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

  function prepareExportSurface(maxSide) {
    const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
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
    EW = Math.max(64, EW);
    EH = Math.max(64, EH);
    const out = document.createElement("canvas");
    out.width = EW;
    out.height = EH;
    const ctx = out.getContext("2d", { alpha: false, willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    return { out, ctx, EW, EH };
  }

  function exportBaseCamera() {
    const cam = state.camera;
    return {
      yaw: cam.yaw,
      pitch: -0.10,
      dist: Math.max(cam.baseDist * 1.16, 3.4),
    };
  }

  function captureExportSnapshot() {
    return {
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
      camera: {
        yaw: state.camera.yaw,
        pitch: state.camera.pitch,
        dist: state.camera.dist,
        targetYaw: state.camera.targetYaw,
        targetPitch: state.camera.targetPitch,
        targetDist: state.camera.targetDist,
      },
    };
  }

  function restoreExportSnapshot(snap) {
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
    Object.assign(state.camera, snap.camera);
    updatePlayButton();
    updateStageUI(true);
  }

  function applyExportFrame(layerPos, timeSec, baseCam, orbitP) {
    const S = state.S;
    const p = clamp(orbitP, 0, 1);
    state.layerPos = clamp(layerPos, 0, Math.max(0, S - 1));
    state.time = timeSec;
    state.tideMix = state.toggles.tide ? 1 : 0;
    const breath = state.toggles.breath ? 1 + 0.055 * Math.sin(timeSec * 0.82) : 1;
    state.epsEff = clamp(state.epsBase * breath, 0, state.dmax);
    state.coords = interpolateCoords(state.layerPos);
    state.forceGeom = false;
    state.forceBetti = false;
    const cam = state.camera;
    cam.yaw = baseCam.yaw + 0.16 * p;
    cam.targetYaw = cam.yaw;
    cam.pitch = baseCam.pitch;
    cam.targetPitch = baseCam.pitch;
    cam.dist = baseCam.dist;
    cam.targetDist = baseCam.dist;
    updateStageUI(true);
    rebuildGeometry(performance.now());
    return cameraMatrices();
  }

  function drawExportCaption(ctx, EW, EH, layerPos) {
    const cx = EW / 2;
    const eyebrow = stageEyebrow(state.data);
    const title = exportLayerTitle(layerPos);
    const eyebrowPx = clamp(Math.round(EW * 0.0085), 9, 11);
    const titlePx = clamp(Math.round(EW * 0.024), 21, 32);
    const haloRadius = Math.max(EW * 0.34, 220);
    const grad = ctx.createRadialGradient(cx, 38, 0, cx, 38, haloRadius);
    grad.addColorStop(0, "rgba(2,7,13,0.66)");
    grad.addColorStop(0.55, "rgba(2,7,13,0.28)");
    grad.addColorStop(1, "rgba(2,7,13,0)");
    ctx.save();
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, EW, Math.min(EH * 0.34, 150));
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.font = `600 ${eyebrowPx}px "SFMono-Regular","JetBrains Mono",ui-monospace,Menlo,Consolas,monospace`;
    ctx.fillStyle = "rgba(160,222,236,0.70)";
    ctx.fillText(eyebrow.length > 54 ? eyebrow.slice(0, 53) + "…" : eyebrow, cx, 22 + eyebrowPx);
    ctx.font = `italic 400 ${titlePx}px "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif`;
    ctx.shadowColor = "rgba(0,0,0,0.58)";
    ctx.shadowBlur = 14;
    ctx.fillStyle = "rgba(243,251,253,0.94)";
    const titleY = 22 + eyebrowPx + titlePx * 1.08;
    ctx.fillText(title, cx, titleY);
    ctx.restore();
    return Math.ceil(titleY + 8);
  }

  function drawExportLabels(ctx, cam, EW, EH, captionBottom) {
    if (!state.toggles.labels) return 0;
    const W = window.innerWidth, H = window.innerHeight;
    const sx = EW / W, sy = EH / H;
    const T = state.T;
    const fontPx = clamp(Math.round(EW / 95), 9, 12);
    ctx.save();
    ctx.font = `600 ${fontPx}px "SFMono-Regular","JetBrains Mono",ui-monospace,Menlo,Consolas,monospace`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const padX = Math.max(4, Math.round(fontPx * 0.5));
    const dot = Math.max(3, Math.round(fontPx * 0.34));
    const gap = Math.max(4, Math.round(fontPx * 0.36));
    const h = Math.round(fontPx * 1.6);
    const placed = [{ x: EW * 0.16, y: 0, w: EW * 0.68, h: captionBottom }];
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
    const margin = 5;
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
      const lift = Math.max(14, Math.round(fontPx * 1.35));
      const side = Math.max(12, Math.round(fontPx * 1.2));
      const cands = [
        [it.x - it.w / 2, it.y - lift - h],
        [it.x - it.w / 2, it.y + lift],
        [it.x + side, it.y - h / 2],
        [it.x - side - it.w, it.y - h / 2],
        [it.x - it.w / 2 - it.w * 0.5, it.y - lift - h * 0.2],
        [it.x - it.w / 2 + it.w * 0.5, it.y - lift - h * 0.2],
        [it.x - it.w / 2 - it.w * 0.65, it.y + lift * 0.7],
        [it.x - it.w / 2 + it.w * 0.65, it.y + lift * 0.7],
        [it.x - it.w / 2, it.y - lift * 1.8 - h],
        [it.x - it.w / 2, it.y + lift * 1.8],
      ];
      const preferredX = it.x - it.w / 2 + (it.x - EW / 2) * 0.075;
      const preferredY = it.y - lift - h + (it.y - EH * 0.53) * 0.075;
      let best = null;
      let bestScore = Infinity;
      for (const [cx0, cy0] of cands) {
        const r = {
          x: clamp(cx0, margin, Math.max(margin, EW - it.w - margin)),
          y: clamp(cy0, margin, Math.max(margin, EH - h - margin)),
          w: it.w,
          h,
        };
        const score = overlapArea(r) + Math.abs(r.x - preferredX) * 0.02 + Math.abs(r.y - preferredY) * 0.02;
        if (score < bestScore) {
          bestScore = score;
          best = r;
          if (overlapArea(r) === 0) break;
        }
      }
      if (!best) continue;
      placed.push(best);
      const lx = clamp(it.x, best.x + 3, best.x + best.w - 3);
      const ly = clamp(it.y, best.y + 3, best.y + best.h - 3);
      const dist = Math.hypot(it.x - lx, it.y - ly);
      if (dist > fontPx * 1.1) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(it.x, it.y);
        ctx.lineTo(lx, ly);
        ctx.strokeStyle = "rgba(172,232,246,0.24)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,0.28)";
      ctx.shadowBlur = 6;
      ctx.shadowOffsetY = 1.5;
      roundRectPath(ctx, best.x, best.y, best.w, h, Math.min(6, h * 0.36));
      ctx.fillStyle = "rgba(3,10,18,0.64)";
      ctx.fill();
      ctx.shadowColor = "transparent";
      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(156,220,240,0.16)";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(best.x + padX + dot / 2, best.y + h / 2, dot / 2, 0, Math.PI * 2);
      ctx.fillStyle = it.color;
      ctx.fill();
      ctx.fillStyle = "rgba(233,247,250,0.93)";
      ctx.fillText(it.text, best.x + padX + dot + gap, best.y + h / 2 + 0.5);
      ctx.restore();
    }
    ctx.restore();
    return items.length;
  }

  function drawExportCanvas(ctx, EW, EH, layerPos, cam) {
    ctx.drawImage(canvas, 0, 0, EW, EH);
    const captionBottom = drawExportCaption(ctx, EW, EH, layerPos);
    return drawExportLabels(ctx, cam, EW, EH, captionBottom);
  }

  function pickVideoMime() {
    if (typeof MediaRecorder === "undefined" || typeof HTMLCanvasElement.prototype.captureStream !== "function") return null;
    const candidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4;codecs=avc1.42E01E",
      "video/mp4",
    ];
    for (const mime of candidates) {
      try {
        if (MediaRecorder.isTypeSupported(mime)) return mime;
      } catch (err) {
        void err;
      }
    }
    return null;
  }

  function closeExportMenu() {
    const menu = $("#exportMenu");
    const btn = $("#exportBtn");
    if (menu) menu.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function toggleExportMenu() {
    if (state.exporting || state.loading || state.reprojecting) return;
    const menu = $("#exportMenu");
    const btn = $("#exportBtn");
    if (!menu || !btn) return;
    const open = menu.hidden;
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      const first = menu.querySelector(".export-option");
      if (first) first.focus({ preventScroll: true });
    }
  }
