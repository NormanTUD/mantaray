  function buildLabelsDOM() {
    const wrap = $("#labels");
    wrap.innerHTML = "";
    state.labels = [];
    if (!state.data) return;
    const T = state.T;
    for (let i = 0; i < T; i++) {
      const el = document.createElement("div");
      el.className = "token-label";
      el.textContent = state.data.tokens[i].text;
      const col = state.tokenColors[i];
      el.style.setProperty("--c", cssRgb(col, 1));
      wrap.appendChild(el);
      state.labels.push(el);
    }
  }

  function updateOverlay(cam) {
    if (!state.data || !state.coords) return;
    const W = window.innerWidth, H = window.innerHeight;
    const T = state.T;
    const projected = state.projected;
    projected.length = 0;
    for (let i = 0; i < T; i++) {
      const p = tidePointArr(state.coords, i);
      projected.push(projectPoint(p[0], p[1], p[2], cam.vp, W, H));
    }
    let hover = -1;
    if (state.mouse.inside && !state.dragging) {
      let best = 26 * 26;
      for (let i = 0; i < T; i++) {
        const pr = projected[i];
        if (!pr) continue;
        const dx = pr.x - state.mouse.x;
        const dy = pr.y - state.mouse.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < best) {
          best = d2;
          hover = i;
        }
      }
    }
    if (hover !== state.hover) {
      state.hover = hover;
      canvas.classList.toggle("is-hovering", hover >= 0 && !state.dragging);
    }
    const labelsOn = state.toggles.labels;
    const step = T > 22 ? Math.ceil(T / 18) : 1;
    for (let i = 0; i < T; i++) {
      const el = state.labels[i];
      if (!el) continue;
      const pr = projected[i];
      const isHover = i === state.hover;
      const show = labelsOn ? (T <= 22 || i % step === 0 || isHover) : isHover;
      if (!pr || !show || pr.x < -80 || pr.x > W + 80 || pr.y < -40 || pr.y > H + 40) {
        if (!el.classList.contains("is-hidden")) el.classList.add("is-hidden");
        continue;
      }
      el.classList.remove("is-hidden");
      el.classList.toggle("is-hovered", isHover);
      el.style.transform = `translate3d(${pr.x.toFixed(1)}px, ${pr.y.toFixed(1)}px, 0) translate(-50%, calc(-100% - 11px))`;
    }
  }
