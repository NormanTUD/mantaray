  function buildComplex(X, eps, dmax) {
    const T = state.T;
    const D = state.dist || (state.dist = new Float32Array(T * T));
    D.fill(0);
    for (let i = 0; i < T; i++) {
      const xi = X[i * 3], yi = X[i * 3 + 1], zi = X[i * 3 + 2];
      for (let j = i + 1; j < T; j++) {
        const dx = xi - X[j * 3];
        const dy = yi - X[j * 3 + 1];
        const dz = zi - X[j * 3 + 2];
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        D[i * T + j] = d;
        D[j * T + i] = d;
      }
    }
    const edgeIdx = state.edgeIdx || (state.edgeIdx = new Int32Array(T * T));
    edgeIdx.fill(-1);
    const edges = [];
    const tris = [];
    const band = Math.max(0.042 * dmax, 0.11 * eps, 1e-6);
    const epsCheck = eps + 1e-9;
    for (let i = 0; i < T; i++) {
      for (let j = i + 1; j < T; j++) {
        const d = D[i * T + j];
        if (d <= epsCheck) {
          const f = sstep(0, 1, clamp((eps - d) / band, 0, 1));
          const k = edges.length;
          edgeIdx[i * T + j] = k;
          edgeIdx[j * T + i] = k;
          edges.push({ a: i, b: j, d, fade: f });
        }
      }
    }
    for (let i = 0; i < T; i++) {
      for (let j = i + 1; j < T; j++) {
        const e1 = edgeIdx[i * T + j];
        if (e1 < 0) continue;
        for (let k = j + 1; k < T; k++) {
          const e2 = edgeIdx[i * T + k];
          if (e2 < 0) continue;
          const e3 = edgeIdx[j * T + k];
          if (e3 < 0) continue;
          const birth = Math.max(D[i * T + j], D[i * T + k], D[j * T + k]);
          const f = sstep(0, 1, clamp((eps - birth) / band, 0, 1));
          tris.push({ a: i, b: j, c: k, e1, e2, e3, birth, fade: f });
        }
      }
    }
    return { edges, tris };
  }

  function computeBetti(complex, T) {
    const n = T;
    const parent = new Int32Array(n);
    for (let i = 0; i < n; i++) parent[i] = i;
    const find = (a) => {
      while (parent[a] !== a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    };
    for (const e of complex.edges) {
      const ra = find(e.a), rb = find(e.b);
      if (ra !== rb) parent[rb] = ra;
    }
    let b0 = 0;
    for (let i = 0; i < n; i++) if (find(i) === i) b0++;
    const E = complex.edges.length;
    let rank = 0;
    if (E > 0 && complex.tris.length > 0) {
      const words = (E + 31) >> 5;
      const basis = new Array(E).fill(null);
      for (const tr of complex.tris) {
        const v = new Uint32Array(words);
        v[tr.e1 >>> 5] |= 1 << (tr.e1 & 31);
        v[tr.e2 >>> 5] |= 1 << (tr.e2 & 31);
        v[tr.e3 >>> 5] |= 1 << (tr.e3 & 31);
        while (true) {
          let pivot = -1;
          for (let w = words - 1; w >= 0; w--) {
            if (v[w]) {
              pivot = (w << 5) + (31 - Math.clz32(v[w]));
              break;
            }
          }
          if (pivot < 0) break;
          const base = basis[pivot];
          if (base) {
            for (let w = 0; w < words; w++) v[w] ^= base[w];
          } else {
            basis[pivot] = v;
            rank++;
            break;
          }
        }
      }
    }
    const b1 = Math.max(0, E - n + b0 - rank);
    return { b0, b1 };
  }

  function catmull(p0, p1, p2, p3, u) {
    const u2 = u * u;
    const u3 = u2 * u;
    return 0.5 * (
      2 * p1 +
      (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3
    );
  }

  function interpolateCoords(pos) {
    const S = state.S;
    const T = state.T;
    const layers = state.layersCoords;
    const out = state.coords && state.coords.length === T * 3 ? state.coords : new Float32Array(T * 3);
    if (S === 1) {
      out.set(layers[0]);
      return out;
    }
    let i = Math.floor(pos);
    if (i > S - 2) i = S - 2;
    if (i < 0) i = 0;
    const u = clamp(pos - i, 0, 1);
    const i0 = Math.max(0, i - 1), i1 = i, i2 = Math.min(S - 1, i + 1), i3 = Math.min(S - 1, i + 2);
    const a = layers[i0], b = layers[i1], c = layers[i2], d = layers[i3];
    for (let k = 0; k < T * 3; k++) out[k] = catmull(a[k], b[k], c[k], d[k], u);
    return out;
  }

  function tidePointArr(X, i) {
    const x = X[i * 3], y = X[i * 3 + 1], z = X[i * 3 + 2];
    const tide = state.tideMix;
    if (tide <= 1e-4) return [x, y, z];
    const wing = sstep(0.05, 1.15, Math.abs(x));
    const time = state.time, phase = state.phase;
    return [
      x + tide * 0.018 * Math.cos(z * 2.0 + y * 1.3 + time * 0.45),
      y + tide * (0.026 + 0.075 * wing) * Math.sin(x * 2.2 + z * 1.7 + time * 0.85 + phase),
      z + tide * 0.035 * Math.sin(x * 1.5 - time * 0.55 + phase * 0.6),
    ];
  }

  function allocateRunBuffers() {
    const T = state.T;
    const maxEdges = (T * (T - 1)) / 2;
    const maxTris = (T * (T - 1) * (T - 2)) / 6;
    state.maxEdges = maxEdges;
    state.maxTris = maxTris;
    state.meshArray = new Float32Array(Math.max(1, maxTris * 3 * 7));
    state.lineArray = new Float32Array(Math.max(1, maxEdges * 6 * 14));
    state.pointArray = new Float32Array(Math.max(1, T * 7));
    state.dist = new Float32Array(T * T);
    state.edgeIdx = new Int32Array(T * T);
    state.meshCount = 0;
    state.lineCount = 0;
  }

  function uploadGeometry() {
    if (!state.complex) return;
    const { edges, tris } = state.complex;
    const T = state.T;
    state.meshCount = tris.length * 3;
    state.lineCount = edges.length * 6;
    state.counts.E = edges.length;
    state.counts.F = tris.length;
    const maxPairs = Math.max(1, (T * (T - 1)) / 2);
    state.counts.pct = Math.round((edges.length / maxPairs) * 100);
    const gl = state.gl;
    if (!gl || !state.buffers) return;
    const X = state.coords;
    const colors = state.tokenColors;
    const mesh = state.meshArray;
    let m = 0;
    for (let ti = 0; ti < tris.length; ti++) {
      const tr = tris[ti];
      const f = tr.fade;
      const ids = [tr.a, tr.b, tr.c];
      for (let q = 0; q < 3; q++) {
        const id = ids[q];
        const col = colors[id];
        mesh[m++] = X[id * 3];
        mesh[m++] = X[id * 3 + 1];
        mesh[m++] = X[id * 3 + 2];
        mesh[m++] = col[0];
        mesh[m++] = col[1];
        mesh[m++] = col[2];
        mesh[m++] = f;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, state.buffers.mesh);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.subarray(0, m), gl.DYNAMIC_DRAW);

    const line = state.lineArray;
    let l = 0;
    for (let ei = 0; ei < edges.length; ei++) {
      const e = edges[ei];
      const ca = colors[e.a], cb = colors[e.b];
      const cr = (ca[0] + cb[0]) * 0.5;
      const cg = (ca[1] + cb[1]) * 0.5;
      const cbl = (ca[2] + cb[2]) * 0.5;
      const ax = X[e.a * 3], ay = X[e.a * 3 + 1], az = X[e.a * 3 + 2];
      const bx = X[e.b * 3], by = X[e.b * 3 + 1], bz = X[e.b * 3 + 2];
      const corners = [
        [0, -1], [0, 1], [1, 1],
        [0, -1], [1, 1], [1, -1],
      ];
      for (const [tt, side] of corners) {
        line[l++] = ax; line[l++] = ay; line[l++] = az;
        line[l++] = bx; line[l++] = by; line[l++] = bz;
        line[l++] = cr; line[l++] = cg; line[l++] = cbl;
        line[l++] = e.fade;
        line[l++] = tt;
        line[l++] = side;
        line[l++] = e.a;
        line[l++] = e.b;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, state.buffers.line);
    gl.bufferData(gl.ARRAY_BUFFER, line.subarray(0, l), gl.DYNAMIC_DRAW);

    const pts = state.pointArray;
    let p = 0;
    for (let i = 0; i < T; i++) {
      const col = colors[i];
      pts[p++] = X[i * 3];
      pts[p++] = X[i * 3 + 1];
      pts[p++] = X[i * 3 + 2];
      pts[p++] = col[0];
      pts[p++] = col[1];
      pts[p++] = col[2];
      pts[p++] = i;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, state.buffers.point);
    gl.bufferData(gl.ARRAY_BUFFER, pts, gl.DYNAMIC_DRAW);

  }

  function setText(el, text) {
    if (el && el.textContent !== text) el.textContent = text;
  }

  function updateRangeFill(input) {
    const min = parseFloat(input.min || "0");
    const max = parseFloat(input.max || "1");
    const val = parseFloat(input.value || "0");
    const p = clamp(((val - min) / Math.max(max - min, 1e-9)) * 100, 0, 100);
    input.style.setProperty("--p", p.toFixed(1) + "%");
  }

  function updateCountsUI() {
    setText($("#triCount"), String(state.counts.F));
    setText($("#complexCounts"), `V ${state.T} · E ${state.counts.E} · F ${state.counts.F} · ${state.counts.pct} % Kanten`);
    const breath = state.toggles.breath ? " · atmet" : "";
    setText($("#epsReadout"), `ε ${fmt(state.epsEff, 3)} · ${state.counts.pct} % Kanten${breath}`);
  }

  function updateBettiUI() {
    setText($("#beta0"), String(state.beta.b0));
    setText($("#beta1"), String(state.beta.b1));
    setText($("#triCount"), String(state.counts.F));
    setText($("#complexCounts"), `V ${state.T} · E ${state.counts.E} · F ${state.counts.F} · ${state.counts.pct} % Kanten`);
    const breath = state.toggles.breath ? " · atmet" : "";
    setText($("#epsReadout"), `ε ${fmt(state.epsEff, 3)} · ${state.counts.pct} % Kanten${breath}`);
  }

  function rebuildGeometry(nowMs) {
    if (!state.data || !state.coords) return;
    const complex = buildComplex(state.coords, state.epsEff, state.dmax);
    state.complex = complex;
    uploadGeometry();
    const lag = state.T > 22 ? 110 : 42;
    if (state.forceBetti || nowMs - state.lastBetti > lag) {
      state.beta = computeBetti(complex, state.T);
      state.lastBetti = nowMs;
      state.forceBetti = false;
      updateBettiUI();
    } else {
      updateCountsUI();
    }
  }
