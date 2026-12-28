(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const sstep = (a, b, x) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const esc = (s) =>
    String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  const fmt = (v, d = 2) => {
    if (v == null || !Number.isFinite(Number(v))) return "–";
    return Number(v).toFixed(d).replace(".", ",");
  };
  const normalizePrompt = (s) => (s || "").trim().replace(/\s+/g, " ");

  const reduceMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const FOV = (38 * Math.PI) / 180;
  const TAN_HALF_FOV = Math.tan(FOV / 2);

  const TOKEN_STOPS = [
    [0.0, [0.39, 0.96, 0.88]],
    [0.28, [0.35, 0.79, 1.0]],
    [0.55, [0.61, 0.56, 1.0]],
    [0.8, [0.82, 0.55, 1.0]],
    [1.0, [1.0, 0.56, 0.66]],
  ];
  const LAYER_STOPS = [
    [0.0, [0.35, 0.92, 0.85]],
    [0.35, [0.38, 0.68, 1.0]],
    [0.68, [0.63, 0.56, 1.0]],
    [1.0, [1.0, 0.6, 0.7]],
  ];

  function sampleStops(stops, u) {
    const t = clamp(u, 0, 1);
    for (let i = 0; i < stops.length - 1; i++) {
      const [a, ca] = stops[i];
      const [b, cb] = stops[i + 1];
      if (t <= b) {
        const k = (t - a) / Math.max(b - a, 1e-9);
        return [lerp(ca[0], cb[0], k), lerp(ca[1], cb[1], k), lerp(ca[2], cb[2], k)];
      }
    }
    return stops[stops.length - 1][1].slice();
  }
  const tokenColor = (u) => sampleStops(TOKEN_STOPS, u);
  const layerColor = (u) => sampleStops(LAYER_STOPS, u);
  const cssRgb = (c, alpha = 1) =>
    `rgba(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)}, ${alpha})`;

  const METRICS = [
    {
      key: "intrinsic",
      label: "Intrinsisch",
      title: "Intrinsische Dimension",
      source: "intrinsic_dim",
      unit: "TwoNN",
      decimals: 2,
      color: "#67f4df",
      sub: "TwoNN · kleine N",
      note: "TwoNN-Schätzer auf den zentrierten Hidden States. Bei höchstens 32 Tokens ist er noisy – lies relative Schicht-Trends, keine Populationswerte.",
    },
    {
      key: "erank",
      label: "eRank",
      title: "Effektiver Rang",
      source: "effective_rank",
      unit: "exp(H)",
      decimals: 2,
      color: "#5ec8ff",
      sub: "exp(H) der Eigenwerte",
      note: "exp(Entropie der normierten Kovarianz-Eigenwerte): wie viele Richtungen die Token-Wolke effektiv ausfüllt. Robuster auch bei wenigen Tokens.",
    },
    {
      key: "aniso",
      label: "Aniso",
      title: "Anisotropie",
      source: "anisotropy",
      unit: "cos",
      decimals: 3,
      color: "#c58bff",
      sub: "mittlere Kosinusähnlichkeit",
      note: "Mittlere paarweise Kosinusähnlichkeit der rohen Hidden States. Werte nahe 1 heißen: Die Wolke liegt in einem engen Kegel statt isotrop im Raum.",
    },
    {
      key: "logit",
      label: "Logit-Lens",
      title: "Logit-Lens-Entropie",
      source: "logit_lens_entropy",
      unit: "nats",
      decimals: 2,
      color: "#ffd280",
      sub: "nats · letzter Token",
      note: "Entropie der Nächste-Token-Verteilung, wenn finale Norm plus Unembedding auf jede Zwischenschicht angewendet werden (nostalgebraist 2020).",
    },
    {
      key: "h1",
      label: "H₁",
      title: "H₁-Persistenz",
      source: "h1_total_persistence",
      unit: "Σ",
      decimals: 3,
      color: "#ff8fa8",
      sub: "Σ (Tod − Geburt)",
      note: "Summe der endlichen H₁-Balkenlängen der Rips-Filtration: langlebige Schleifen über viele Distanzskalen. Größer heißt topologisch reicher.",
    },
  ];
  const METRIC_BY_KEY = Object.fromEntries(METRICS.map((m) => [m.key, m]));

  const state = {
    data: null,
    S: 0,
    T: 0,
    coords: null,
    layersCoords: [],
    tokenColors: [],
    dmax: 1,
    epsNorm: 0.5,
    epsBase: 0,
    epsEff: 0,
    layerPos: 0,
    direction: 1,
    playing: !reduceMotion,
    speed: 1,
    hold: 0,
    time: 0,
    tideMix: reduceMotion ? 0 : 1,
    phase: 0,
    toggles: {
      surface: true,
      edges: true,
      labels: true,
      tide: !reduceMotion,
      breath: !reduceMotion,
    },
    forceGeom: true,
    forceBetti: true,
    lastBetti: 0,
    beta: { b0: 0, b1: 0 },
    counts: { E: 0, F: 0, pct: 0 },
    complex: null,
    projected: [],
    hover: -1,
    mouse: { x: -1, y: -1, inside: false },
    dragging: false,
    dragMoved: 0,
    orbitPauseUntil: 0,
    camera: {
      yaw: 0.62,
      pitch: -0.12,
      dist: 6.4,
      targetYaw: 0.62,
      targetPitch: -0.12,
      targetDist: 6.4,
      baseDist: 6.4,
    },
    metric: "intrinsic",
    nearest: -1,
    chart: null,
    labels: [],
    loading: false,
    reprojecting: false,
    exporting: false,
    lastGifInfo: null,
    previewLoaded: false,
    loaderTimer: null,
    loaderHideTimer: null,
    toastTimer: null,
    gl: null,
    buffers: null,
    programs: null,
    targets: null,
    size: { w: 0, h: 0, dpr: 1 },
    lastStageKey: "",
    pointers: new Map(),
    pinchDist: 0,
    lastFrame: 0,
  };

  const canvas = $("#gl");

  /* ------------------------------------------------------------ matrices */

  const v3 = {
    sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    cross: (a, b) => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ],
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    norm: (a) => {
      const l = Math.hypot(a[0], a[1], a[2]) || 1;
      return [a[0] / l, a[1] / l, a[2] / l];
    },
  };

  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4LookAt(eye, target, up) {
    const z = v3.norm(v3.sub(eye, target));
    const x = v3.norm(v3.cross(up, z));
    const y = v3.cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -v3.dot(x, eye), -v3.dot(y, eye), -v3.dot(z, eye), 1,
    ]);
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[col * 4 + k];
        out[col * 4 + row] = sum;
      }
    }
    return out;
  }

  function projectPoint(x, y, z, vp, w, h) {
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if (cw <= 1e-5) return null;
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    return {
      x: ((cx / cw) * 0.5 + 0.5) * w,
      y: (1 - ((cy / cw) * 0.5 + 0.5)) * h,
      w: cw,
    };
  }

  function computeBaseDist(extent, aspect) {
    const fit = Math.max(2.7, (extent / TAN_HALF_FOV) * 1.07);
    return fit * Math.max(1, 0.95 / Math.max(aspect, 0.2));
  }

  function refreshBaseDist(scaleCurrent = true) {
    const aspect = window.innerWidth / Math.max(window.innerHeight, 1);
    const extent = state.data ? state.data.geometry.extent : 2.0;
    const next = computeBaseDist(extent, aspect);
    const cam = state.camera;
    const old = cam.baseDist;
    if (Math.abs(next - old) > 1e-4) {
      cam.baseDist = next;
      if (scaleCurrent && old > 0) {
        const k = next / old;
        cam.targetDist = clamp(cam.targetDist * k, next * 0.38, next * 2.5);
        cam.dist = clamp(cam.dist * k, next * 0.38, next * 2.5);
      }
    }
  }
