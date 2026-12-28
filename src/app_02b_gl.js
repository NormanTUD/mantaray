  function compileShader(gl, type, source) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("Shader compile failed: " + log);
    }
    return sh;
  }

  function createProgram(gl, vsSource, fsSource) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program);
      gl.deleteProgram(program);
      throw new Error("Program link failed: " + log);
    }
    const uniforms = {};
    const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(program, i);
      if (!info) continue;
      const name = info.name.replace(/\[0\]$/, "");
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    return { program, uniforms };
  }

  function createTarget(gl, w, h, hdr) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (hdr) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo, w, h };
  }

  function destroyTarget(gl, t) {
    if (!t) return;
    gl.deleteFramebuffer(t.fbo);
    gl.deleteTexture(t.tex);
  }

  function makeVAO(gl, buffer, layout) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    const stride = layout.reduce((s, a) => s + a[1], 0);
    let offset = 0;
    for (const [loc, size] of layout) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride * 4, offset * 4);
      offset += size;
    }
    gl.bindVertexArray(null);
    return { vao, stride };
  }

  function buildGridMesh() {
    const floorY = -1.56;
    const wallZ = -2.62;
    const ext = 2.9;
    const wallTop = 1.72;
    const data = new Float32Array(12 * 5);
    let i = 0;
    const v = (x, y, z, u, w) => {
      data[i++] = x; data[i++] = y; data[i++] = z;
      data[i++] = u; data[i++] = w;
    };
    v(-ext, floorY, -ext, -ext, -ext);
    v(ext, floorY, -ext, ext, -ext);
    v(ext, floorY, ext, ext, ext);
    v(-ext, floorY, -ext, -ext, -ext);
    v(ext, floorY, ext, ext, ext);
    v(-ext, floorY, ext, -ext, ext);
    v(-ext, floorY, wallZ, -ext, floorY);
    v(ext, floorY, wallZ, ext, floorY);
    v(ext, wallTop, wallZ, ext, wallTop);
    v(-ext, floorY, wallZ, -ext, floorY);
    v(ext, wallTop, wallZ, ext, wallTop);
    v(-ext, wallTop, wallZ, -ext, wallTop);
    return data;
  }

  function initGL() {
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      powerPreference: "high-performance",
    });
    if (!gl) throw new Error("WebGL2 wird nicht unterstützt.");
    state.gl = gl;

    let hdr = !!gl.getExtension("EXT_color_buffer_float");
    const probe = hdr ? createTarget(gl, 4, 4, true) : null;
    if (probe) destroyTarget(gl, probe);
    else hdr = false;

    const programs = {
      mesh: createProgram(gl, VS_MESH, FS_MESH),
      line: createProgram(gl, VS_LINE, FS_LINE),
      point: createProgram(gl, VS_POINT, FS_POINT),
      grid: createProgram(gl, VS_GRID, FS_GRID),
      bright: createProgram(gl, VS_FULLSCREEN, FS_BRIGHT),
      blur: createProgram(gl, VS_FULLSCREEN, FS_BLUR),
      composite: createProgram(gl, VS_FULLSCREEN, FS_COMPOSITE),
    };
    state.programs = programs;

    const emptyVao = gl.createVertexArray();
    const buffers = {
      emptyVao,
      mesh: gl.createBuffer(),
      line: gl.createBuffer(),
      point: gl.createBuffer(),
      grid: gl.createBuffer(),
    };
    buffers.meshVao = makeVAO(gl, buffers.mesh, [[0, 3], [1, 3], [2, 1]]);
    buffers.lineVao = makeVAO(gl, buffers.line, [[0, 3], [1, 3], [2, 3], [3, 1], [4, 1], [5, 1], [6, 2]]);
    buffers.pointVao = makeVAO(gl, buffers.point, [[0, 3], [1, 3], [2, 1]]);
    buffers.gridVao = makeVAO(gl, buffers.grid, [[0, 3], [1, 2]]);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.grid);
    gl.bufferData(gl.ARRAY_BUFFER, buildGridMesh(), gl.STATIC_DRAW);
    state.buffers = buffers;

    state.targets = { scene: null, bloomA: null, bloomB: null, hdr, w: 0, h: 0 };
    resizeGL();

    for (const name of ["point", "mesh", "line"]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name]);
      gl.bufferData(gl.ARRAY_BUFFER, 4, gl.DYNAMIC_DRAW);
    }
    return gl;
  }

  function allocateTargets(w, h) {
    const gl = state.gl;
    if (!gl) return;
    const t = state.targets;
    if (t.scene) destroyTarget(gl, t.scene);
    if (t.bloomA) destroyTarget(gl, t.bloomA);
    if (t.bloomB) destroyTarget(gl, t.bloomB);
    let scene = createTarget(gl, w, h, t.hdr);
    if (!scene && t.hdr) {
      t.hdr = false;
      scene = createTarget(gl, w, h, false);
    }
    const bw = Math.max(1, Math.ceil(w / 2));
    const bh = Math.max(1, Math.ceil(h / 2));
    t.scene = scene;
    t.bloomA = createTarget(gl, bw, bh, t.hdr);
    t.bloomB = createTarget(gl, bw, bh, t.hdr);
    t.w = w;
    t.h = h;
  }

  function resizeGL() {
    if (!state.gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    const w = Math.max(1, Math.round(window.innerWidth * dpr));
    const h = Math.max(1, Math.round(window.innerHeight * dpr));
    state.size = { w, h, dpr };
    if (canvas.width !== w || canvas.height !== h || !state.targets.scene) {
      canvas.width = w;
      canvas.height = h;
      allocateTargets(w, h);
    }
  }

  function makeUniformSetters(gl) {
    return {
      u1: (p, n, v) => { const l = p.uniforms[n]; if (l) gl.uniform1f(l, v); },
      u2: (p, n, a, b) => { const l = p.uniforms[n]; if (l) gl.uniform2f(l, a, b); },
      u3: (p, n, a, b, c) => { const l = p.uniforms[n]; if (l) gl.uniform3f(l, a, b, c); },
      um4: (p, n, m) => { const l = p.uniforms[n]; if (l) gl.uniformMatrix4fv(l, false, m); },
      utex: (p, n, unit, tex) => {
        const l = p.uniforms[n];
        if (l) {
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.uniform1i(l, unit);
        }
      },
    };
  }

  function cameraMatrices() {
    const cam = state.camera;
    const aspect = state.size.w / Math.max(state.size.h, 1);
    const cp = Math.cos(cam.pitch);
    const eye = [cam.dist * cp * Math.sin(cam.yaw), cam.dist * Math.sin(cam.pitch), cam.dist * cp * Math.cos(cam.yaw)];
    const view = mat4LookAt(eye, [0, 0, 0], [0, 1, 0]);
    const proj = mat4Perspective(FOV, aspect, 0.05, 80);
    return { view, proj, vp: mat4Mul(proj, view), eye, aspect, projScale: state.size.h / (2 * TAN_HALF_FOV) };
  }

  function renderFrame(cam) {
    const gl = state.gl;
    if (!gl || !state.targets || !state.targets.scene || !state.programs || !state.buffers) return;
    const U = makeUniformSetters(gl);
    const P = state.programs;
    const t = state.targets;
    const W = state.size.w, H = state.size.h, dpr = state.size.dpr;
    const layerT = state.S > 1 ? state.layerPos / (state.S - 1) : 0;
    const lc = layerColor(layerT);
    const presence = state.data ? 1 : 0;

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.scene.fbo);
    gl.viewport(0, 0, t.scene.w, t.scene.h);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);

    const projScale = t.scene.h / (2 * TAN_HALF_FOV);
    const phase = state.phase;

    if (state.data) {
      gl.useProgram(P.grid.program);
      U.um4(P.grid, "uVP", cam.vp);
      U.um4(P.grid, "uView", cam.view);
      U.u3(P.grid, "uColor", 0.36, 0.72, 0.78);
      gl.bindVertexArray(state.buffers.gridVao.vao);
      U.u1(P.grid, "uCell", 0.5);
      U.u1(P.grid, "uOpacity", 0.30);
      U.u1(P.grid, "uFadeNear", 0.45);
      U.u1(P.grid, "uFadeFar", 3.05);
      U.u1(P.grid, "uAxisBoost", 0.72);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      U.u1(P.grid, "uOpacity", 0.13);
      U.u1(P.grid, "uFadeNear", 0.25);
      U.u1(P.grid, "uFadeFar", 2.85);
      U.u1(P.grid, "uAxisBoost", 0.34);
      gl.drawArrays(gl.TRIANGLES, 6, 6);

      const hover = state.hover >= 0 ? state.hover : -1;

      if (state.toggles.surface && state.meshCount > 0) {
        gl.useProgram(P.mesh.program);
        U.um4(P.mesh, "uVP", cam.vp);
        U.um4(P.mesh, "uView", cam.view);
        U.u1(P.mesh, "uTime", state.time);
        U.u1(P.mesh, "uTide", state.tideMix);
        U.u1(P.mesh, "uPhase", phase);
        U.u3(P.mesh, "uLayerColor", lc[0], lc[1], lc[2]);
        U.u1(P.mesh, "uOpacity", 0.026);
        gl.bindVertexArray(state.buffers.meshVao.vao);
        gl.drawArrays(gl.TRIANGLES, 0, state.meshCount);
      }

      if (state.toggles.edges && state.lineCount > 0) {
        gl.useProgram(P.line.program);
        U.um4(P.line, "uVP", cam.vp);
        U.um4(P.line, "uView", cam.view);
        U.u1(P.line, "uTime", state.time);
        U.u1(P.line, "uTide", state.tideMix);
        U.u1(P.line, "uPhase", phase);
        U.u2(P.line, "uResolution", t.scene.w, t.scene.h);
        U.u1(P.line, "uWidth", 1.10 * dpr);
        U.u1(P.line, "uHover", hover);
        U.u3(P.line, "uLayerColor", lc[0], lc[1], lc[2]);
        U.u1(P.line, "uOpacity", 0.46);
        gl.bindVertexArray(state.buffers.lineVao.vao);
        gl.drawArrays(gl.TRIANGLES, 0, state.lineCount);
      }

      gl.useProgram(P.point.program);
      U.um4(P.point, "uVP", cam.vp);
      U.um4(P.point, "uView", cam.view);
      U.u1(P.point, "uTime", state.time);
      U.u1(P.point, "uTide", state.tideMix);
      U.u1(P.point, "uPhase", phase);
      U.u1(P.point, "uProjScale", projScale);
      U.u1(P.point, "uHover", hover);
      U.u1(P.point, "uDpr", dpr);
      gl.bindVertexArray(state.buffers.pointVao.vao);
      gl.drawArrays(gl.POINTS, 0, state.T);
    }

    gl.disable(gl.BLEND);
    gl.bindVertexArray(state.buffers.emptyVao);

    const bw = t.bloomA.w, bh = t.bloomA.h;
    gl.useProgram(P.bright.program);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.bloomA.fbo);
    gl.viewport(0, 0, bw, bh);
    U.utex(P.bright, "uTex", 0, t.scene.tex);
    U.u1(P.bright, "uThreshold", 0.66);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const blurPass = (src, dst, dx, dy, radius) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, bw, bh);
      gl.useProgram(P.blur.program);
      U.utex(P.blur, "uTex", 0, src.tex);
      U.u2(P.blur, "uDir", (dx * radius) / bw, (dy * radius) / bh);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    blurPass(t.bloomA, t.bloomB, 1, 0, 1.0);
    blurPass(t.bloomB, t.bloomA, 0, 1, 1.0);
    blurPass(t.bloomA, t.bloomB, 1, 0, 1.8);
    blurPass(t.bloomB, t.bloomA, 0, 1, 1.8);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.useProgram(P.composite.program);
    U.utex(P.composite, "uScene", 0, t.scene.tex);
    U.utex(P.composite, "uBloom", 1, t.bloomA.tex);
    U.u2(P.composite, "uRes", W, H);
    U.u1(P.composite, "uTime", state.time);
    U.u1(P.composite, "uAspect", W / H);
    U.u1(P.composite, "uBloomStrength", 0.46);
    U.u1(P.composite, "uPresence", presence);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }
