  const TIDE_GLSL = `
uniform float uTime;
uniform float uTide;
uniform float uPhase;
vec3 tide(vec3 p) {
  float wing = smoothstep(0.05, 1.15, abs(p.x));
  p.y += uTide * (0.026 + 0.075 * wing) * sin(p.x * 2.2 + p.z * 1.7 + uTime * 0.85 + uPhase);
  p.z += uTide * 0.035 * sin(p.x * 1.5 - uTime * 0.55 + uPhase * 0.6);
  p.x += uTide * 0.018 * cos(p.z * 2.0 + p.y * 1.3 + uTime * 0.45);
  return p;
}`;

  const VS_FULLSCREEN = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  const VS_MESH = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aFade;
uniform mat4 uVP;
uniform mat4 uView;
${TIDE_GLSL}
out vec3 vColor;
out vec3 vPos;
out float vFade;
out float vDepth;
void main() {
  vec3 p = tide(aPos);
  vec4 viewPos = uView * vec4(p, 1.0);
  vDepth = -viewPos.z;
  gl_Position = uVP * vec4(p, 1.0);
  vColor = aColor;
  vPos = p;
  vFade = aFade;
}`;

  const FS_MESH = `#version 300 es
precision highp float;
in vec3 vColor;
in vec3 vPos;
in float vFade;
in float vDepth;
uniform vec3 uLayerColor;
uniform float uOpacity;
uniform float uTime;
out vec4 outColor;
void main() {
  vec3 col = mix(vColor, uLayerColor, 0.28);
  float fog = 1.0 - 0.46 * smoothstep(4.0, 11.0, vDepth);
  float near = 1.0 + 0.22 * (1.0 - smoothstep(3.2, 8.0, vDepth));
  float sheen = 0.84 + 0.16 * sin(vPos.x * 2.1 - vPos.z * 1.4 + vPos.y * 1.3 + uTime * 0.75);
  float a = vFade * uOpacity * fog * near * sheen;
  outColor = vec4(col * a, a);
}`;

  const VS_LINE = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosA;
layout(location = 1) in vec3 aPosB;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aFade;
layout(location = 4) in float aT;
layout(location = 5) in float aSide;
layout(location = 6) in vec2 aTok;
uniform mat4 uVP;
uniform mat4 uView;
uniform vec2 uResolution;
uniform float uWidth;
uniform float uHover;
${TIDE_GLSL}
out vec3 vColor;
out float vFade;
out float vCross;
out float vDepth;
out float vHover;
void main() {
  vec3 pa = tide(aPosA);
  vec3 pb = tide(aPosB);
  vec4 ca = uVP * vec4(pa, 1.0);
  vec4 cb = uVP * vec4(pb, 1.0);
  vec2 na = ca.xy / ca.w;
  vec2 nb = cb.xy / cb.w;
  vec2 dir = (nb - na) * uResolution;
  float len = length(dir);
  dir = len > 1e-5 ? dir / len : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  vec4 clip = mix(ca, cb, aT);
  clip.xy += nrm * (2.0 / uResolution) * aSide * uWidth * clip.w;
  gl_Position = clip;
  vec4 vp = uView * vec4(mix(pa, pb, aT), 1.0);
  vDepth = -vp.z;
  vColor = aColor;
  vFade = aFade;
  vCross = aSide;
  vHover = (abs(aTok.x - uHover) < 0.5 || abs(aTok.y - uHover) < 0.5) ? 1.0 : 0.0;
}`;

  const FS_LINE = `#version 300 es
precision highp float;
in vec3 vColor;
in float vFade;
in float vCross;
in float vDepth;
in float vHover;
uniform float uOpacity;
uniform vec3 uLayerColor;
out vec4 outColor;
void main() {
  float c = clamp(vCross, -1.0, 1.0);
  float core = exp(-c * c * 4.2);
  float halo = exp(-c * c * 1.55) * 0.32;
  float fog = 1.0 - 0.52 * smoothstep(4.0, 11.0, vDepth);
  vec3 col = mix(vColor, uLayerColor, 0.18);
  col = mix(col, vec3(1.0, 0.97, 0.9), vHover * 0.42);
  float a = vFade * (core + halo) * (1.0 + vHover * 0.85) * uOpacity * fog;
  outColor = vec4(col * a, a);
}`;

  const VS_POINT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aIndex;
uniform mat4 uVP;
uniform mat4 uView;
uniform float uProjScale;
uniform float uHover;
uniform float uDpr;
${TIDE_GLSL}
out vec3 vColor;
out float vDepth;
out float vHover;
void main() {
  vec3 p = tide(aPos);
  vec4 viewPos = uView * vec4(p, 1.0);
  float depth = max(-viewPos.z, 0.1);
  gl_Position = uVP * vec4(p, 1.0);
  float hov = abs(aIndex - uHover) < 0.5 ? 1.0 : 0.0;
  vHover = hov;
  float base = 0.054 * uProjScale / depth;
  gl_PointSize = clamp(base * (1.0 + hov * 0.42), 7.0 * uDpr, 74.0 * uDpr);
  vColor = mix(aColor, vec3(1.0, 0.97, 0.9), hov * 0.36);
  vDepth = depth;
}`;

  const FS_POINT = `#version 300 es
precision highp float;
in vec3 vColor;
in float vDepth;
in float vHover;
out vec4 outColor;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r = length(q);
  if (r > 1.0) discard;
  float core = smoothstep(0.46, 0.12, r);
  float halo = exp(-r * r * 3.4) * 0.36;
  float ring = smoothstep(0.12, 0.0, abs(r - 0.56)) * 0.52;
  float fog = 1.0 - 0.42 * smoothstep(4.0, 11.0, vDepth);
  float a = (core * core * 1.0 + halo + (ring + core * 0.35) * vHover) * fog;
  outColor = vec4(vColor * a * 0.98, a);
}`;

  const VS_GRID = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aCoord;
uniform mat4 uVP;
uniform mat4 uView;
out vec2 vCoord;
out float vDepth;
void main() {
  vec4 vp = uView * vec4(aPos, 1.0);
  vDepth = -vp.z;
  vCoord = aCoord;
  gl_Position = uVP * vec4(aPos, 1.0);
}`;

  const FS_GRID = `#version 300 es
precision highp float;
in vec2 vCoord;
in float vDepth;
uniform vec3 uColor;
uniform float uOpacity;
uniform float uCell;
uniform float uFadeNear;
uniform float uFadeFar;
uniform float uAxisBoost;
out vec4 outColor;
float gridMask(vec2 p, float cell, float widthPx) {
  vec2 g = p / cell;
  vec2 fw = max(fwidth(g), vec2(1e-6));
  vec2 d = abs(fract(g - 0.5) - 0.5) / fw;
  float line = min(d.x, d.y);
  return 1.0 - smoothstep(0.0, widthPx, line);
}
float axisMask(vec2 p, float widthPx) {
  vec2 fw = max(fwidth(p), vec2(1e-6));
  vec2 d = abs(p) / fw;
  return 1.0 - smoothstep(0.0, widthPx, min(d.x, d.y));
}
void main() {
  float fine = gridMask(vCoord, uCell, 1.05);
  float major = gridMask(vCoord, uCell * 4.0, 1.35) * 0.52;
  float axes = axisMask(vCoord, 1.55) * uAxisBoost;
  float fade = smoothstep(uFadeFar, uFadeNear, length(vCoord));
  float depthFade = 1.0 - 0.30 * smoothstep(5.0, 12.0, vDepth);
  float line = max(fine * 0.70, max(major, axes));
  float a = line * fade * depthFade * uOpacity;
  outColor = vec4(uColor * a, a);
}`;

  const FS_BRIGHT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform float uThreshold;
out vec4 outColor;
void main() {
  vec3 c = texture(uTex, vUv).rgb;
  float l = max(c.r, max(c.g, c.b));
  float k = max(l - uThreshold, 0.0) / max(l, 1e-5);
  outColor = vec4(c * k, 1.0);
}`;

  const FS_BLUR = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 outColor;
void main() {
  vec3 c = texture(uTex, vUv).rgb * 0.227027;
  c += (texture(uTex, vUv + uDir * 1.384615).rgb + texture(uTex, vUv - uDir * 1.384615).rgb) * 0.316216;
  c += (texture(uTex, vUv + uDir * 3.230769).rgb + texture(uTex, vUv - uDir * 3.230769).rgb) * 0.070270;
  outColor = vec4(c, 1.0);
}`;

  const FS_COMPOSITE = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform vec2 uRes;
uniform float uTime;
uniform float uAspect;
uniform float uBloomStrength;
uniform float uPresence;
out vec4 outColor;
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
void main() {
  vec2 uv = vUv;
  vec2 q = (uv - 0.5) * vec2(uAspect, 1.0);
  float r = length(q);
  vec3 bg = mix(vec3(0.0008, 0.0019, 0.0040), vec3(0.0050, 0.0165, 0.0290), smoothstep(0.92, 0.0, r));
  vec2 c = (uv - vec2(0.50, 0.54)) * vec2(uAspect, 1.0);
  bg += vec3(0.0065, 0.0205, 0.0320) * exp(-dot(c, c) * 5.2);
  bg += vec3(0.0022, 0.0060, 0.0095) * smoothstep(0.15, 0.95, uv.y);
  vec3 scene = texture(uScene, uv).rgb;
  vec3 bloom = texture(uBloom, uv).rgb;
  vec3 col = bg + scene * uPresence + bloom * uBloomStrength;
  col *= 1.0 - 0.58 * smoothstep(0.40, 1.06, r);
  float grain = (hash21(uv * uRes + uTime * 37.0) - 0.5);
  col += grain * 0.0045;
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  col = clamp(col, 0.0, 1.0);
  col = pow(col, vec3(1.0 / 2.2));
  outColor = vec4(col, 1.0);
}`;
