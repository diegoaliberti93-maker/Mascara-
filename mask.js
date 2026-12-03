// Máscara de personaje: pega la cara de una foto sobre la cara en vivo, con WebGL.
// La malla se arma una sola vez con los puntos de la foto (triangulación de Delaunay)
// y en cada cuadro se deforma siguiendo los 478 puntos de la cara de la cámara.

// Contorno interno de los labios: los triángulos que solo usan estos puntos tapan la boca
// abierta, así que se descartan y se ve la boca real.
const INNER_LIPS = new Set([78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]);

export function delaunay(pts) {
  const n = pts.length;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of pts) { minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); }
  const d = Math.max(maxX - minX, maxY - minY) * 20, mx = (minX + maxX) / 2, my = (minY + maxY) / 2;
  const P = pts.concat([[mx - d, my - d], [mx, my + d], [mx + d, my - d]]);
  const circ = (a, b, c) => {
    const [ax, ay] = P[a], [bx, by] = P[b], [cx, cy] = P[c];
    const D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if (Math.abs(D) < 1e-12) return { x: 0, y: 0, r2: Infinity };
    const a2 = ax * ax + ay * ay, b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
    const x = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / D;
    const y = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / D;
    return { x, y, r2: (ax - x) ** 2 + (ay - y) ** 2 };
  };
  let tris = [{ v: [n, n + 1, n + 2], c: circ(n, n + 1, n + 2) }];
  for (let i = 0; i < n; i++) {
    const [px, py] = P[i];
    const bad = [], keep = [];
    for (const t of tris) ((px - t.c.x) ** 2 + (py - t.c.y) ** 2 < t.c.r2 ? bad : keep).push(t);
    const edges = new Map();
    for (const t of bad) for (let k = 0; k < 3; k++) {
      const a = t.v[k], b = t.v[(k + 1) % 3], key = a < b ? a + "_" + b : b + "_" + a;
      edges.set(key, edges.has(key) ? null : [a, b]);
    }
    for (const e of edges.values()) if (e) keep.push({ v: [e[0], e[1], i], c: circ(e[0], e[1], i) });
    tris = keep;
  }
  return tris.filter(t => t.v.every(v => v < n)).map(t => t.v);
}

const VS_BG = `attribute vec2 p; varying vec2 uv; uniform vec4 crop; uniform float mirror;
void main(){ vec2 t = p*0.5+0.5; t.y = 1.0-t.y; float x = mirror>0.5 ? 1.0-t.x : t.x;
uv = crop.xy + vec2(x, t.y)*crop.zw; gl_Position = vec4(p,0.0,1.0);}`;
const FS_BG = `precision mediump float; varying vec2 uv; uniform sampler2D tex;
void main(){ gl_FragColor = texture2D(tex, uv); }`;
const VS_MESH = `attribute vec3 pos; attribute vec2 tuv; attribute float a; varying vec2 uv; varying float al;
uniform vec4 crop; uniform float mirror;
void main(){ vec2 s = (pos.xy - crop.xy)/crop.zw; float x = mirror>0.5 ? 1.0-s.x : s.x;
uv = tuv; al = a; gl_Position = vec4(x*2.0-1.0, 1.0-s.y*2.0, clamp(pos.z*2.0,-0.99,0.99), 1.0);}`;
const FS_MESH = `precision mediump float; varying vec2 uv; varying float al; uniform sampler2D tex;
uniform vec3 gain; uniform float opacity;
void main(){ vec4 c = texture2D(tex, uv); gl_FragColor = vec4(clamp(c.rgb*gain,0.0,1.0), al*opacity); }`;

function program(gl, vs, fs) {
  const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}
function texture(gl) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
    gl.texParameteri(gl.TEXTURE_2D, k, v);
  return t;
}

// Promedio de color en los puntos de la cara (para igualar el tono de piel con la luz real).
export function faceMeanColor(source, lm, w, h, scratch) {
  const cw = 160, ch = Math.max(1, Math.round(160 * h / w));
  scratch.width = cw; scratch.height = ch;
  const c = scratch.getContext("2d", { willReadFrequently: true });
  c.drawImage(source, 0, 0, cw, ch);
  const data = c.getImageData(0, 0, cw, ch).data;
  let r = 0, g = 0, b = 0, k = 0;
  for (let i = 0; i < 468; i += 2) {
    const x = Math.round(lm[i].x * (cw - 1)), y = Math.round(lm[i].y * (ch - 1));
    if (x < 0 || y < 0 || x >= cw || y >= ch) continue;
    const o = (y * cw + x) * 4; r += data[o]; g += data[o + 1]; b += data[o + 2]; k++;
  }
  return k ? [r / k, g / k, b / k] : null;
}

export class MaskRenderer {
  constructor(canvas, ovalIdx) {
    const gl = canvas.getContext("webgl", { alpha: false, antialias: true, preserveDrawingBuffer: false });
    if (!gl) throw new Error("Este navegador no tiene WebGL");
    this.gl = gl; this.canvas = canvas; this.oval = new Set(ovalIdx);
    this.bg = program(gl, VS_BG, FS_BG); this.mesh = program(gl, VS_MESH, FS_MESH);
    this.quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.videoTex = texture(gl); this.charTex = texture(gl);
    this.posBuf = gl.createBuffer(); this.uvBuf = gl.createBuffer(); this.aBuf = gl.createBuffer(); this.idxBuf = gl.createBuffer();
    this.count = 0; this.opacity = 1; this.gain = [1, 1, 1]; this.mirror = true;
  }

  // Prepara la malla a partir de la foto del personaje y sus puntos de cara.
  setCharacter(img, lm) {
    const gl = this.gl;
    const pts = lm.map(p => [p.x * img.width, p.y * img.height]);
    const tris = delaunay(pts).filter(t => !t.every(v => INNER_LIPS.has(v)));
    // Borde suave: el contorno es transparente y el anillo siguiente, semitransparente.
    const alpha = new Float32Array(lm.length).fill(1);
    const nearOval = new Set();
    for (const t of tris) if (t.some(v => this.oval.has(v))) t.forEach(v => nearOval.add(v));
    nearOval.forEach(v => alpha[v] = 0.75);
    this.oval.forEach(v => alpha[v] = 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lm.flatMap(p => [p.x, p.y])), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.aBuf); gl.bufferData(gl.ARRAY_BUFFER, alpha, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(tris.flat()), gl.STATIC_DRAW);
    this.count = tris.length * 3; this.nPts = lm.length;
    gl.bindTexture(gl.TEXTURE_2D, this.charTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
    this.hasChar = true;
  }
  clearCharacter() { this.hasChar = false; }

  // Recorte "cover" del video para llenar el canvas sin deformar.
  crop(vw, vh) {
    const cw = this.canvas.width, ch = this.canvas.height;
    const s = Math.max(cw / vw, ch / vh), w = cw / (vw * s), h = ch / (vh * s);
    return [(1 - w) / 2, (1 - h) / 2, w, h];
  }

  render(video, lm) {
    const gl = this.gl, vw = video.videoWidth, vh = video.videoHeight;
    if (!vw) return;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    const crop = this.crop(vw, vh);
    gl.useProgram(this.bg);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
    gl.uniform1i(gl.getUniformLocation(this.bg, "tex"), 0);
    gl.uniform4fv(gl.getUniformLocation(this.bg, "crop"), crop);
    gl.uniform1f(gl.getUniformLocation(this.bg, "mirror"), this.mirror ? 1 : 0);
    const lp = gl.getAttribLocation(this.bg, "p");
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad); gl.enableVertexAttribArray(lp);
    gl.vertexAttribPointer(lp, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.disableVertexAttribArray(lp);
    if (!lm || !this.hasChar || this.opacity <= 0) return;

    gl.useProgram(this.mesh);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.clear(gl.DEPTH_BUFFER_BIT);
    const pos = new Float32Array(this.nPts * 3);
    for (let i = 0; i < this.nPts; i++) { const p = lm[i]; pos[i * 3] = p.x; pos[i * 3 + 1] = p.y; pos[i * 3 + 2] = p.z; }
    gl.bindTexture(gl.TEXTURE_2D, this.charTex);
    gl.uniform1i(gl.getUniformLocation(this.mesh, "tex"), 0);
    gl.uniform4fv(gl.getUniformLocation(this.mesh, "crop"), crop);
    gl.uniform1f(gl.getUniformLocation(this.mesh, "mirror"), this.mirror ? 1 : 0);
    gl.uniform3fv(gl.getUniformLocation(this.mesh, "gain"), this.gain);
    gl.uniform1f(gl.getUniformLocation(this.mesh, "opacity"), this.opacity);
    const attr = (name, buf, size, data) => {
      const l = gl.getAttribLocation(this.mesh, name); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0); return l;
    };
    const ls = [attr("pos", this.posBuf, 3, pos), attr("tuv", this.uvBuf, 2), attr("a", this.aBuf, 1)];
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_SHORT, 0);
    ls.forEach(l => gl.disableVertexAttribArray(l));
  }
}
