const S = 24;
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
function percentileLinear(sorted, p) {
const n = sorted.length;
if (n === 0) return 0;
const pos = (n - 1) * p / 100;
const i = Math.floor(pos);
const f = pos - i;
return i + 1 < n ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}
function median(arr) {
const s = Float64Array.from(arr).sort();
return percentileLinear(s, 50);
}
function deq(x) {
if (Array.isArray(x)) return { v: Float64Array.from(x.flat()), cols: Array.isArray(x[0]) ? x[0].length : x.length };
const bin = atob(x.q), u = new Uint8Array(bin.length);
for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
const q = (x.bits || 8) === 8 ? new Int8Array(u.buffer) : new Int16Array(u.buffer);
const v = new Float64Array(q.length);
for (let i = 0; i < q.length; i++) v[i] = q[i] * x.s;
return { v, cols: x.shape[x.shape.length - 1] };
}
export function preparerModele(m) {
if (m._prep) return m;
m._prep = m.layers.map(l => { const W = deq(l.W); return { W: W.v, cols: W.cols, b: deq(l.b).v }; });
return m;
}
function mlp(m, x, act) {
const layers = preparerModele(m)._prep;
let h = x;
const hidden = [];
for (let l = 0; l < layers.length; l++) {
const { W, b, cols } = layers[l];
const out = new Float64Array(b.length);
for (let j = 0; j < b.length; j++) out[j] = b[j];
for (let i = 0; i < h.length; i++) {
const hi = h[i];
if (hi === 0) continue;
const o = i * cols;
for (let j = 0; j < cols; j++) out[j] += hi * W[o + j];
}
if (l < layers.length - 1) {
for (let j = 0; j < out.length; j++) out[j] = act === 'tanh' ? Math.tanh(out[j]) : Math.max(0, out[j]);
hidden.push(out);
}
h = out;
}
return { out: h, hidden: hidden[hidden.length - 1] };
}
function softmax(z) {
let m = -Infinity;
for (const v of z) if (v > m) m = v;
let s = 0;
const p = new Float64Array(z.length);
for (let i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] - m); s += p[i]; }
for (let i = 0; i < z.length; i++) p[i] /= s;
return p;
}
export async function chargerModeles(urlSymboles = 'model_symboles_mini.json', urlCouleurs = 'model_couleurs_mini.json') {
const [s, c] = await Promise.all([fetch(urlSymboles).then(r => r.json()), fetch(urlCouleurs).then(r => r.json())]);
return { symboles: preparerModele(s), couleurs: preparerModele(c) };
}
export function niveauxDeGris(imageData, rect) {
const { x = 0, y = 0, w = imageData.width, h = imageData.height } = rect || {};
const out = new Float32Array(w * h);
const d = imageData.data, W = imageData.width;
for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
const k = ((y + j) * W + (x + i)) * 4;
out[j * w + i] = 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2];
}
return { data: out, w, h };
}
function sub(g, x0, x1) {
const w = x1 - x0, out = new Float32Array(w * g.h);
for (let j = 0; j < g.h; j++) for (let i = 0; i < w; i++) out[j * w + i] = g.data[j * g.w + x0 + i];
return { data: out, w, h: g.h };
}
function inkMap(g) {
const s = Float32Array.from(g.data).sort();
const n = s.length;
const lo = s[Math.floor((n - 1) * 0.01)], hi = s[Math.floor((n - 1) * 0.90)];
if (hi - lo < 20) return null;
const ink = new Float32Array(n);
for (let i = 0; i < n; i++) ink[i] = clamp((hi - g.data[i]) / (hi - lo), 0, 1);
return ink;
}
function bilinearZero(img, side, y, x) {
if (x < 0 || y < 0 || x > side - 1 || y > side - 1) return 0;
const x0 = Math.floor(x), y0 = Math.floor(y);
const x1 = Math.min(x0 + 1, side - 1), y1 = Math.min(y0 + 1, side - 1);
const fx = x - x0, fy = y - y0;
return img[y0 * side + x0] * (1 - fx) * (1 - fy) + img[y0 * side + x1] * fx * (1 - fy)
+ img[y1 * side + x0] * (1 - fx) * fy + img[y1 * side + x1] * fx * fy;
}
export function pretraiter(g) {
const ink = inkMap(g);
if (!ink) return null;
let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1;
for (let j = 0; j < g.h; j++) for (let i = 0; i < g.w; i++) if (ink[j * g.w + i] > 0.5) {
if (j < y0) y0 = j; if (j > y1) y1 = j; if (i < x0) x0 = i; if (i > x1) x1 = i;
}
if (y1 < 0) return null;
const h = y1 - y0 + 1, w = x1 - x0 + 1;
const side = Math.max(h, w) + 2;
const sq = new Float32Array(side * side);
const oy = Math.floor((side - h) / 2), ox = Math.floor((side - w) / 2);
for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) sq[(oy + j) * side + ox + i] = ink[(y0 + j) * g.w + x0 + i];
const k = 3, step = side / S;
const v = new Float64Array(S * S + 2);
let mean = 0;
for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
let acc = 0;
for (let a = 0; a < k; a++) for (let b = 0; b < k; b++)
acc += bilinearZero(sq, side, (i * k + a + 0.5) / k * step - 0.5, (j * k + b + 0.5) / k * step - 0.5);
v[i * S + j] = acc / (k * k);
mean += v[i * S + j];
}
v[S * S] = clamp(Math.log(h / w), -2, 2) / 2;
v[S * S + 1] = (mean / (S * S)) * 2;
return v;
}
export function segmenter(g) {
const ink = inkMap(g);
if (!ink) return [];
const cols = new Array(g.w).fill(false);
for (let j = 0; j < g.h; j++) for (let i = 0; i < g.w; i++) if (ink[j * g.w + i] > 0.5) cols[i] = true;
const parts = [];
let start = -1;
for (let x = 0; x <= g.w; x++) {
const c = x < g.w && cols[x];
if (c && start < 0) start = x;
else if (!c && start >= 0) { parts.push([start, x]); start = -1; }
}
return parts.map(([a, b]) => sub(g, Math.max(0, a - 1), Math.min(g.w, b + 1)));
}
function pointDeCoupe(g) {
const ink = inkMap(g);
if (!ink) return null;
let ya = Infinity, yb = -1, xa = Infinity, xb = -1;
const prof = new Float64Array(g.w);
for (let j = 0; j < g.h; j++) for (let i = 0; i < g.w; i++) {
const v = ink[j * g.w + i];
if (v > 0.5) { if (j < ya) ya = j; if (j > yb) yb = j; if (i < xa) xa = i; if (i > xb) xb = i; }
if (v > 0.3) prof[i] += v;
}
if (xb < 0) return null;
const hgt = yb - ya + 1, a = xa, wd = xb + 1 - xa;
if (wd < 0.8 * hgt || wd < 6) return null;
const lo = a + Math.floor(wd * 0.25), hi = a + Math.ceil(wd * 0.75);
let best = lo;
for (let x = lo; x < hi; x++) if (prof[x] < prof[best]) best = x;
return best;
}
function edgeSample(g, y, x) {
y = clamp(y, 0, g.h - 1); x = clamp(x, 0, g.w - 1);
const x0 = Math.floor(x), y0 = Math.floor(y);
const x1 = Math.min(x0 + 1, g.w - 1), y1 = Math.min(y0 + 1, g.h - 1);
const fx = x - x0, fy = y - y0, d = g.data, w = g.w;
return d[y0 * w + x0] * (1 - fx) * (1 - fy) + d[y0 * w + x1] * fx * (1 - fy)
+ d[y1 * w + x0] * (1 - fx) * fy + d[y1 * w + x1] * fx * fy;
}
function warp(g, angleDeg, scale, dx, dy) {
const cy = (g.h - 1) / 2, cx = (g.w - 1) / 2;
const a = angleDeg * Math.PI / 180, ca = Math.cos(a) / scale, sa = Math.sin(a) / scale;
const out = new Float32Array(g.w * g.h);
for (let j = 0; j < g.h; j++) for (let i = 0; i < g.w; i++) {
const X = i - cx - dx, Y = j - cy - dy;
out[j * g.w + i] = edgeSample(g, sa * X + ca * Y + cy, ca * X - sa * Y + cx);
}
return { data: out, w: g.w, h: g.h };
}
function blur(g) {
const { w, h, data } = g;
const at = (j, i) => data[clamp(j, 0, h - 1) * w + clamp(i, 0, w - 1)];
const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) tmp[j * w + i] = (at(j, i - 1) + 2 * at(j, i) + at(j, i + 1)) / 4;
const at2 = (j, i) => tmp[clamp(j, 0, h - 1) * w + i];
for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) out[j * w + i] = (at2(j - 1, i) + 2 * at2(j, i) + at2(j + 1, i)) / 4;
return { data: out, w, h };
}
function variantesSymbole(g) {
return [g, warp(g, 0, 1, 1, 1), warp(g, 4, 1.06, 0, 0), blur(warp(g, -3, 0.95, -1, 0))];
}
const groupe = (m, c) => (m.groups && m.groups[c]) || c;
function passeSymbole(m, g) {
let v = pretraiter(g);
if (!v) return null;
if (m.pool === 2) {
const p = new Float64Array(146);
for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++)
p[i * 12 + j] = (v[2 * i * S + 2 * j] + v[2 * i * S + 2 * j + 1] + v[(2 * i + 1) * S + 2 * j] + v[(2 * i + 1) * S + 2 * j + 1]) / 4;
p[144] = v[S * S]; p[145] = v[S * S + 1];
v = p;
}
const { out, hidden } = mlp(m, v, 'relu');
return { p: softmax(out), emb: hidden };
}
export function reconnaitreSymbole(m, g, seuil = m.threshold) {
const passes = variantesSymbole(g).map(v => passeSymbole(m, v)).filter(Boolean);
if (!passes.length) return { statut: 'vide', symbole: null, confiance: 0, top3: [], embedding: null };
const n = m.classes.length, pm = new Float64Array(n), emb = new Float64Array(passes[0].emb.length);
for (const { p, emb: e } of passes) {
for (let i = 0; i < n; i++) pm[i] += p[i] / passes.length;
for (let i = 0; i < e.length; i++) emb[i] += e[i] / passes.length;
}
const order = [...pm.keys()].sort((a, b) => pm[b] - pm[a]);
const best = m.classes[order[0]], gb = groupe(m, best);
let gp = 0;
for (let i = 0; i < n; i++) if (groupe(m, m.classes[i]) === gb) gp += pm[i];
let votes = 0;
for (const { p } of passes) {
let k = 0;
for (let i = 1; i < n; i++) if (p[i] > p[k]) k = i;
if (groupe(m, m.classes[k]) === gb) votes++;
}
let norm = 0;
for (const x of emb) norm += x * x;
norm = Math.sqrt(norm) || 1;
for (let i = 0; i < emb.length; i++) emb[i] /= norm;
const top3 = order.slice(0, 3).map(i => ({ symbole: m.classes[i], p: pm[i] }));
const ok = votes >= 3 && gp >= seuil;
return { statut: ok ? 'ok' : 'incertain', symbole: best, confiance: gp, votes, top3, embedding: emb };
}
function lireBloc(m, g, depth) {
const r = reconnaitreSymbole(m, g);
if (r.statut === 'vide') return [];
const cut = depth < 3 ? pointDeCoupe(g) : null;
if (cut !== null) {
const left = lireBloc(m, sub(g, 0, cut + 1), depth + 1);
const right = lireBloc(m, sub(g, cut, g.w), depth + 1);
if (left.length && right.length) {
const ms = Math.min(...left.concat(right).map(x => x.confiance));
if (ms > r.confiance) return left.concat(right);
}
}
return [r];
}
export function reconnaitreCode(m, g, lexique = []) {
const parts = [];
for (const p of segmenter(g)) parts.push(...lireBloc(m, p, 0));
for (const r of parts) {
if (r.statut === 'ok' || !lexique.length) continue;
const hit = chercherLexique(lexique, r.embedding);
if (hit && hit.similarite >= 0.92) Object.assign(r, { statut: 'ok', symbole: hit.symbole, source: 'lexique', confiance: hit.similarite });
}
const ok = parts.length > 0 && parts.every(r => r.statut === 'ok');
return { statut: ok ? 'ok' : 'incertain', texte: parts.map(r => r.symbole).join(''), symboles: parts };
}
export function chercherLexique(lexique, emb) {
let best = null;
for (const e of lexique) {
const v = typeof e.embedding === 'string' ? decoderEmbedding(e.embedding) : e.embedding;
let s = 0;
for (let i = 0; i < v.length; i++) s += v[i] * emb[i];
if (!best || s > best.similarite) best = { symbole: e.symbole, similarite: s };
}
return best;
}
export function encoderEmbedding(emb) {
const b = new Uint8Array(emb.length);
for (let i = 0; i < emb.length; i++) b[i] = clamp(Math.round(emb[i] * 127), -127, 127) & 255;
let s = '';
for (const x of b) s += String.fromCharCode(x);
return btoa(s);
}
export function decoderEmbedding(txt) {
const s = atob(txt), v = new Float64Array(s.length);
for (let i = 0; i < s.length; i++) { const x = s.charCodeAt(i); v[i] = (x > 127 ? x - 256 : x) / 127; }
let n = 0;
for (const x of v) n += x * x;
n = Math.sqrt(n) || 1;
return v.map(x => x / n);
}
const M_SRGB = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]];
const D65 = [0.95047, 1.0, 1.08883];
const srgbToLin = c => { c = clamp(c, 0, 1); return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
function linToLab(lin) {
const f = [0, 1, 2].map(i => {
const t = (M_SRGB[i][0] * lin[0] + M_SRGB[i][1] * lin[1] + M_SRGB[i][2] * lin[2]) / D65[i];
return t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116;
});
return [116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])];
}
export function hexVersLab(hex) {
const h = hex.replace('#', '');
return linToLab([0, 2, 4].map(i => srgbToLin(parseInt(h.slice(i, i + 2), 16) / 255)));
}
export function deltaE2000(l1, l2) {
const rad = Math.PI / 180, [L1, a1, b1] = l1, [L2, a2, b2] = l2;
const C1 = Math.hypot(a1, b1), C2 = Math.hypot(a2, b2), Cm = (C1 + C2) / 2;
const G = 0.5 * (1 - Math.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)));
const a1p = a1 * (1 + G), a2p = a2 * (1 + G);
const C1p = Math.hypot(a1p, b1), C2p = Math.hypot(a2p, b2);
const h1p = ((Math.atan2(b1, a1p) / rad) % 360 + 360) % 360, h2p = ((Math.atan2(b2, a2p) / rad) % 360 + 360) % 360;
const dLp = L2 - L1, dCp = C2p - C1p;
let dh = h2p - h1p;
if (dh > 180) dh -= 360; else if (dh < -180) dh += 360;
if (C1p * C2p === 0) dh = 0;
const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin(dh * rad / 2);
const Lm = (L1 + L2) / 2, Cmp = (C1p + C2p) / 2, hs = h1p + h2p;
let hm;
if (C1p * C2p === 0) hm = hs;
else if (Math.abs(h1p - h2p) > 180) hm = hs < 360 ? (hs + 360) / 2 : (hs - 360) / 2;
else hm = hs / 2;
const T = 1 - 0.17 * Math.cos((hm - 30) * rad) + 0.24 * Math.cos(2 * hm * rad) + 0.32 * Math.cos((3 * hm + 6) * rad) - 0.20 * Math.cos((4 * hm - 63) * rad);
const dth = 30 * Math.exp(-(((hm - 275) / 25) ** 2));
const Rc = 2 * Math.sqrt(Cmp ** 7 / (Cmp ** 7 + 25 ** 7));
const Sl = 1 + 0.015 * (Lm - 50) ** 2 / Math.sqrt(20 + (Lm - 50) ** 2), Sc = 1 + 0.045 * Cmp, Sh = 1 + 0.015 * Cmp * T;
const Rt = -Math.sin(2 * dth * rad) * Rc;
return Math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh));
}
export function echantillonCase(imageData, rect) {
const out = [], d = imageData.data, W = imageData.width;
for (let gy = 0; gy < 8; gy++) for (let gx = 0; gx < 8; gx++) {
const xa = rect.x + Math.floor(gx * rect.w / 8), xb = rect.x + Math.max(Math.floor((gx + 1) * rect.w / 8), Math.floor(gx * rect.w / 8) + 1);
const ya = rect.y + Math.floor(gy * rect.h / 8), yb = rect.y + Math.max(Math.floor((gy + 1) * rect.h / 8), Math.floor(gy * rect.h / 8) + 1);
const s = [0, 0, 0];
let n = 0;
for (let y = ya; y < yb; y++) for (let x = xa; x < xb; x++) { const k = (y * W + x) * 4; s[0] += d[k]; s[1] += d[k + 1]; s[2] += d[k + 2]; n++; }
out.push(s.map(v => v / n / 255));
}
return out;
}
export function echantillonPapier(imageData, rect, marge = 6, epaisseur = 4) {
const out = [], d = imageData.data, W = imageData.width, H = imageData.height;
const x0 = rect.x - marge - epaisseur, x1 = rect.x + rect.w + marge + epaisseur;
const y0 = rect.y - marge - epaisseur, y1 = rect.y + rect.h + marge + epaisseur;
for (let y = Math.max(0, y0); y < Math.min(H, y1); y++) for (let x = Math.max(0, x0); x < Math.min(W, x1); x++) {
const inner = x >= rect.x - marge && x < rect.x + rect.w + marge && y >= rect.y - marge && y < rect.y + rect.h + marge;
if (inner) continue;
const k = (y * W + x) * 4;
out.push([d[k] / 255, d[k + 1] / 255, d[k + 2] / 255]);
}
return out;
}
function corriger(m, patch, paper) {
const p = patch.map(srgbToLin), w = paper.map(c => Math.max(srgbToLin(c), 1e-4));
const ratio = p.map((v, i) => Math.cbrt(clamp(v / w[i], 0, 1.5)));
const ws = Math.max(w[0] + w[1] + w[2], 1e-4);
const wy = 0.2126 * w[0] + 0.7152 * w[1] + 0.0722 * w[2];
const { out } = mlp(m, [ratio[0], ratio[1], ratio[2], w[0] / ws, w[2] / ws, wy], 'tanh');
return Array.from(out, v => v * m.out_scale);
}
function variantesCouleur(patch8x8, papier) {
const zone = (r0, c0) => {
const px = [];
for (let r = r0; r < r0 + 4; r++) for (let c = c0; c < c0 + 4; c++) px.push(patch8x8[r * 8 + c]);
return [0, 1, 2].map(i => median(px.map(v => v[i])));
};
const lum = papier.map(v => 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]);
const sorted = Float64Array.from(lum).sort();
const blanc = pc => {
const t = percentileLinear(sorted, pc), s = [0, 0, 0];
let n = 0;
papier.forEach((v, i) => { if (lum[i] >= t) { s[0] += v[0]; s[1] += v[1]; s[2] += v[2]; n++; } });
return s.map(x => x / n);
};
return [[zone(1, 1), blanc(50)], [zone(3, 3), blanc(60)], [zone(1, 3), blanc(70)], [zone(3, 1), blanc(80)]];
}
export function preparerCatalogue(feutres) {
return feutres.filter(f => /^#?[0-9a-f]{6}$/i.test(f.color_hex || f.hex || ''))
.map(f => ({ ...f, lab: hexVersLab(f.color_hex || f.hex) }));
}
export function reconnaitreFeutre(m, patch8x8, papier, catalogue, seuil = m.threshold) {
const tau = m.tau || 2;
const n = catalogue.length, pm = new Float64Array(n), labs = [];
const choix = [];
for (const [p, w] of variantesCouleur(patch8x8, papier)) {
const lab = corriger(m, p, w);
labs.push(lab);
const z = catalogue.map(f => -deltaE2000(lab, f.lab) / tau);
const pr = softmax(z);
let k = 0;
for (let i = 0; i < n; i++) { pm[i] += pr[i] / 4; if (pr[i] > pr[k]) k = i; }
choix.push(k);
}
const order = [...pm.keys()].sort((a, b) => pm[b] - pm[a]);
const best = order[0];
const memeCouleur = (a, b) => deltaE2000(catalogue[a].lab, catalogue[b].lab) < 1e-6;
const votes = choix.filter(k => memeCouleur(k, best)).length;
const lab = [0, 1, 2].map(i => labs.reduce((s, l) => s + l[i], 0) / labs.length);
const top3 = order.slice(0, 3).map(i => ({ feutre: catalogue[i], p: pm[i], deltaE: deltaE2000(lab, catalogue[i].lab) }));
const ok = votes >= 3 && pm[best] >= seuil;
return { statut: ok ? 'ok' : 'incertain', feutre: catalogue[best], confiance: pm[best], votes, top3, lab };
}
