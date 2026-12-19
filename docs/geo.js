// Map maths, risk and rain rules, and file formats shared by the page and test_geo.mjs. No DOM here, so Node can run all of it.

export const Z = 12, TILE = 256, PX = TILE * 2 ** Z;
export const LIMIT_KM2 = 400, MAX_SPAN = 2000, OUT = 255, MAX_FILE = 5e6, MAX_LINK_POINTS = 50;
const R = 6378137, RAD = Math.PI / 180;

export const toPx = (lon, lat) => [(lon + 180) / 360 * PX, (1 - Math.asinh(Math.tan(lat * RAD)) / Math.PI) / 2 * PX];
export const toLonLat = (x, y) => [x / PX * 360 - 180, Math.atan(Math.sinh(Math.PI * (1 - 2 * y / PX))) / RAD];
export const cellId = (lon, lat) => Math.floor(lat * 4) * 10000 + Math.floor(lon * 4);   // 15' map sheet, as in build_dataset.py
export const resolution = lat => 2 * Math.PI * R / PX * Math.cos(lat * RAD);             // ground metres per pixel

// ---------------------------------------------------------------- PNG
// 8-bit grey (risk) or RGB (heights), decoded by hand and not through a canvas: some privacy browsers add noise to canvas
// pixels, which would silently change the numbers.
export async function decodePNG(bytes) {
  const v = new DataView(bytes), parts = [];
  if (v.byteLength < 33 || v.getUint32(0) !== 0x89504e47) throw Error("not a PNG");
  const w = v.getUint32(16), h = v.getUint32(20), n = { 0: 1, 2: 3 }[v.getUint8(25)];
  if (!n || v.getUint8(24) !== 8 || v.getUint8(28) || w * h > 4e6) throw Error("unexpected PNG layout");
  for (let p = 8; p < v.byteLength;) {
    const len = v.getUint32(p);
    if (v.getUint32(p + 4) === 0x49444154) parts.push(new Uint8Array(bytes, p + 8, len));
    p += len + 12;
  }
  const raw = new Uint8Array(await new Response(new Blob(parts).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
  const row = w * n, px = new Uint8Array(row * h);
  if (raw.length !== (row + 1) * h) throw Error("incomplete PNG");
  for (let y = 0; y < h; y++) {
    const f = raw[y * (row + 1)];
    for (let i = 0; i < row; i++) {
      const k = y * row + i, a = i >= n ? px[k - n] : 0, b = y ? px[k - row] : 0, c = i >= n && y ? px[k - row - n] : 0;
      let add = 0;
      if (f === 1) add = a;
      else if (f === 2) add = b;
      else if (f === 3) add = (a + b) >> 1;
      else if (f === 4) { const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c); add = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      px[k] = raw[y * (row + 1) + 1 + i] + add;
    }
  }
  return { w, h, n, px };
}

export async function decodeTile(bytes) {                    // Terrarium tile -> heights in metres
  const { w, h, n, px } = await decodePNG(bytes);
  if (w !== TILE || h !== TILE || n !== 3) throw Error("unexpected height tile");
  return Float32Array.from({ length: TILE * TILE }, (_, i) => px[3 * i] * 256 + px[3 * i + 1] + px[3 * i + 2] / 256 - 32768);
}

// ---------------------------------------------------------------- terrain features, same definitions as terrain() in build_dataset.py
// One line at a time with a running window; edges repeat the border pixel.
function slide(a, w, h, r, kind) {
  let src = a;
  for (const horizontal of [false, true]) {
    const dst = new Float64Array(w * h), n = horizontal ? w : h, lines = horizontal ? h : w, step = horizontal ? 1 : w;
    for (let l = 0; l < lines; l++) {
      const o = horizontal ? l * w : l, at = i => src[o + Math.min(n - 1, Math.max(0, i)) * step];
      if (kind === "mean") {
        let s = 0;
        for (let i = -r; i <= r; i++) s += at(i);
        for (let i = 0; i < n; i++) { dst[o + i * step] = s / (2 * r + 1); s += at(i + r + 1) - at(i - r); }
      } else {
        const sign = kind === "max" ? 1 : -1, q = [];       // monotonic queue of candidate positions
        for (let i = -r, head = 0; i < n + r; i++) {
          while (q.length > head && sign * at(q[q.length - 1]) <= sign * at(i)) q.pop();
          q.push(i);
          if (q[head] < i - 2 * r) head++;
          if (i >= r) dst[o + (i - r) * step] = at(q[head]);
        }
      }
    }
    src = dst;
  }
  return src;
}

export function terrain(z, w, h, res) {
  const n = w * h, out = {}, g = k => out[k] = new Float64Array(n);
  const slope = g("slope"), north = g("northness"), east = g("eastness");
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const u = Math.max(0, y - 1) * w, m = y * w, d = Math.min(h - 1, y + 1) * w, l = Math.max(0, x - 1), r = Math.min(w - 1, x + 1), i = m + x;
    const gx = (z[u + r] + 2 * z[m + r] + z[d + r] - z[u + l] - 2 * z[m + l] - z[d + l]) / (8 * res);
    const gy = (z[d + l] + 2 * z[d + x] + z[d + r] - z[u + l] - 2 * z[u + x] - z[u + r]) / (8 * res);
    const s = Math.hypot(gx, gy);
    slope[i] = Math.atan(s) / RAD;
    if (s > 1e-9) { north[i] = gy / s; east[i] = -gx / s; }
  }
  const m1 = slide(z, w, h, 1, "mean"), m5 = slide(z, w, h, 5, "mean"), m15 = slide(z, w, h, 15, "mean");
  const lo = slide(z, w, h, 15, "min"), hi = slide(z, w, h, 15, "max");
  out.elevation = z;
  out.slope_170m = slide(slope, w, h, 5, "mean");
  const curv = g("curvature"), t5 = g("tpi_170m"), t15 = g("tpi_500m"), rel = g("relief_500m"), pos = g("position_500m");
  for (let i = 0; i < n; i++) {
    curv[i] = (z[i] - m1[i]) / res; t5[i] = z[i] - m5[i]; t15[i] = z[i] - m15[i];
    rel[i] = hi[i] - lo[i]; pos[i] = (z[i] - lo[i]) / Math.max(rel[i], 1e-6);
  }
  return out;
}

// The ground at one point. `load(x, y)` gives the heights of one zoom-12 tile.
export async function ground(lon, lat, load) {
  const [x, y] = toPx(lon, lat).map(Math.floor), n = 33, c = 16 * n + 16, z = new Float32Array(n * n), tiles = new Map();
  for (const tx of [x - 16 >> 8, x + 16 >> 8]) for (const ty of [y - 16 >> 8, y + 16 >> 8]) tiles.set(`${tx}/${ty}`, load(tx, ty));
  for (const [k, t] of tiles) tiles.set(k, await t);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const u = x - 16 + i, v = y - 16 + j;
    z[j * n + i] = tiles.get(`${u >> 8}/${v >> 8}`)[(v & 255) * TILE + (u & 255)];
  }
  const t = terrain(z, n, n, resolution(lat)), e = t.eastness[c], m = t.northness[c];
  return { height: z[c], slope: t.slope[c], above: t.position_500m[c] * t.relief_500m[c],
    faces: e || m ? ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][(Math.round(Math.atan2(e, m) / RAD / 45) + 8) % 8] : null };
}

// ---------------------------------------------------------------- risk map images, drawn by train_risk.py
// Every pixel of an area: 1-20 its rank among surveyed land in 5% steps, 101-120 the same but far from any survey, 0 no data,
// OUT outside the area. `sheets` is risk.json's cells; `load(id)` gives a decoded image. A sheet that fails leaves no data.
export async function readRisk(ring, sheets, load) {
  const p = ring.map(c => toPx(...c)), [left, top, right, low] = bounds(p).map(Math.floor), w = right - left + 1, h = low - top + 1;
  if (Math.max(w, h) > MAX_SPAN) throw Error("LONG");
  const v = new Uint8Array(w * h).fill(OUT), need = new Map();
  const col = Array.from({ length: w }, (_, i) => Math.floor(toLonLat(left + i + .5, 0)[0] * 4));
  const row = Array.from({ length: h }, (_, j) => Math.floor(toLonLat(0, top + j + .5)[1] * 4) * 10000);
  for (let j = 0; j < h; j++) {                                // one line at a time: between each pair of edges is inside
    const y = top + j + .5, cut = [];
    p.forEach(([a, b], i) => { const [c, d] = p[(i + 1) % p.length]; if (b > y !== d > y) cut.push((c - a) * (y - b) / (d - b) + a - left - .5); });
    cut.sort((a, b) => a - b);
    for (let k = 0; k < cut.length; k += 2) for (let i = Math.max(0, Math.ceil(cut[k])); i < cut[k + 1]; i++) {
      v[j * w + i] = 0;
      need.set(row[j] + col[i], (need.get(row[j] + col[i]) ?? 0) + 1);
    }
  }
  const used = await Promise.all([...need].map(async ([id, pixels]) => {
    if (!sheets[id]) return { id, pixels, missing: "outside" };
    let img;
    try { img = await load(id); } catch { return { id, pixels, missing: "failed" }; }
    const [x, y] = toPx(id % 10000 / 4, Math.floor(id / 10000) / 4 + .25).map(Math.floor);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (v[j * w + i] === 0 && row[j] + col[i] === id) v[j * w + i] = img.px[(top + j - y) * img.w + left + i - x];
    return { id, pixels };
  }));
  return { left, top, w, h, v, sheets: used, sheet: (x, y) => row[y] + col[x] };
}

export const classOf = (v, breaks) => breaks.filter(b => v % 100 > b * 20).length;   // 0 very low ... 4 very high
export function valueAt(g, lon, lat) {
  const [x, y] = toPx(lon, lat).map(Math.floor), i = x - g.left, j = y - g.top;
  return i < 0 || j < 0 || i >= g.w || j >= g.h ? OUT : g.v[j * g.w + i];
}

// Pixels in each class on surveyed land, then unsurveyed and missing ones.
export function count(g, breaks) {
  const n = new Array(256).fill(0), by = [0, 0, 0, 0, 0];
  for (const v of g.v) n[v]++;
  for (let v = 1; v <= 20; v++) by[classOf(v, breaks)] += n[v];
  const unsurveyed = n.slice(101, 121).reduce((a, b) => a + b), rated = by.reduce((a, b) => a + b) + unsurveyed;
  return { by, unsurveyed, missing: n[0], rated, all: rated + n[0] };
}

// Sheets where the model failed its test: pointing at single hillsides there would be a guess.
export const weak = (risk, id) => { const auc = risk.cells[id]?.[2]; return auc != null && auc < .6; };

// Centres of the riskiest surveyed hillsides: highest mean rank within about 180 m, so one stray pixel does not count.
export function riskiest(g, risk, max = 10) {
  const r = 5, w = g.w + 2 * r, h = g.h + 2 * r, rank = new Float64Array(w * h), cls = new Uint8Array(w * h).fill(255);   // a margin of zeros, so the area's edge gains nothing
  for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) {
    const v = g.v[y * g.w + x], i = (y + r) * w + x + r;
    if (v > 0 && v <= 20 && !weak(risk, g.sheet(x, y))) { rank[i] = v; cls[i] = classOf(v, risk.breaks); }
  }
  return topSpots(slide(rank, w, h, r, "mean"), cls, w, 3, 15, max).map(([x, y]) => { const [lon, lat] = toLonLat(g.left + x - r + .5, g.top + y - r + .5); return { lon, lat }; });
}

// What the user must be told about this result, most important first.
export function warnings(g, c, risk) {
  const out = [], pct = n => n / c.all < .01 ? "Less than 1%" : `${Math.round(100 * n / c.all)}%`, main = g.sheets.filter(s => !s.missing && s.pixels > .02 * c.all);
  const here = main.length > 1 ? "On one map sheet in this area" : "On this map sheet", known = n => `${n} known landslide${n === 1 ? "" : "s"}`;
  if (g.sheets.some(s => s.missing === "failed")) out.push("Part of the risk map did not load. That part is shown as \"no data\".");
  for (const { id } of main) {
    const [, n, auc] = risk.cells[id];
    if (auc === null) out.push(`${here} there ${n === 1 ? "is" : "are"} only ${known(n)}, too few to test the model. Treat the result with extra care.`);
    else if (weak(risk, id)) out.push(`${here} the model did ${auc < .5 ? "worse than guessing" : "barely better than guessing"} (score ${auc.toFixed(2)}, where 0.50 is guessing; ${known(n)}). Do not rely on it here.`);
  }
  for (const n of risk.low_confidence) if (main.some(s => risk.states[risk.cells[s.id][0]] === n)) out.push(`Low confidence in ${n}: the model's test scores are weaker there than in the other states.`);
  if (c.unsurveyed) out.push(`${pct(c.unsurveyed)} of this area is more than ${risk.survey_km} km from a road, where almost no landslides have been surveyed. The result there is untested and shown hatched.`);
  if (g.sheets.some(s => s.missing === "outside")) out.push(`Data is not available for part of this area (${pct(g.sheets.filter(s => s.missing === "outside").reduce((a, s) => a + s.pixels, 0))}). Grey hatching does not mean low risk.`);
  return [...new Set(out)];
}

// ---------------------------------------------------------------- rain, same definition as unusualness() in train_trigger.py
// How rare each total is in this place's own history: 2 means a 1-in-100-days total.
export function unusualness(history, recent, days) {
  const total = (r, end, d) => { let s = 0; for (let i = end - d + 1; i <= end; i++) s += r[i] ?? 0; return Math.round(s * 1000) / 1000; };
  const past = days.map(d => { const t = []; for (let e = d - 1; e < history.length; e++) t.push(total(history, e, d)); return Float64Array.from(t).sort(); });
  return recent.map((_, e) => days.map((d, j) => {
    if (e < d - 1) return null;
    const v = total(recent, e, d), p = past[j];
    let a = 0, b = p.length;
    while (a < b) { const m = (a + b) >> 1; p[m] < v ? a = m + 1 : b = m; }
    return -Math.log10(Math.max(p.length - a, 1) / p.length);           // wetter than anything on record counts as the record
  }));
}

// Rain level of each day: 0 usual, 1 raised ("moderate" in trigger.json), 2 high, 3 very high, null when the rain behind it is incomplete.
// `recent` starts d - 1 days before the first day wanted. Throws if the place's history has too many gaps to compare with.
export function rainLevels(history, recent, d, levels) {
  if (history.length < 1000 || history.filter(Number.isFinite).length < .95 * history.length) throw Error("NO_HISTORY");
  const u = unusualness(history, recent, [d]);
  return recent.slice(d - 1).map((_, k) => {
    const days = recent.slice(k, k + d);
    return days.every(Number.isFinite) ? { mm: days.reduce((a, b) => a + b), level: Object.values(levels).filter(q => 10 ** -u[k + d - 1][0] <= 1 - q + 1e-9).length } : null;
  });
}

// Risk class x rain level -> 0-4: how often landslides happened on such land on such days, compared with average surveyed land
// on an average day: under 1/4, 1/4-1, 1-4, 4-10, over 10 times. Both rates come from test data the models never saw.
// ponytail: treats land and rain as separate effects. Nobody has tested that; it needs dated landslides with exact positions.
export const TIMES = [.25, 1, 4, 10];
export function combined(risk, trigger) {
  const key = trigger.passed ? "model" : "rule_3day", hit = Object.values(trigger.test.era5.caught);
  const day = [1, ...hit.map(h => h.share_of_days), 0], falls = [1, ...hit.map(h => h[key]), 0];   // share of days, of landslides, at or above each level
  return risk.class_share.land.map((a, c) => [0, 1, 2, 3].map(r =>
    TIMES.filter(t => risk.class_share.landslides[c] / a * (falls[r] - falls[r + 1]) / (day[r] - day[r + 1]) >= t).length));
}

// ---------------------------------------------------------------- areas: { ring: [[lon, lat], ...] (open), name, note }
export function areaKm2(ring) {
  const k = Math.cos(ring.reduce((s, p) => s + p[1], 0) / ring.length * RAD), m = R * RAD / 1000;
  let s = 0;
  ring.forEach(([x, y], i) => { const [u, v] = ring[(i + 1) % ring.length]; s += x * v - u * y; });
  return Math.abs(s) / 2 * k * m * m;
}

export function inside(ring, x, y) {
  let c = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [a, b] = ring[i], [p, q] = ring[j];
    if (b > y !== q > y && x < (p - a) * (y - b) / (q - b) + a) c = !c;
  }
  return c;
}

export const bounds = ring => ring.reduce(([a, b, c, d], [x, y]) => [Math.min(a, x), Math.min(b, y), Math.max(c, x), Math.max(d, y)], [Infinity, Infinity, -Infinity, -Infinity]);
export const centre = ring => { const [w, s, e, n] = bounds(ring); return [(w + e) / 2, (s + n) / 2]; };

export function box(lon, lat, km = 5) {
  const dy = km / 2 / 111.32, dx = dy / Math.cos(lat * RAD);
  return [[lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy], [lon - dx, lat + dy]];
}

const valid = p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Math.abs(p[0]) <= 180 && Math.abs(p[1]) <= 85;

function ringArea(pts, name, note) {
  const r = pts.map(p => [p[0], p[1]]), a = r[0], b = r[r.length - 1];
  if (r.length > 1 && a[0] === b[0] && a[1] === b[1]) r.pop();
  if (r.length < 3 || !r.every(valid) || !(areaKm2(r) > 1e-4)) throw Error("BAD_FILE");
  return { ring: r, name: String(name ?? "").slice(0, 80), note };
}
const pointArea = (p, name) => { if (!valid(p)) throw Error("BAD_FILE"); return { ring: box(p[0], p[1]), name: String(name ?? "").slice(0, 80), point: [p[0], p[1]] }; };

// First polygon in the file, else first point. Throws BAD_FILE for anything else.
export function parseGeoJSON(text) {
  let j;
  try { j = JSON.parse(text); } catch { throw Error("BAD_FILE"); }
  const shapes = [], walk = (g, name) => {
    if (!g || typeof g !== "object") return;
    if (g.type === "FeatureCollection") (g.features ?? []).forEach(f => walk(f, name));
    else if (g.type === "Feature") walk(g.geometry, g.properties?.name ?? g.properties?.Name);
    else if (g.type === "GeometryCollection") (g.geometries ?? []).forEach(f => walk(f, name));
    else if (g.type === "Polygon") shapes.push(["poly", g.coordinates?.[0], name]);
    else if (g.type === "MultiPolygon") (g.coordinates ?? []).forEach(c => shapes.push(["poly", c?.[0], name]));
    else if (g.type === "Point") shapes.push(["pt", g.coordinates, name]);
  };
  walk(j);
  return pick(shapes);
}

export function parseKML(text) {
  const shapes = [], body = text.replace(/<!--[\s\S]*?-->/g, "").replace(/<(\/?)\w+:/g, "<$1");
  const coords = s => (s?.match(/<coordinates[^>]*>([\s\S]*?)<\/coordinates>/)?.[1] ?? "").trim().split(/\s+/).map(t => t.split(",").map(Number));
  for (const [, mark] of body.matchAll(/<Placemark\b[^>]*>([\s\S]*?)<\/Placemark>/g)) {
    const name = mark.match(/<name>\s*(?:<!\[CDATA\[)?([\s\S]*?)(?:\]\]>)?\s*<\/name>/)?.[1];
    for (const [p] of mark.matchAll(/<Polygon\b[\s\S]*?<\/Polygon>/g)) shapes.push(["poly", coords(p.match(/<outerBoundaryIs>[\s\S]*?<\/outerBoundaryIs>/)?.[0]), name]);
    for (const [p] of mark.matchAll(/<Point\b[\s\S]*?<\/Point>/g)) shapes.push(["pt", coords(p)[0], name]);
  }
  return pick(shapes);
}

function pick(shapes) {
  const poly = shapes.filter(s => s[0] === "poly"), s = poly[0] ?? shapes[0];
  if (!s || !Array.isArray(s[1])) throw Error("BAD_FILE");
  const note = poly.length > 1 ? `The file has ${poly.length} areas. Only the first one is used.` : undefined;
  return s[0] === "poly" ? ringArea(s[1], s[2], note) : pointArea(s[1], s[2]);
}

// `unzip` is fflate's unzipSync; only the first .kml inside is read, and never more than 20 MB of it.
export function parseFile(bytes, unzip) {
  if (bytes.length > MAX_FILE) throw Error("BIG_FILE");
  let text;
  if (bytes[0] === 0x50 && bytes[1] === 0x4b) {
    let files, taken = false;
    try { files = unzip(bytes, { filter: f => !taken && f.originalSize < 2e7 && (taken = /\.kml$/i.test(f.name)) }); } catch { throw Error("BAD_FILE"); }
    const k = Object.values(files)[0];
    if (!k) throw Error("BAD_FILE");
    text = new TextDecoder().decode(k);
  } else text = new TextDecoder().decode(bytes);
  text = text.replace(/^\uFEFF/, "").trim();
  return text[0] === "{" ? parseGeoJSON(text) : parseKML(text);
}

// ---------------------------------------------------------------- links
const deg = v => +v.toFixed(5);
export const pointLink = (base, lon, lat) => `${base}?lat=${deg(lat)}&lon=${deg(lon)}`;
export function areaLink(base, a) {
  if (a.point) return pointLink(base, ...a.point);
  if (a.ring.length > MAX_LINK_POINTS) return pointLink(base, ...centre(a.ring)) + "&simplified=1";
  return `${base}?area=${a.ring.map(p => `${deg(p[0])},${deg(p[1])}`).join(";")}`;
}
// null when the address carries no location at all; throws BAD_LINK when it tries to and fails.
export function parseLink(search) {
  const q = new URLSearchParams(search);
  if (!q.has("area") && !q.has("lat") && !q.has("lon")) return null;
  try {
    if (q.has("area")) return ringArea(q.get("area").split(";").slice(0, 500).map(p => p.split(",").map(v => v.trim() === "" ? NaN : Number(v))), "");
    const num = k => q.get(k)?.trim() ? Number(q.get(k)) : NaN, a = pointArea([num("lon"), num("lat")], "");
    if (q.has("simplified")) a.note = "The original area had too many corners for a link, so this is a 5 km box around its centre.";
    return a;
  } catch { throw Error("BAD_LINK"); }
}

// ---------------------------------------------------------------- results
// The highest-scoring separate places: greedy, at least `gap` pixels apart.
export function topSpots(score, cls, w, minClass, gap = 15, max = 20) {
  const idx = [];
  for (let i = 0; i < score.length; i++) if (cls[i] !== 255 && cls[i] >= minClass) idx.push(i);
  idx.sort((a, b) => score[b] - score[a]);
  const out = [];
  for (const i of idx) {
    const x = i % w, y = (i - x) / w;
    if (out.every(([u, v]) => (u - x) ** 2 + (v - y) ** 2 >= gap * gap)) out.push([x, y, i]);
    if (out.length === max) break;
  }
  return out;
}

const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const table = o => `<table>${Object.entries(o).map(([k, v]) => `<tr><td><b>${esc(k)}</b></td><td>${esc(v)}</td></tr>`).join("")}</table>`;

// r: { ring, link, info: {label: text}, spots: [{lon, lat, name, link, info}], bounds: [w, s, e, n] }
export function toKML(r, image) {
  const open = l => `<p><a href="${esc(l)}">Open in Landslide Map</a></p>`, c = ([x, y]) => `${x},${y},0`;
  return `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Landslide risk map</name><description>${esc(table(r.info) + open(r.link))}</description>
<Style id="area"><LineStyle><color>ffffffff</color><width>2</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>
<Style id="spot"><IconStyle><color>ff2b2bd7</color><Icon><href>http://maps.google.com/mapfiles/kml/paddle/wht-blank.png</href></Icon></IconStyle></Style>
${image ? `<GroundOverlay><name>Risk (blank = no data)</name><color>b3ffffff</color><Icon><href>${esc(image)}</href></Icon><LatLonBox><north>${r.bounds[3]}</north><south>${r.bounds[1]}</south><east>${r.bounds[2]}</east><west>${r.bounds[0]}</west></LatLonBox></GroundOverlay>` : ""}
<Placemark><name>Selected area</name><styleUrl>#area</styleUrl><description>${esc(table(r.info) + open(r.link))}</description><Polygon><tessellate>1</tessellate><outerBoundaryIs><LinearRing><coordinates>${[...r.ring, r.ring[0]].map(c).join(" ")}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
<Folder><name>Highest-risk spots</name>${r.spots.map(s => `
<Placemark><name>${esc(s.name)}</name><styleUrl>#spot</styleUrl><description>${esc(table(s.info) + open(s.link))}</description><Point><coordinates>${c([s.lon, s.lat])}</coordinates></Point></Placemark>`).join("")}
</Folder></Document></kml>`;
}

export function toGeoJSON(r) {
  const f = (geometry, properties) => ({ type: "Feature", geometry, properties });
  return JSON.stringify({ type: "FeatureCollection", name: "landslide_risk", features: [
    f({ type: "Polygon", coordinates: [[...r.ring, r.ring[0]]] }, { name: "Selected area", open_in_app: r.link, ...r.info }),
    ...r.spots.map(s => f({ type: "Point", coordinates: [s.lon, s.lat] }, { name: s.name, open_in_app: s.link, latitude: s.lat, longitude: s.lon, ...s.info })) ] });
}
