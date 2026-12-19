// Checks for docs/geo.js. Run through risk/test_risk.py, which passes a file of values computed by the Python training code.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as G from "../docs/geo.js";

const P = JSON.parse(readFileSync(process.argv[2]));
const worst = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

// terrain, elevation decoding and rain must equal Python's
const png = readFileSync(P.png), z = await G.decodeTile(png.buffer.slice(png.byteOffset, png.byteOffset + png.length));
assert.equal(worst(Array.from(z), P.z), 0, "PNG decoding");
const T = G.terrain(z, 256, 256, P.res);
for (const [k, v] of Object.entries(P.terrain)) assert.ok(worst(v, T[k]) < 1e-6, `${k} differs from Python by ${worst(v, T[k])}`);
const U = G.unusualness(P.rain, P.rain, P.days).slice(60);
assert.ok(worst(U.flat(), P.unusual.slice(60).flat()) < 1e-9, "rain");
assert.equal(G.unusualness([0, 1, 2, 3], [99], [1])[0][0], -Math.log10(1 / 4), "above the record = the record");
for (const [lon, lat, c, x, y] of P.points) { assert.equal(G.cellId(lon, lat), c); assert.ok(worst(G.toPx(lon, lat), [x, y]) < 1e-6); assert.ok(worst(G.toLonLat(x, y), [lon, lat]) < 1e-9); }

// the ground at a point on a plane rising 1 m per metre to the east, read across the corner of four tiles
const [cx, cy] = [2990 * 256, 1680 * 256], at = G.toLonLat(cx + .5, cy + .5), step = G.resolution(at[1]), asked = [];
const plane = (tx, ty) => (asked.push(tx + "/" + ty), Float32Array.from({ length: 65536 }, (_, i) => 3000 + (tx * 256 + i % 256 - cx) * step));
const here = await G.ground(...at, plane);
assert.equal(asked.length, 4); assert.ok(Math.abs(here.slope - 45) < 1e-3 && Math.abs(here.height - 3000) < 1 && Math.abs(here.above - 15 * step) < .1); assert.equal(here.faces, "west");
assert.equal((await G.ground(...at, async () => new Float32Array(65536).fill(5))).faces, null);

// risk images: the page reads the same pixel at the same place as Python, across sheet joins, and every image has the expected size
const risk = JSON.parse(readFileSync(new URL("../docs/models/risk.json", import.meta.url))), trigger = JSON.parse(readFileSync(new URL("../docs/models/trigger.json", import.meta.url)));
const image = async id => { const f = readFileSync(new URL(`../docs/risk/${id}.png`, import.meta.url)); return G.decodePNG(f.buffer.slice(f.byteOffset, f.byteOffset + f.length)); };
await Promise.all(Object.keys(risk.cells).map(async id => {
  const [w, n] = G.toPx(id % 10000 / 4, Math.floor(id / 10000) / 4 + .25).map(Math.floor), [e, s] = G.toPx(id % 10000 / 4 + .25, Math.floor(id / 10000) / 4).map(Math.floor), m = await image(id);
  assert.deepEqual([m.w, m.h, m.n], [e - w + 1, s - n + 1, 1], id);
}));
for (const { box, points } of P.risk) {
  const g = await G.readRisk([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], risk.cells, image);
  for (const [lon, lat, v] of points) assert.equal(G.valueAt(g, lon, lat), v, `${lon} ${lat}`);
  const c = G.count(g, risk.breaks);
  assert.equal(c.all, g.v.filter(v => v !== G.OUT).length); assert.equal(c.missing, g.v.filter(v => v === 0).length);
  for (const s of G.riskiest(g, risk)) { const v = G.valueAt(g, s.lon, s.lat); assert.ok(v > 15 && v <= 20 && !G.weak(risk, G.cellId(s.lon, s.lat))); }
}
for (let v = 1; v <= 20; v++) for (const u of [v, v + 100]) assert.equal(G.classOf(u, risk.breaks), P.classes[v - 1]);
// a hillside in the middle beats a cut-off one at the edge, and a sheet that failed its test gets no spots
const flat = { left: 0, top: 0, w: 60, h: 60, sheet: () => 1, v: Uint8Array.from({ length: 3600 }, (_, i) => { const x = i % 60, y = Math.floor(i / 60); return y < 6 && x < 12 || Math.hypot(x - 30, y - 30) < 8 ? 20 : 1; }) };
const first = G.riskiest(flat, { ...risk, cells: { 1: [0, 50, .8] } })[0], [fx, fy] = G.toPx(first.lon, first.lat);
assert.ok(Math.hypot(fx - 30.5, fy - 30.5) < 5); assert.equal(G.riskiest(flat, { ...risk, cells: { 1: [0, 50, .4] } }).length, 0);
// a triangle: half its box, nothing outside its edges; a thin shape and a broken image
const tri = [[77, 31.6], [77.04, 31.6], [77, 31.64]], T3 = await G.readRisk(tri, risk.cells, image);
assert.ok(Math.abs(T3.v.filter(v => v !== G.OUT).length / T3.v.length - .5) < .02);
assert.equal(G.valueAt(T3, 77.035, 31.635), G.OUT); assert.notEqual(G.valueAt(T3, 77.005, 31.605), G.OUT);
await assert.rejects(G.readRisk([[77, 31], [78, 31], [78, 31.001]], risk.cells, image), /LONG/);
const texts = async (ring, load = image) => { const g = await G.readRisk(ring, risk.cells, load), c = G.count(g, risk.breaks); return [c, G.warnings(g, c, risk).join(" | ")]; };
const [lost, lostText] = await texts(tri, async () => { throw Error("404"); });
assert.ok(lost.rated === 0 && lost.missing === lost.all && /did not load/.test(lostText), "a failed image is missing data, not low risk");
const edge = Object.keys(risk.cells).find(id => !risk.cells[id - 1]);                      // nothing is covered west of this sheet
const [half, halfText] = await texts(G.box(edge % 10000 / 4, (Math.floor(edge / 10000) + .5) / 4));
assert.ok(half.missing > 0 && half.rated > 0 && /part of this area \(\d+%\)/.test(halfText), halfText);
assert.match((await texts(G.box(91.86, 27.59)))[1], /worse than guessing \(score 0\.\d\d.*Low confidence in Arunachal/);

// rain level against the place's own days; gaps are never read as dry days
const past = Array.from({ length: 1000 }, (_, i) => i), L = { moderate: .8, high: .95, "very high": .99 };
assert.deepEqual(G.rainLevels(past, [799, 800, 949, 950, 989, 990, 5000], 1, L).map(r => r.level), [0, 1, 1, 2, 2, 3, 3]);
assert.deepEqual(G.rainLevels(past, [0, 0, 4, null, 1, 1, 1], 3, L).map(r => r && r.mm), [4, null, null, null, 3]);
assert.throws(() => G.rainLevels(past.map((v, i) => i % 10 ? v : null), [1, 2, 3], 3, L), /NO_HISTORY/);
assert.throws(() => G.rainLevels([], [1, 2, 3], 3, L), /NO_HISTORY/);
const M = G.combined(risk, trigger);                                                       // never lower for worse land or for more rain
for (let c = 0; c < 5; c++) for (let r = 0; r < 4; r++) assert.ok(M[c][r] >= 0 && M[c][r] <= 4 && M[c][r] >= (M[c][r - 1] ?? 0) && M[c][r] >= (M[c - 1]?.[r] ?? 0), JSON.stringify(M));
assert.ok(M[4][3] === 4 && M[0][0] === 0);

// areas
const b = G.box(91.86, 27.59);
assert.ok(Math.abs(G.areaKm2(b) - 25) < .1); assert.ok(G.inside(b, 91.86, 27.59)); assert.ok(!G.inside(b, 91.9, 27.59));

// files
const ring = [[79, 30], [79.1, 30], [79.1, 30.1], [79, 30.1]], closed = [...ring, ring[0]], enc = s => new TextEncoder().encode(s), none = () => ({});
const gj = g => enc(JSON.stringify(g));
assert.deepEqual(G.parseFile(gj({ type: "Feature", properties: { name: "A" }, geometry: { type: "Polygon", coordinates: [closed] } }), none).ring, ring);
assert.deepEqual(G.parseFile(gj({ type: "Point", coordinates: [79, 30] }), none).point, [79, 30]);
assert.match(G.parseFile(gj({ type: "MultiPolygon", coordinates: [[closed], [closed]] }), none).note, /2 areas/);
const kml = `<?xml version="1.0"?><kml:kml><kml:Placemark id="1"><kml:name><![CDATA[<b>x</b>]]></kml:name><kml:Polygon><kml:outerBoundaryIs><kml:LinearRing><kml:coordinates>\n ${closed.map(p => p + ",0").join("\n ")} </kml:coordinates></kml:LinearRing></kml:outerBoundaryIs></kml:Polygon></kml:Placemark></kml:kml>`;
assert.deepEqual(G.parseFile(enc("\uFEFF" + kml), none).ring, ring);
assert.deepEqual(G.parseFile(Uint8Array.of(0x50, 0x4b, 3, 4), () => ({ "doc.kml": enc(kml) })).ring, ring);
for (const bad of ["", "hello", "{", "{}", "<kml></kml>", '{"type":"LineString","coordinates":[[1,2],[3,4]]}', '{"type":"Polygon","coordinates":[]}', '{"type":"Polygon"}',
  '{"type":"Polygon","coordinates":[[[500000,3300000],[510000,3300000],[510000,3310000]]]}', '{"type":"Polygon","coordinates":[[["a",1],[2,3],[4,5]]]}', '{"type":"Point","coordinates":null}',
  "<Placemark><Polygon></Polygon></Placemark>", "<Placemark><Point><coordinates></coordinates></Point></Placemark>"])
  assert.throws(() => G.parseFile(enc(bad), none), /BAD_FILE/, bad);
assert.throws(() => G.parseFile(Uint8Array.of(0x50, 0x4b, 3, 4), () => { throw Error("x"); }), /BAD_FILE/);
assert.throws(() => G.parseFile(new Uint8Array(G.MAX_FILE + 1), none), /BIG_FILE/);

// links survive a round trip, and bad ones are refused
const base = "https://x.y/", back = a => G.parseLink(G.areaLink(base, a).slice(base.length));
assert.deepEqual(back({ ring }).ring, ring);
assert.deepEqual(back({ ring: G.box(91.8594, 27.5861), point: [91.8594, 27.5861] }).point, [91.8594, 27.5861]);
assert.match(back({ ring: Array.from({ length: 60 }, (_, i) => [79 + Math.cos(i / 9.55) / 10, 30 + Math.sin(i / 9.55) / 10]) }).note, /too many corners/);
assert.equal(G.parseLink("?utm=1"), null);
for (const bad of ["?lat=1", "?lat=abc&lon=3", "?lat=&lon=", "?lat=95&lon=10", "?area=", "?area=1,2;3,4", "?area=1,2;3,;5,6", "?area=<script>"]) assert.throws(() => G.parseLink(bad), /BAD_LINK/, bad);

// spots keep their distance and skip missing cells; names and values from files cannot become markup
const score = Float32Array.from({ length: 400 }, (_, i) => i), cls = new Uint8Array(400).fill(4); cls[399] = 255;
const spots = G.topSpots(score, cls, 20, 3, 5);
assert.equal(spots[0][2], 398); assert.ok(spots.every(([x, y], i) => spots.every(([u, v], j) => i === j || Math.hypot(x - u, y - v) >= 5)));
const r = { ring, link: G.areaLink(base, { ring }), info: { Area: "<script>&" }, bounds: [79, 30, 79.1, 30.1], spots: [{ lon: 79.05, lat: 30.05, name: "1", link: G.pointLink(base, 79.05, 30.05), info: { Risk: "high" } }] };
assert.ok(!G.toKML(r, "risk.png").includes("<script>"));
assert.deepEqual(G.parseFile(enc(G.toKML(r, "risk.png")), none).ring, ring, "our own KML can be uploaded again");
assert.deepEqual(G.parseFile(enc(G.toGeoJSON(r)), none).ring, ring);
console.log("geo.js ok");
