// Opens the map page in a real browser and triggers every "data is not available" case on purpose. Outside services are replaced
// by stand-ins, so it runs offline. Needs Edge or Chrome, and once: npm install --no-save puppeteer-core
//     node risk/test_page.mjs [path to the browser]
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { extname } from "node:path";
import puppeteer from "puppeteer-core";

const docs = new URL("../docs/", import.meta.url), TYPE = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".png": "image/png" };
const browser = process.argv[2] ?? ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
const server = createServer(async (q, r) => {
  const name = new URL(q.url, "http://x").pathname.slice(1) || "index.html";
  try { const body = await readFile(new URL(name, docs)); r.writeHead(200, { "content-type": TYPE[extname(name)] ?? "application/octet-stream" }).end(body); } catch { r.writeHead(404).end(); }
}).listen(0);
const home = `http://localhost:${server.address().port}/`;

// Stand-in rain. Days range from 0 to 99 mm in the past; `next` is the forecast, starting two days ago.
const rain = next => url => JSON.stringify({ daily: url.includes("historical") ? { time: [], precipitation_sum: Array.from({ length: 1500 }, (_, i) => i * 37 % 100) }
  : { time: next.map((_, i) => `2026-07-${String(i + 1).padStart(2, "0")}`), precipitation_sum: next } });
const DRY = rain(Array(9).fill(0)), STORM = rain([0, 0, 0, 60, 120, 120, 0, 0, null]);

// rules: [[part of the address, "fail" | "hang" | HTTP status | function returning the body]], first match wins
async function open(b, query, rules = [], script) {
  const p = await b.newPage();
  p.errors = [];
  p.rules = rules;
  p.on("pageerror", e => p.errors.push(e.message));
  await p.setViewport({ width: 1200, height: 800 });
  await p.evaluateOnNewDocument(() => {                                // the page's 20-second limit, shortened to half a second
    const wait = AbortSignal.timeout.bind(AbortSignal);
    AbortSignal.timeout = ms => { window.limit = ms; return wait(ms / 40); };
    localStorage.clear();
  });
  if (script) await p.evaluateOnNewDocument(script);
  await p.setRequestInterception(true);
  p.on("request", q => {
    const url = q.url(), rule = p.rules.find(([part]) => url.includes(part))?.[1] ?? (url.includes("open-meteo") ? DRY : /eox\.at|terrarium/.test(url) ? "fail" : null);
    if (rule === null) q.continue(); else if (rule === "fail") q.abort(); else if (rule === "hang") return;
    else if (typeof rule === "number") q.respond({ status: rule, headers: { "access-control-allow-origin": "*" } });
    else q.respond({ status: 200, contentType: "application/json", headers: { "access-control-allow-origin": "*" }, body: rule(url) });
  });
  await p.goto(home + query, { waitUntil: "domcontentloaded" });
  return p;
}
const text = (p, id) => p.$eval(id, e => e.checkVisibility() ? e.innerText : "");
async function see(p, id, want) {                                      // wait for a text, or fail showing what is there instead
  const end = Date.now() + 8000;
  for (;;) {
    const t = await text(p, id).catch(() => "");
    if (want.test(t)) return t;
    if (Date.now() > end) assert.fail(`expected ${want} in ${id}, found: ${t}`);
    await new Promise(r => setTimeout(r, 50));
  }
}
const spot = async (p, fx, fy) => { const r = await p.$eval(".risk", e => { const { x, y, width, height } = e.getBoundingClientRect(); return { x, y, width, height }; }); return [r.x + r.width * fx, r.y + r.height * fy]; };
const search = async (p, what) => { await p.$eval("#q", (e, v) => { e.value = v; }, what); await p.click("#find button"); };
const TRY = p => p.$$eval("#say button", b => b.length), MANDI = "?lat=31.708&lon=76.929", still = ms => new Promise(r => setTimeout(r, ms));

const cases = {
  "place outside the region": async b => { const p = await open(b, "?lat=28.61&lon=77.21"); await see(p, "#say", /^Data is not available for this location\. This map covers/); assert.equal(await text(p, "#result"), ""); return p; },
  "area across the region's edge": async b => { const p = await open(b, EDGE); await see(p, "#warn", /part of this area \(\d+%\)/); await see(p, "#key", /No data/); return p; },
  "area too large": async b => { const p = await open(b, "?area=77,31;78,31;78,32;77,32"); await see(p, "#say", /This area is 10,\d{3} km²\. The limit is 400 km²/); return p; },
  "area too long": async b => { const p = await open(b, "?area=77,31;78,31;78,31.01"); await see(p, "#say", /too long/); return p; },
  "area smaller than a cell": async b => { const p = await open(b, "?area=77.0,31.6;77.0002,31.6;77.0002,31.6002"); await see(p, "#say", /too small/); return p; },
  "risk image does not load, then does": async b => {
    const p = await open(b, MANDI, [["/risk/", "fail"]]);
    await see(p, "#say", /^Risk data is not available for this area right now/);
    assert.equal(await text(p, "#result"), "");
    p.rules = []; await p.click("#say button"); await see(p, "#title", /Near Mandi/); return p;
  },
  "risk image is damaged": async b => { const p = await open(b, MANDI, [["/risk/", () => "not a picture"]]); await see(p, "#say", /^Risk data is not available for this area right now/); return p; },
  "one of several risk images does not load": async b => {
    const p = await open(b, "?area=76.95,31.65;77.05,31.65;77.05,31.7;76.95,31.7", [["1260308", "fail"]]);
    await see(p, "#say", /^Part of the risk map did not load/); await see(p, "#warn", /shown as "no data"/); await see(p, "#key", /No data/);
    await p.mouse.click(...await spot(p, .9, .5)); await see(p, ".leaflet-popup-content", /Data is not available at this point[\s\S]*did not load/); return p;
  },
  "rain service refuses, then answers": async b => {
    const p = await open(b, MANDI, [["open-meteo", 429]]);
    await see(p, "#rainsay", /Rain data is not available right now\. The risk map is not affected/); await see(p, "#key", /Very high/); assert.equal((await p.$$(".pick")).length, 1);
    p.rules = []; await p.click("#rainsay button"); await see(p, "#rainsay", /No unusual rain/); assert.equal((await p.$$("#days .pick")).length, 7); return p;
  },
  "rain service never answers": async b => { const p = await open(b, MANDI, [["open-meteo", "hang"]]); await see(p, "#rainsay", /not available right now/); assert.equal(await p.evaluate(() => window.limit), 20000); return p; },
  "rain reply makes no sense": async b => { const p = await open(b, MANDI, [["open-meteo", () => '{"error":true}']]); await see(p, "#rainsay", /not available right now/); return p; },
  "storm, with one day of rain data missing": async b => {
    const p = await open(b, MANDI, [["open-meteo", STORM]]);
    await see(p, "#rainsay", /highest rain level here in the next 7 days is very high, on .* July\. Rain data is missing for some days/);
    assert.ok(await p.$$eval("#days .pick", d => d.every(e => e.scrollWidth <= e.clientWidth)), "a word is wider than its box");
    const days = await p.$$eval("#days .pick", d => d.map(e => [e.innerText.split("\n").at(-1), e.querySelector("input").disabled]));
    assert.deepEqual(days.map(d => d[1]), [false, false, false, false, false, false, true]); assert.equal(days[6][0], "no data"); assert.equal(days[0][0], "usual");
    const before = await p.$eval(".risk", e => e.src), share = await text(p, "#key");
    await p.click("#days .pick:nth-child(4)"); await see(p, "#keytitle", /with very high rain/); await see(p, "#key", /over 10 × average/);
    assert.notEqual(await p.$eval(".risk", e => e.src), before); assert.notEqual(await text(p, "#key"), share);
    await p.mouse.click(...await spot(p, .37, .44)); await see(p, ".leaflet-popup-content", /at any time of year[\s\S]*very high rain: very high/); return p;
  },
  "link without a valid location": async b => { for (const q of ["?lat=abc&lon=3", "?lat=31", "?area=1,2;3"]) { const p = await open(b, q); await see(p, "#say", /^This link does not contain a valid location/); assert.ok(await p.$(".leaflet-container")); await p.close(); } },
  "map library does not load": async b => { const p = await open(b, "", [["jsdelivr", "fail"]]); await see(p, "#say", /^The map could not load\. Check your connection/); assert.equal(await TRY(p), 1); p.errors = []; return p; },
  "map code does not load": async b => { const p = await open(b, "", [["geo.js", "fail"]]); await see(p, "#say", /^The map could not load/); p.errors = []; return p; },
  "model file does not load": async b => { const p = await open(b, "", [["risk.json", 404]]); await see(p, "#say", /^The map could not load/); p.errors = []; return p; },
  "satellite picture does not load": async b => { const p = await open(b, ""); await see(p, "#say", /satellite picture could not load/); await search(p, "Mandi"); await see(p, "#title", /^Mandi$/); return p; },
  "weak map sheet and region: Tawang": async b => { const p = await open(b, ""); await see(p, "#say", /./); await search(p, "tawang"); await see(p, "#warn", /worse than guessing \(score 0\.\d\d[\s\S]*Low confidence in Arunachal Pradesh/); await see(p, "#nospots", /model did poorly/); assert.equal((await p.$$(".pin")).length, 0); return p; },
  "slowly sinking ground: Joshimath": async b => { const p = await open(b, "?lat=30.556&lon=79.561"); await see(p, "#warn", /sinking slowly/); return p; },
  "unsurveyed land, too few landslides to test": async b => { const p = await open(b, "?lat=27.125&lon=95.875"); await see(p, "#warn", /only 7 known landslides, too few[\s\S]*more than 2 km from a road/); await see(p, "#key", /Not surveyed/); return p; },
  "nothing surveyed at all": async b => {
    const p = await open(b, "?lat=27.375&lon=93.125"); await see(p, "#warn", /100% of this area is more than 2 km from a road/); await see(p, "#nospots", /on surveyed land/);
    assert.match(await text(p, "#key"), /Very high\s+0%[\s\S]*Not surveyed\s+100%/); await p.mouse.click(...await spot(p, .5, .5)); await see(p, ".leaflet-popup-content", /the rating is untested/); return p;
  },
  "point: rated, height service down": async b => { const p = await open(b, MANDI); await see(p, "#rainsay", /No unusual/); await p.mouse.click(...await spot(p, .37, .44)); await see(p, ".leaflet-popup-content", /Very high risk[\s\S]*Height and slope are not available right now/); return p; },
  "click beside the area, then check there": async b => {
    const p = await open(b, MANDI); await see(p, "#title", /Mandi/); const was = await p.evaluate(() => location.search);
    await p.mouse.click(...await spot(p, -.04, .5)); await see(p, ".leaflet-popup-content", /Check 5 × 5 km/); await p.click(".leaflet-popup-content button");
    await see(p, "#facts", /25 km²/); await still(300); assert.notEqual(await p.evaluate(() => location.search), was); return p;
  },
  "search box": async b => {
    const p = await open(b, "", [["eox.at", "hang"]]); await see(p, "#say", /Pick a town/);
    await search(p, "<img src=x onerror=alert(1)>"); await see(p, "#say", /<img src=x onerror=alert\(1\)>" is not in our list/); assert.equal((await p.$$("#say img")).length, 0);
    await search(p, "27°35'10\"N 91°51'34\"E"); await see(p, "#say", /decimal degrees/);
    await search(p, "99, 200"); await see(p, "#say", /not a valid location/);
    for (const q of ["30.556, 79.561", "79.561 30.556", "30.556° N, 79.561° E"]) { await search(p, "x"); await see(p, "#say", /not in our list/); await search(p, q); await see(p, "#facts", /30\.5560, 79\.5610/); }
    await search(p, "Bilaspur"); await see(p, "#facts", /31\.3\d+, 76\.7/); return p;
  },
  "a slow old request never replaces a newer one": async b => {
    const p = await open(b, "", [["1260307", "hang"], ["eox.at", "hang"]]); await see(p, "#say", /Pick a town/);
    await search(p, "Mandi"); await see(p, "#say", /Reading/); await search(p, "Joshimath"); await see(p, "#title", /^Joshimath$/); await still(900);
    assert.equal(await text(p, "#title"), "Joshimath"); assert.equal(await text(p, "#say"), ""); return p;
  },
  "draw an area": async b => {
    const p = await open(b, MANDI, [["eox.at", "hang"]]); await see(p, "#title", /Mandi/); await still(400);
    const at = async (x, y) => { await p.mouse.click(x, y); await still(60); };
    await p.click("#draw"); await at(700, 300); await p.keyboard.press("Escape"); assert.equal(await text(p, "#drawbar"), ""); await see(p, "#title", /Mandi/);
    await p.click("#draw"); await at(700, 300); await at(900, 300); await see(p, "#drawsay", /at least 3/); await at(800, 500); await see(p, "#drawsay", /km²/); await p.click("#done");
    await see(p, "#title", /Mandi/); assert.match(await p.evaluate(() => location.search), /^\?area=/);
    await p.click("#draw"); await p.click("#map .pin"); await see(p, "#drawsay", /at least 3/); assert.equal(await p.$(".leaflet-popup"), null, "a pin is a corner while drawing"); await p.click("#cancel");
    await p.click("#draw"); await at(700, 300); await at(900, 300); await at(800, 500); await at(700, 300); await see(p, "#title", /Mandi/); assert.equal(await text(p, "#drawbar"), ""); return p;
  },
  "phone": async b => { const p = await open(b, MANDI); await p.setViewport({ width: 360, height: 740, isMobile: true, hasTouch: true }); await see(p, "#title", /Mandi/); assert.equal(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0); return p; },
};
// the covered region ends west of the first sheet that has no western neighbour
const sheets = JSON.parse(await readFile(new URL("models/risk.json", docs))).cells, id = Object.keys(sheets).find(i => !sheets[i - 1]);
const EDGE = `?lat=${(Math.floor(id / 10000) + .5) / 4}&lon=${id % 10000 / 4}`;

const queue = Object.entries(cases).filter(([n]) => !process.argv[3] || n.includes(process.argv[3]));
let bad = 0;
await Promise.all([0, 1, 2, 3].map(async () => {                       // four browsers, because background tabs do not draw
  const b = await puppeteer.launch({ executablePath: browser, headless: true });
  for (let c; c = queue.shift();) {
    try { const p = await c[1](b); assert.deepEqual(p?.errors ?? [], []); await p?.close(); console.log("ok   ", c[0]); }
    catch (e) { bad++; console.log("FAILED", c[0], "-", e.message); }
  }
  await b.close();
}));
server.close();
console.log(bad ? `${bad} failed` : "page ok");
process.exit(bad ? 1 : 0);
