"""Checks for the risk and rain code, including that docs/geo.js gives the same numbers as Python. Run: python risk/test_risk.py"""
import json, os, subprocess, sys, tempfile

import numpy as np
from PIL import Image

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import build_dataset as b
import train_risk as r
import train_trigger as t

# map sheets: Rishikesh (30.1 N, 78.3 E) is on sheet 53J/8, Tawang (27.59 N, 91.86 E) on 78M/14
for code, lon, lat in (("53J/8", 78.3, 30.1), ("78M14", 91.86, 27.59), ("053 N 10", 79.6, 30.6)):
    w, n = b.sheet_corner(code)
    assert w <= lon <= w + .25 and n - .25 <= lat <= n, (code, w, n)
assert b.sheet_corner("53J17") is None and b.sheet_corner("x") is None

# a plane rising 1 m per metre to the east faces west at 45 degrees
x = np.arange(80) * 30.0
f = b.terrain(np.tile(x, (80, 1)), 30.0)
assert np.allclose(f["slope"][40, 40], 45) and np.allclose([f["eastness"][40, 40], f["northness"][40, 40]], [-1, 0])
f = b.terrain(np.tile(x[:, None], (1, 80)), 30.0)          # rows go south, so this rises to the south and faces north
assert np.allclose(f["northness"][40, 40], 1)
assert np.allclose(f["position_500m"][40, 40], .5) and np.allclose(f["tpi_500m"][40, 40], 0)
flat = b.terrain(np.full((50, 50), 7.0), 30.0)
assert all(np.isfinite(v).all() for v in flat.values()) and flat["slope"].max() == 0

# a straight valley along column 150, sides rising 10 m per pixel: height above the floor is right at every reach that sees it
v = np.tile(np.abs(np.arange(300) - 150) * 10.0 + 500, (300, 1))
f = b.surroundings(v, 30.0)
assert np.isclose(f["above_2km"][150, 190], 400) and np.isclose(f["above_4km"][150, 190], 400) and np.isclose(f["above_1km"][150, 190], 300)
assert all(x.shape == v.shape and np.isfinite(x).all() for x in f.values())

# a sheet's window holds the sheet with at least PAD pixels to spare, on whole tiles
c = int(b.cell_id(91.86, 27.59))
x0, y0, x1, y1 = b.window(c)
(w, e), (s, n) = b.to_px(np.array([91.75, 92.0]), np.array([27.5, 27.75]))
assert c == 1100367 and w - x0 >= b.PAD and x1 - e >= b.PAD and n - y0 >= b.PAD and y1 - s >= b.PAD and not any(v % 256 for v in (x0, y0, x1, y1))
assert np.allclose(b.to_lonlat(*b.to_px(91.86, 27.59)), (91.86, 27.59))

# heights known exactly (a tilted plane) in two rasters that meet at 92 E: stitched and resampled, every pixel keeps its true value
import rasterio
from rasterio.io import MemoryFile
res, parts = 1 / 120, []
(w, n), (e, s) = b.to_lonlat(x0, y0), b.to_lonlat(x1, y1)
for west in (91, 92):
    lon, lat = west + np.arange(120) * res, 28 - np.arange(240) * res       # pixel centres on whole degrees, as in Copernicus
    f = MemoryFile()
    with f.open(driver="GTiff", width=120, height=240, count=1, dtype="float64", crs=4326, transform=rasterio.transform.from_origin(west - res / 2, 28 + res / 2, res, res)) as h:
        h.write(1000 * lon + 3000 * lat[:, None], 1)
    parts.append(f.open())
pad = 2 * res
a, at = b.stitch(parts, (w - pad, s - pad, e + pad, n + pad))
lon, lat = b.to_lonlat(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
inside = lat < 28 - res
assert np.allclose(b.on_grid(c, a, at, True)[inside], (1000 * lon + 3000 * lat[:, None])[inside], atol=.02)
assert np.abs(b.on_grid(c, a, at, False)[inside] - (1000 * lon + 3000 * lat[:, None])[inside]).max() <= 4000 * res / 2 + .02

# class limits fall exactly between map pixel values, and the locked sheets are whole sheets, about 30% of each state
assert all(float(x * r.STEPS).is_integer() for x in r.BREAKS)
cell, state = np.repeat(np.arange(150), 4), np.repeat([0, 1, 2], 200)
lock = r.locked(cell, state)
assert np.array_equal(lock, np.repeat(lock[::4], 4)) and [int(lock[state == i].sum()) for i in range(3)] == [60] * 3

# densify: no gap wider than the step along a line, and nothing added between separate lines
d = b.densify([[(78, 30), (78.01, 30)], [(80, 30), (80, 30.01)]], .05)
for k in (d[:, 0] < 79, d[:, 0] > 79):
    e = d[k][np.lexsort(d[k].T)]
    assert len(e) > 15 and np.linalg.norm(np.diff(b.xyz(e[:, 0], e[:, 1]), axis=0), axis=1).max() < .0501
assert not ((d[:, 0] > 78.01) & (d[:, 0] < 80)).any()

# rain: the wettest of 1000 days is a 1-in-1000 day; controls stay in other years of the same period
rain = np.random.default_rng(0).gamma(.3, 10, 1000).round(2)
u = t.unusualness(rain)
assert np.isclose(u[rain.argmax(), 0], 3) and (u >= 0).all()
for yr, train in ((2010, True), (2017, False)):
    i = int(np.flatnonzero(t.YEAR == yr)[200])
    c = t.strata(i, train)
    assert c and yr not in t.YEAR[c] and all((t.YEAR[j] < t.TEST_FROM) == train for j in c)

# the browser code agrees with all of it
rng = np.random.default_rng(1)
hills = 2500 + 900 * np.sin(np.arange(256) / 25)[:, None] * np.cos(np.arange(256) / 31) + rng.normal(0, 8, (256, 256))
raw = np.round((hills + 32768) * 256).astype(int)
rgb = np.stack([raw >> 16, raw >> 8 & 255, raw & 255], -1).astype(np.uint8)
z = (raw / 256 - 32768).astype(np.float32)
pts = [(91.86, 27.59), (76.93, 31.71), (79.56, 30.55)]
risk = []
for w, s_, e, n in ((76.95, 31.70, 77.05, 31.78), (91.70, 27.45, 91.80, 27.55), (79.45, 30.45, 79.60, 30.60)):     # each spans several sheets
    P = rng.uniform((w + .001, s_ + .001), (e - .001, n - .001), (400, 2))      # off the outermost pixels, which may be cut away
    v = []
    for (x, y), c in zip(P, b.cell_id(P[:, 0], P[:, 1])):
        left, top = (int(q) for q in b.to_px(c % 10000 / 4, (c // 10000 + 1) / 4))
        px, py = (int(q) for q in b.to_px(x, y))
        mid = b.cell_id(*b.to_lonlat(px + .5, py + .5))                  # the page gives a pixel to the sheet that holds its centre
        f = f"{here}/../docs/risk/{c}.png"
        if mid == c:
            v.append([x, y, int(np.asarray(Image.open(f))[py - top, px - left]) if os.path.exists(f) else 0])
    risk.append({"box": [w, s_, e, n], "points": v})
classes = np.digitize(np.arange(r.STEPS), np.array(r.BREAKS) * r.STEPS).tolist()
with tempfile.TemporaryDirectory() as tmp:
    Image.fromarray(rgb).save(f"{tmp}/z.png")
    json.dump({"png": f"{tmp}/z.png", "z": z.ravel().tolist(), "res": 33.3, "terrain": {k: v.ravel().tolist() for k, v in b.terrain(z, 33.3).items()},
               "rain": rain.tolist(), "risk": risk, "classes": classes, "days": t.DAYS, "unusual": u.tolist(),
               "points": [[*p, int(b.cell_id(*p)), *map(float, b.to_px(*p))] for p in pts]}, open(f"{tmp}/p.json", "w"))
    subprocess.run(["node", f"{here}/test_geo.mjs", f"{tmp}/p.json"], check=True)
print("ok")
