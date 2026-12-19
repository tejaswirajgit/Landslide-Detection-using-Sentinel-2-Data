"""Training table for the landslide susceptibility ("where") model.

GSI landslide records + comparison points in the same 15' map sheet, at the same distance from a main road and from any
road, each described by the ground around it (Copernicus 30 m heights) and tree cover in 2000 (Hansen). 98% of the
records with a known year are from 2000 or later; most have no date, so a few older scars may show in it. Writes risk.npz next to the downloads.

    python risk/build_dataset.py --data data/risk
"""
import argparse, collections, json, math, os, re, time, unicodedata, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
from scipy.spatial import cKDTree

STATES = ["Himachal Pradesh", "Uttarakhand", "Arunachal Pradesh"]
SOURCES = {
    "gsi.geojson": "https://data.bharatlas.com/environment/gsi-landslide-inventory/GSI_Landslide_Inventory.geojson",
    "northern-zone.osm.pbf": "https://download.geofabrik.de/asia/india/northern-zone-latest.osm.pbf",      # Himachal Pradesh
    "central-zone.osm.pbf": "https://download.geofabrik.de/asia/india/central-zone-latest.osm.pbf",        # Uttarakhand
    "north-eastern-zone.osm.pbf": "https://download.geofabrik.de/asia/india/north-eastern-zone-latest.osm.pbf",   # Arunachal Pradesh
}
COPERNICUS = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
HANSEN = "/vsicurl/https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_treecover2000_{}N_{:03d}E.tif"
Z, PX = 12, 256 * 2 ** 12          # ~33 m web-map pixels at these latitudes
PAD = 130                          # px margin, wider than the largest window (4 km)
NEG_PER_POS, MIN_GAP_KM = 4, 0.5
ROAD_BINS_KM = [0, .01, .02, .035, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4, np.inf]
MAIN = {"motorway", "trunk", "primary", "secondary", "tertiary"}
ROADS = MAIN | {"unclassified", "residential", "living_street", "service", "track", "road"}


# ---------------------------------------------------------------- geometry
def sheet_corner(code):
    """North-west corner (lon, lat) of a Survey of India 15' toposheet such as 53N10, or None."""
    origin = {43: (72, 36), 44: (72, 32), 52: (76, 36), 53: (76, 32), 62: (80, 32), 63: (80, 28),
              77: (88, 32), 78: (88, 28), 82: (92, 32), 83: (92, 28), 91: (96, 32), 92: (96, 28)}
    m = re.fullmatch(r"0*(\d+)\s*[/ ]?([A-P])\s*[/ ]?0*(\d+)", code.strip().upper())
    if not m or int(m[1]) not in origin or not 1 <= int(m[3]) <= 16:
        return None
    (w, n), i, k = origin[int(m[1])], ord(m[2]) - 65, int(m[3]) - 1
    return w + i // 4 + k // 4 * .25, n - i % 4 - k % 4 * .25


def cell_id(lon, lat):
    """15' cell, the same grid as the toposheets: one integer per cell."""
    return np.floor(np.asarray(lat) * 4).astype(int) * 10000 + np.floor(np.asarray(lon) * 4).astype(int)


def to_px(lon, lat):
    lat = np.radians(lat)
    return (np.asarray(lon) + 180) / 360 * PX, (1 - np.arcsinh(np.tan(lat)) / math.pi) / 2 * PX


def xyz(lon, lat):
    """Earth-centred km, so straight-line KD-tree distances are true distances at these ranges."""
    lon, lat = np.radians(lon), np.radians(lat)
    return 6371.0 * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def densify(lines, step_km):
    """Points at most step_km apart along many polylines -> (n, 2)."""
    p = np.concatenate([np.asarray(l, float)[:, :2] for l in lines])
    end = np.zeros(len(p), bool)
    end[np.cumsum([len(l) for l in lines]) - 1] = True          # no segment from one line's end to the next line's start
    a, b = p[:-1][~end[:-1]], p[1:][~end[:-1]]
    n = np.maximum(1, np.ceil(np.linalg.norm(xyz(a[:, 0], a[:, 1]) - xyz(b[:, 0], b[:, 1]), axis=1) / step_km)).astype(int)
    i = np.repeat(np.arange(len(a)), n)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)) / n[i]
    return np.concatenate([a[i] + (b - a)[i] * t[:, None], p[end]])


# ---------------------------------------------------------------- one map sheet as feature rasters
def terrain(z, res):
    """Shape of the ground close by, from heights in metres with `res` metres per pixel. docs/geo.js must match this exactly."""
    z = z.astype(np.float64)
    p = np.pad(z, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:] - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]) / (8 * res)
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:] - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]) / (8 * res)  # + = rises southward
    g = np.hypot(gx, gy)
    slope = np.degrees(np.arctan(g))
    mean = lambda a, r: uniform_filter(a, 2 * r + 1, mode="nearest")
    lo, hi = minimum_filter(z, 31, mode="nearest"), maximum_filter(z, 31, mode="nearest")
    safe = np.where(g > 1e-9, g, 1)
    return {"elevation": z, "slope": slope, "slope_170m": mean(slope, 5),
            "northness": np.where(g > 1e-9, gy / safe, 0), "eastness": np.where(g > 1e-9, -gx / safe, 0),  # direction the slope faces
            "curvature": (z - mean(z, 1)) / res, "tpi_170m": z - mean(z, 5), "tpi_500m": z - mean(z, 15),
            "relief_500m": hi - lo, "position_500m": (z - lo) / np.maximum(hi - lo, 1e-6)}


def surroundings(z, res):
    """terrain() plus the shape of the valley up to 4 km around."""
    f = {k: v.astype(np.float32) for k, v in terrain(z, res).items()}
    z = z.astype(np.float32)
    gy, gx = np.gradient(z, res)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))
    mean = lambda a, r: uniform_filter(a, 2 * r + 1)
    f["slope_max_100m"] = maximum_filter(s, 7)
    for n, r in (("500m", 15), ("1km", 30), ("2km", 60), ("4km", 120)):
        f["slope_" + n] = mean(s, r)
    f["slope_spread_500m"] = np.sqrt(np.maximum(mean(s * s, 15) - f["slope_500m"] ** 2, 0))
    for n, r in (("1km", 30), ("2km", 60), ("4km", 120)):
        lo, hi = minimum_filter(z, 2 * r + 1), maximum_filter(z, 2 * r + 1)
        f["relief_" + n], f["above_" + n], f["position_" + n], f["tpi_" + n] = hi - lo, z - lo, (z - lo) / np.maximum(hi - lo, 1), z - mean(z, r)
    return f


def window(c):
    """Web-map pixels covering a sheet plus PAD, rounded out to whole tiles: left, top, right, bottom."""
    (x0, x1), (y1, y0) = to_px(np.array([c % 10000, c % 10000 + 1]) / 4, np.array([c // 10000, c // 10000 + 1]) / 4)
    return int(x0 - PAD) // 256 * 256, int(y0 - PAD) // 256 * 256, int(x1 + PAD) // 256 * 256 + 256, int(y1 + PAD) // 256 * 256 + 256


def pixel_m(c):
    """Metres across one pixel in the middle of a sheet."""
    return 2 * math.pi * 6378137 / PX * math.cos(math.radians((c // 10000 + .5) / 4))


def to_lonlat(x, y):
    return x / PX * 360 - 180, np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * y / PX))))


def stitch(src, box):
    """The part of adjoining open rasters inside box = (west, south, east, north) -> array, its transform. Counted in whole
    pixels of the first raster: resampling rasters one by one would leave a hole along each seam."""
    from rasterio.windows import Window
    t = src[0].transform
    x0, x1 = math.floor((box[0] - t.c) / t.a), math.ceil((box[2] - t.c) / t.a)
    y0, y1 = math.floor((box[3] - t.f) / t.e), math.ceil((box[1] - t.f) / t.e)
    out = np.zeros((y1 - y0, x1 - x0), src[0].dtypes[0])
    for s in src:
        x, y = round((s.transform.c - t.c) / t.a), round((s.transform.f - t.f) / t.e)
        l, u, r, d = max(x0, x), max(y0, y), min(x1, x + s.width), min(y1, y + s.height)
        if l < r and u < d:
            out[u - y0:d - y0, l - x0:r - x0] = s.read(1, window=Window(l - x, u - y, r - l, d - u))
    return out, t * t.translation(x0, y0)


def read(urls, box):
    """stitch() for remote files, with retries."""
    import rasterio
    for attempt in range(4):
        src = []
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_TIMEOUT="60"):
                src += [rasterio.open(u) for u in urls]
                return stitch(src, box)
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5 * 3 ** attempt)                     # a dropped connection: wait 5, 15, 45 s
        finally:
            for s in src:
                s.close()


def on_grid(c, a, t, smooth):
    """A lon/lat raster read at the centre of each web-map pixel of a sheet: between the four nearest values, or the nearest one."""
    x0, y0, x1, y1 = window(c)
    lon, lat = to_lonlat(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
    x, y = (lon - t.c) / t.a - .5, (lat - t.f) / t.e - .5                # in source pixels, counted between centres
    assert x[0] >= 0 and y[0] >= 0 and x[-1] <= a.shape[1] - 1 and y[-1] <= a.shape[0] - 1, (c, "reaches outside the source")
    if not smooth:
        return a[np.ix_(np.round(y).astype(int), np.round(x).astype(int))].astype(np.float32)
    i, j = np.minimum(x.astype(int), a.shape[1] - 2), np.minimum(y.astype(int), a.shape[0] - 2)
    u, v = x - i, (y - j)[:, None]
    top, low = (a[np.ix_(k, i)] * (1 - u) + a[np.ix_(k, i + 1)] * u for k in (j, j + 1))
    return (top * (1 - v) + low * v).astype(np.float32)


def fetch_rasters(cells, data):
    """Heights and tree cover for every sheet -> {data}/glo30/<sheet>.npy and {data}/trees/<sheet>.npy"""
    box = {c: (*to_lonlat(window(c)[0] - 2, window(c)[3] + 2), *to_lonlat(window(c)[2] + 2, window(c)[1] - 2)) for c in cells}
    todo = {k: [c for c in cells if not os.path.exists(f"{data}/{k}/{c}.npy")] for k in ("glo30", "trees")}
    corners = lambda b, step: [(y, x) for y in range(math.floor(b[1] / step) * step, math.ceil(b[3]), step) for x in range(math.floor(b[0] / step) * step, math.ceil(b[2]), step)]

    def save(kind, c, a, t):
        np.save(f"{data}/{kind}/{c}.part.npy", on_grid(c, a, t, kind == "glo30"))
        os.replace(f"{data}/{kind}/{c}.part.npy", f"{data}/{kind}/{c}.npy")

    def heights(c):
        save("glo30", c, *read([COPERNICUS.format(f"Copernicus_DSM_COG_10_N{y:02d}_00_E{x:03d}_00_DEM") for y, x in corners(box[c], 1)], box[c]))

    def trees(group):                                    # these files are not cut into blocks, so read each one once for all its sheets
        w, s, e, n = (f(box[c][i] for c in group) for i, f in enumerate((min, min, max, max)))
        big = read([HANSEN.format(y + 10, x) for y, x in corners((w, s, e, n), 10)], (w, s, e, n))
        for c in group:
            save("trees", c, *big)

    for k in todo:
        os.makedirs(f"{data}/{k}", exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        jobs = [ex.submit(trees, g) for g in ([c for c in todo["trees"] if (c % 10000 < 340) == west] for west in (True, False)) if g]   # 340 = 85 E, between the two regions
        jobs += [ex.submit(heights, c) for c in todo["glo30"]]
        for j in jobs:
            j.result()


def sheet(c, data):
    """Feature rasters of one 15' sheet, and the web-map pixel of their top-left corner."""
    x0, y0, x1, y1 = window(c)
    return surroundings(np.load(f"{data}/glo30/{c}.npy"), pixel_m(c)) | {"trees_2000": np.load(f"{data}/trees/{c}.npy")}, x0, y0


def at_points(job):
    c, data, lonlat = job
    f, x0, y0 = sheet(c, data)
    x, y = to_px(lonlat[:, 0], lonlat[:, 1])
    r, q = (y - y0).astype(int), (x - x0).astype(int)
    return np.stack([v[r, q] for v in f.values()], 1).astype(np.float32), list(f)


# ---------------------------------------------------------------- inputs
def landslides(path):
    """Distinct GSI records in the three states with 4+ decimals whose coordinates lie inside the map sheet they name."""
    seen, rows, drop = set(), [], collections.Counter()
    for f in json.load(open(path, encoding="utf-8"))["features"]:
        p = f["properties"]
        if p["STATE"] not in STATES:
            continue
        a, b = str(p["LONGITUDE"]), str(p["LATITUDE"])
        lon, lat, nw = float(a), float(b), sheet_corner(p["TOPOSHEET"])
        key = round(lon, 4), round(lat, 4)
        if min(len(s.partition(".")[2]) for s in (a, b)) < 4:
            drop["fewer than 4 decimals"] += 1
        elif nw is None or not (nw[0] - .002 <= lon <= nw[0] + .252 and nw[1] - .252 <= lat <= nw[1] + .002):
            drop["outside its own map sheet"] += 1
        elif key in seen:
            drop["repeated location"] += 1
        else:
            seen.add(key)
            rows.append((lon, lat, STATES.index(p["STATE"])))
    print("GSI records kept", len(rows), "dropped", dict(drop))
    return np.array(rows)


def roads(path, cells):
    """Points every 20 m along motorable OSM roads in or beside the wanted cells, (lon, lat): main roads, other roads."""
    import osmium
    near = {c + a * 10000 + b for c in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}
    main, rest = [], []
    for o in osmium.FileProcessor(path, osmium.osm.NODE | osmium.osm.WAY).with_locations().with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)).with_filter(osmium.filter.KeyFilter("highway")):
        kind = o.tags["highway"].removesuffix("_link")
        if kind in ROADS:
            line = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
            if len(line) > 1 and math.floor(line[0][1] * 4) * 10000 + math.floor(line[0][0] * 4) in near:
                (main if kind in MAIN else rest).append(line)
    return densify(main, .02), densify(rest, .02)


def towns(path, cells):
    """Towns and cities from OSM inside the wanted cells, for the website's search box: [name, lat, lon, is a city]."""
    import osmium
    out = []
    for o in osmium.FileProcessor(path, osmium.osm.NODE).with_filter(osmium.filter.KeyFilter("place")):
        name = o.tags.get("name:en") or o.tags.get("name")
        if o.tags["place"] in ("city", "town") and name and int(cell_id(o.location.lon, o.location.lat)) in cells:
            plain = unicodedata.normalize("NFD", name).encode("ascii", "ignore").decode()      # findable without accents
            out.append([plain, round(o.location.lat, 4), round(o.location.lon, 4), int(o.tags["place"] == "city")])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/risk")
    a = ap.parse_args()
    os.makedirs(a.data, exist_ok=True)
    for name, url in SOURCES.items():
        if not os.path.exists(f"{a.data}/{name}"):
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(url, f"{a.data}/{name}.part")
            os.replace(f"{a.data}/{name}.part", f"{a.data}/{name}")

    pos = landslides(f"{a.data}/gsi.geojson")
    pos_cell = cell_id(pos[:, 0], pos[:, 1])
    cells = np.unique(pos_cell)
    road_file = f"{a.data}/roads.npz"
    if not os.path.exists(road_file):
        with ProcessPoolExecutor(3) as ex:
            got = list(ex.map(roads, [f"{a.data}/{n}" for n in SOURCES if n.endswith(".pbf")], [cells.tolist()] * 3))
        np.savez(road_file, main=np.concatenate([g[0] for g in got]), rest=np.concatenate([g[1] for g in got]))
    with ProcessPoolExecutor(3) as ex:
        got = sum(ex.map(towns, [f"{a.data}/{n}" for n in SOURCES if n.endswith(".pbf")], [set(cells.tolist())] * 3), [])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../docs/places.json"), "w") as h:
        json.dump(sorted(got), h)
    r = np.load(road_file)
    main_road, rest_road = (cKDTree(xyz(r[k][:, 0], r[k][:, 1])) for k in ("main", "rest"))
    fetch_rasters(cells.tolist(), a.data)

    def road_km(q):
        """Distance to the nearest main road, and to the nearest road of any kind."""
        m = main_road.query(q)[0]
        return np.stack([m, np.minimum(m, rest_road.query(q)[0])], 1)

    # GSI records follow roads, so many of them far from any road means a road file is missing and the matching below does nothing
    for i, n in enumerate(STATES):
        far = float((road_km(xyz(*pos[pos[:, 2] == i, :2].T))[:, 1] > 5).mean())
        assert far < .05, f"{n}: {far:.0%} of landslides are over 5 km from any road"

    def road_bin(km):
        return np.digitize(km[:, 0], ROAD_BINS_KM) * 100 + np.digitize(km[:, 1], ROAD_BINS_KM)

    # every record counts as "known landslide" when keeping comparison points away, including the imprecise ones
    allrec = np.array([(float(p["LONGITUDE"]), float(p["LATITUDE"])) for f in json.load(open(f"{a.data}/gsi.geojson", encoding="utf-8"))["features"] if (p := f["properties"])["STATE"] in STATES])
    known = cKDTree(xyz(allrec[:, 0], allrec[:, 1]))
    print(len(cells), "cells,", main_road.n, "main and", rest_road.n, "other road points", flush=True)

    def one_cell(c):
        rng = np.random.default_rng(int(c))
        here = pos[pos_cell == c]
        s, w = c // 10000 / 4, c % 10000 / 4
        lon, lat = rng.uniform(w, w + .25, 80000), rng.uniform(s, s + .25, 80000)
        q = xyz(lon, lat)
        ok = known.query(q)[0] >= MIN_GAP_KM
        land = np.arange(300)                                             # plain random land, landslides or not
        pb = road_bin(road_km(xyz(here[:, 0], here[:, 1])))
        cb = np.where(ok, road_bin(road_km(q)), -1)
        cb[land] = -1
        neg = np.concatenate([rng.permutation(np.flatnonzero(cb == b))[:NEG_PER_POS * int((pb == b).sum())] for b in np.unique(pb)])
        LON, LAT = np.concatenate([here[:, 0], lon[neg], lon[land]]), np.concatenate([here[:, 1], lat[neg], lat[land]])
        kind = np.repeat([1, 0, 2], [len(here), len(neg), len(land)])
        st = np.bincount(here[:, 2].astype(int)).argmax()
        return kind, np.column_stack([LON, LAT]), np.full(len(LON), c), np.full(len(LON), st), road_km(xyz(LON, LAT))

    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(one_cell, cells))
    with ProcessPoolExecutor(8) as ex:
        feats = list(ex.map(at_points, ((int(c), a.data, p[1]) for c, p in zip(cells, parts))))
    X, names = np.concatenate([f[0] for f in feats]), feats[0][1]
    kind, lonlat, cell, state, km = (np.concatenate(v) for v in zip(*parts))
    good = np.isfinite(X).all(1) & (X[:, 0] > 0)
    np.savez_compressed(f"{a.data}/risk.npz", X=X[good].astype(np.float32), kind=kind[good], lonlat=lonlat[good], cell=cell[good],
                        state=state[good], road_km=km[good], features=names, states=STATES)
    for i, n in enumerate(STATES):
        print(n, {k: int(((kind == v) & (state == i) & good).sum()) for k, v in (("landslides", 1), ("comparison", 0), ("random land", 2))},
              "cells", len(np.unique(cell[state == i])))
    print("dropped for bad elevation:", int((~good).sum()))


if __name__ == "__main__":
    main()
