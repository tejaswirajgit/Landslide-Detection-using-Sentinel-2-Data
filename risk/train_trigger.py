"""Rain trigger ("when") model: is recent rain unusual enough, for this place, to set off landslides?

Case-crossover: each dated landslide is compared with the same place and season in other years, so location cannot explain
the difference. Rain is expressed as how rare it is in that place's own history, so a model trained on one rain source can be used
with another. Trains on 2007-2015 with NASA rain, tests on 2016-2018 with NASA rain and with ERA5 rain from Open-Meteo. It
ships only if it beats the 3-day rule on the rain source it was not trained on, because the website uses a third one.

    python risk/train_trigger.py --data data/risk --out docs/models
"""
import argparse, json, os, struct, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

DAYS = [1, 3, 7, 15, 30]
START, END = date(2005, 1, 1), date(2018, 12, 31)
N = (END - START).days + 1
DATES = [START + timedelta(i) for i in range(N)]
YEAR = np.array([d.year for d in DATES])
TEST_FROM = 2016
REGIONS = {"north-west": (75.5, 81.1, 28.7, 33.3), "north-east": (91.5, 97.5, 26.6, 29.5)}   # lon, lat boxes around the three states
LEVELS = {"moderate": .80, "high": .95, "very high": .99}                                  # share of ordinary days below each level
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR&community=AG&longitude={}&latitude={}&start={:%Y%m%d}&end={:%Y%m%d}&format=JSON"
# ERA5 by name: the default archive changes weather model in 2017, inside the test years, and its rain amounts jump there
METEO = "https://archive-api.open-meteo.com/v1/archive?longitude={}&latitude={}&start_date={}&end_date={}&daily=precipitation_sum&timezone=UTC&models=era5"


def fetch(url, path, parse):
    if not os.path.exists(path):
        for attempt in range(6):
            try:
                rain = parse(json.load(urllib.request.urlopen(url, timeout=120)))
                break
            except (urllib.error.URLError, TimeoutError):      # rate limit or a hiccup: wait out the minute window
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        assert len(rain) == N, (path, len(rain))
        np.save(path, np.array([np.nan if v is None or v < 0 else v for v in rain], np.float32))
    return np.load(path)


def unusualness(rain):
    """(days, len(DAYS)): -log10 of the share of this place's days with at least this much rain. 2 = a 1-in-100-days total."""
    rain = np.nan_to_num(np.asarray(rain, float))
    out = np.zeros((len(rain), len(DAYS)))
    c = np.concatenate([[0], np.cumsum(rain)])
    for j, d in enumerate(DAYS):
        tot = np.round(c[d:] - c[:-d], 3)
        share = 1 - np.searchsorted(np.sort(tot), tot, side="left") / len(tot)
        out[d - 1:, j] = -np.log10(share)
    return out


def events(path):
    b = open(path, "rb").read()
    n, head, rec = struct.unpack("<IHH", b[4:12])
    rows = [b[head + i * rec + 1:head + (i + 1) * rec] for i in range(n)]
    out = []
    for r in rows:
        d, lon, lat = r[:8].decode(), float(r[8:24]), float(r[24:40])
        d = date(int(d[:4]), int(d[4:6]), int(d[6:8]))
        if date(2007, 1, 1) <= d <= END:
            out.append(((d - START).days, lon, lat))
    return np.array(out)


def strata(day, train):
    """Control days for one event: within 15 calendar days of the same date in the other years of its period."""
    ys = [y for y in (range(2007, TEST_FROM) if train else range(TEST_FROM, END.year + 1)) if y != YEAR[day]]
    c = [day + round((y - YEAR[day]) * 365.25) + k for y in ys for k in range(-15, 16, 5)]
    return [i for i in c if 30 <= i < N]


def concordance(score, ev, ctl):
    """Share of control days ranked below each event's own day (ties count half): 0.5 is guessing."""
    return np.array([(np.mean(score[k][c] < score[k][d]) + .5 * np.mean(score[k][c] == score[k][d])) for (d, k), c in zip(ev, ctl)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/risk")
    ap.add_argument("--out", default="docs/models")
    a = ap.parse_args()
    os.makedirs(f"{a.data}/rain", exist_ok=True)
    E = events(f"{a.data}/dated_landslides.dbf")
    day, lon, lat = E[:, 0].astype(int), E[:, 1], E[:, 2]
    ours = np.any([(lon >= w) & (lon <= e) & (lat >= s) & (lat <= n) for w, e, s, n in REGIONS.values()], 0)
    test = YEAR[day] >= TEST_FROM

    # one series per rain-model grid cell: NASA 0.625 x 0.5 degrees; ERA5 0.25 degrees
    g1 = [(round(round(x / .625) * .625, 3), round(y * 2) / 2) for x, y in zip(lon, lat)]
    g2 = [(round(x * 4) / 4, round(y * 4) / 4) for x, y in zip(lon, lat)]
    nasa = lambda c: fetch(POWER.format(*c, START, END), f"{a.data}/rain/nasa_{c[0]}_{c[1]}.npy", lambda j: list(j["properties"]["parameter"]["PRECTOTCORR"].values()))
    meteo = lambda c: fetch(METEO.format(*c, START, END), f"{a.data}/rain/era5_{c[0]}_{c[1]}.npy", lambda j: j["daily"]["precipitation_sum"])
    u1, u2 = sorted(set(g1)), sorted({g for g, t, o in zip(g2, test, ours) if t and o})
    print(f"{len(E)} events, {ours.sum()} in our regions, {(test & ours).sum()} of those for testing | series: NASA {len(u1)}, ERA5 {len(u2)}", flush=True)
    with ThreadPoolExecutor(4) as ex:
        F1 = dict(zip(u1, map(unusualness, ex.map(nasa, u1))))
    with ThreadPoolExecutor(2) as ex:
        F2 = dict(zip(u2, map(unusualness, ex.map(meteo, u2))))

    X, y, w = [], [], []
    for i in np.flatnonzero(~test):
        c = strata(day[i], True)
        X += [F1[g1[i]][[day[i]]], F1[g1[i]][c]]
        y += [1] + [0] * len(c)
        w += [1] + [1 / len(c)] * len(c)
    X, y, w = np.concatenate(X), np.array(y), np.array(w)
    m = LogisticRegression(C=1.0).fit(X, y, sample_weight=w)
    coef, b0 = m.coef_[0], m.intercept_[0]
    print("weights", dict(zip([f"{d}d" for d in DAYS], coef.round(3))))

    cut = {}
    res = {}
    for src, F, G in (("nasa", F1, g1), ("era5", F2, g2)):
        S = {k: f @ coef + b0 for k, f in F.items()}
        R = {k: f[:, DAYS.index(3)] for k, f in F.items()}
        idx = np.flatnonzero(test & ours)
        ev, ctl = [(day[i], G[i]) for i in idx], [strata(day[i], False) for i in idx]
        cm, cr = concordance(S, ev, ctl), concordance(R, ev, ctl)
        # events of one storm are not independent: resample whole dates
        _, grp = np.unique(day[idx], return_inverse=True)
        rng, members = np.random.default_rng(0), [np.flatnonzero(grp == g) for g in range(grp.max() + 1)]
        boot = np.array([[cm[s].mean(), cr[s].mean(), (cm[s] - cr[s]).mean()] for _ in range(2000)
                         if len(s := np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]))])
        ci = np.percentile(boot, [2.5, 97.5], 0)
        # levels are set on each place's own ordinary days, so "high" means the same rarity everywhere
        hit = {}
        for name, q in LEVELS.items():
            hit[name] = {"share_of_days": round(1 - q, 2), "model": float(np.mean([S[k][d] >= np.quantile(S[k], q) for d, k in ev])),
                         "rule_3day": float(np.mean([R[k][d] >= np.quantile(R[k], q) for d, k in ev]))}
        res[src] = {"events": len(idx), "dates": len(members), "model": [float(cm.mean()), *map(float, ci[:, 0])],
                    "rule_3day": [float(cr.mean()), *map(float, ci[:, 1])], "difference": [float((cm - cr).mean()), *map(float, ci[:, 2])], "caught": hit}
        for region, (x0, x1, y0, y1) in REGIONS.items():
            k = (lon[idx] >= x0) & (lon[idx] <= x1) & (lat[idx] >= y0) & (lat[idx] <= y1)
            res[src][region] = {"events": int(k.sum()), "model": float(cm[k].mean()) if k.any() else None, "rule_3day": float(cr[k].mean()) if k.any() else None}
    passed = res["era5"]["difference"][1] > 0
    out = {"days": DAYS, "weights": coef.tolist() if passed else [float(d == 3) for d in DAYS], "levels": LEVELS,
           "kind": "logistic model" if passed else "3-day rain rule", "passed": passed, "test": res}
    json.dump(out, open(f"{a.out}/trigger.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("shipped:", out["kind"])


if __name__ == "__main__":
    main()
