"""Landslide susceptibility ("where") model: test on map sheets and states it has never seen, then draw the risk map.

    python risk/train_risk.py --data data/risk --out docs

Writes docs/models/risk.json (test scores and facts for the website) and docs/risk/<sheet>.png, one grey image per 15' sheet on
the web-map pixel grid (zoom 12). Pixel value 1-20: rank among surveyed land in steps of 5%, 20 = riskiest 5%. 0 = no data.
101-120: the same rank, but over 2 km from any road, where almost no landslide has been recorded, so the rank is untested.
Every sheet is drawn by a model that never saw that sheet's landslides, so the test scores describe the map people see. A model
trained on everything would paint the known landslides red from memory and look far better than it is.
"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import build_dataset as b

CLASSES = ["very low", "low", "moderate", "high", "very high"]
BREAKS = [.25, .50, .75, .90]      # share of ordinary land below each class; multiples of 1/STEPS, so a map pixel gives its class
STEPS = 20
SURVEY_KM = 2.0                    # 98% of the recorded landslides lie this close to a road
MIN_AUC = .70                      # a state whose 95% range starts below this is shown as low confidence, even if it beats slope


class Model:
    """Average of boosted trees and extremely randomised trees."""
    def __init__(self, jobs=-1):
        self.parts = (HistGradientBoostingClassifier(learning_rate=.05, max_iter=300, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=1.0, random_state=0),
                      ExtraTreesClassifier(300, min_samples_leaf=5, max_features=.4, n_jobs=jobs, random_state=0))

    def fit(self, X, y):
        for m in self.parts:
            m.fit(X, y)
        return self

    def score(self, X):
        return sum(m.predict_proba(X)[:, 1] for m in self.parts) / 2


def held_out(X, kind, folds):
    """Score every test point with a model that saw nothing from that point's group -> scores, [(model, its test points)].
    Random land (kind 2) is never trained on."""
    out, models = np.full(len(X), np.nan), []
    for tr, te in folds:
        tr = tr[kind[tr] < 2]
        models.append((Model().fit(X[tr], kind[tr]), te))
        out[te] = models[-1][0].score(X[te])
    return out, models


def locked(cell, state):
    """The 30% of sheets that were put aside, per state, before any feature was chosen, and scored once at the end."""
    ids = np.unique(cell)
    s = np.array([state[cell == c][0] for c in ids])
    rng = np.random.default_rng(20261219)
    return np.isin(cell, np.concatenate([rng.permutation(ids[s == i])[:round(.3 * (s == i).sum())] for i in range(3)]))


def capture(score, kind, share=.2):
    """Share of landslides above the level that only `share` of the comparison points reach. Comparison points are as close to
    roads as the landslides are; measured on random land this would look better only because surveys follow roads."""
    return float(np.mean(score[kind == 1] >= np.quantile(score[kind == 0], 1 - share)))


def report(S, kind, cell, rng):
    """AUC (landslide against road-matched comparison points) and capture, with 95% ranges from resampling whole map sheets."""
    ids = np.unique(cell)
    where = {c: np.flatnonzero((cell == c) & (kind < 2)) for c in ids}
    res = {k: {"auc": float(roc_auc_score(kind[kind < 2], s[kind < 2])), "top20": capture(s, kind)} for k, s in S.items()}
    d = []
    for _ in range(200):
        i = np.concatenate([where[c] for c in rng.choice(ids, len(ids))])
        m, s = (roc_auc_score(kind[i], S[k][i]) for k in ("model", "slope"))
        d.append([m, m - s])
    res["model"]["auc_range"], res["model"]["auc_gain_range"] = np.percentile(d, [2.5, 97.5], 0).T.tolist()
    return res | {"landslides": int((kind == 1).sum()), "sheets": len(ids)}


def draw(job):
    """Risk map of one sheet -> png. Returns the shares of its pixels without data and beyond the survey limit."""
    c, fold, data, out, steps, road = job
    if getattr(draw, "fold", None) != fold:
        draw.fold, draw.model = fold, joblib.load(f"{data}/risk_model_{fold}.joblib")
    f, x0, y0 = b.sheet(c, data)
    (w, e), (s, n) = b.to_px(np.array([c % 10000, c % 10000 + 1]) / 4, np.array([c // 10000, c // 10000 + 1]) / 4)
    cut = np.s_[int(n) - y0:int(s) - y0 + 1, int(w) - x0:int(e) - x0 + 1]
    X = np.stack([v[cut].ravel() for v in f.values()], 1).astype(np.float32)
    img = (np.digitize(draw.model.score(X), steps) + 1).reshape(f["slope"][cut].shape)
    away = np.ones(f["slope"].shape, bool)
    away[road[:, 1] - y0, road[:, 0] - x0] = False
    km = distance_transform_edt(away)[cut] * b.pixel_m(c) / 1000 if len(road) else np.full(img.shape, np.inf)
    img[km > SURVEY_KM] += 100
    img[f["elevation"][cut] <= 0] = 0
    Image.fromarray(img.astype(np.uint8)).save(f"{out}/risk/{c}.png", optimize=True)
    return float((img == 0).mean()), float((img > 100).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/risk")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--no-map", action="store_true", help="test only, do not draw the map images")
    a = ap.parse_args()
    D = np.load(f"{a.data}/risk.npz")
    X, kind, cell, state, names, states = (D[k] for k in ("X", "kind", "cell", "state", "features", "states"))
    land = (kind == 2) & (D["road_km"][:, 1] <= SURVEY_KM)
    names, states = names.tolist(), states.tolist()
    slope, rng, everything = X[:, names.index("slope")], np.random.default_rng(0), np.arange(len(X))

    lock, test = locked(cell, state), {}
    runs = {"unseen map sheets": held_out(X, kind, GroupKFold(5).split(X, groups=cell)),
            "locked map sheets": held_out(X, kind, [(everything[~lock], everything[lock])]),
            "unseen state": held_out(X, kind, [(everything[state != i], everything[state == i]) for i in range(len(states))])}
    for t, (s, _) in runs.items():
        for n, k in [("", np.isfinite(s))] + [(", " + n, np.isfinite(s) & (state == i)) for i, n in enumerate(states)]:
            if t + n != "unseen state":                  # scores from three different models do not share a scale
                test[t + n] = report({"model": s[k], "slope": slope[k]}, kind[k], cell[k], rng)
    for n, r in test.items():
        m, s = r["model"], r["slope"]
        print(f"{n}: {r['landslides']} landslides, {r['sheets']} sheets | AUC {m['auc']:.3f} ({m['auc_range'][0]:.3f}-{m['auc_range'][1]:.3f}) slope {s['auc']:.3f}"
              f" gain {m['auc_gain_range'][0]:+.3f}..{m['auc_gain_range'][1]:+.3f} | top20 {m['top20']:.2f} slope {s['top20']:.2f}", flush=True)
    S, models = runs["unseen map sheets"]
    beats = lambda r: r["model"]["auc_gain_range"][0] > 0
    low = [n for n in states if not beats(r := test[f"unseen map sheets, {n}"]) or r["model"]["auc_range"][0] < MIN_AUC]

    # what each class meant on unseen sheets
    steps = np.quantile(S[land], np.arange(1, STEPS) / STEPS)
    share = {n: (np.bincount(np.digitize(np.digitize(S[k], steps), np.array(BREAKS) * STEPS), minlength=5) / k.sum()).round(3).tolist() for n, k in (("land", land), ("landslides", kind == 1))}
    print("class: share of land / of landslides", dict(zip(CLASSES, zip(*share.values()))), "| low confidence:", low)

    mk = kind < 2
    drop = {}
    for j, n in enumerate(names):                        # how much the score falls on unseen sheets when one input is shuffled
        T = S.copy()
        for m, te in models:
            P = X[te]
            P[:, j] = rng.permutation(P[:, j])
            T[te] = m.score(P)
        drop[n] = round(float(roc_auc_score(kind[mk], S[mk]) - roc_auc_score(kind[mk], T[mk])), 4)
    print("importance", dict(sorted(drop.items(), key=lambda t: -t[1])[:12]))

    cells = {}
    for c in np.unique(cell):
        k = (cell == c) & mk
        n = int((kind[k] == 1).sum())
        cells[str(c)] = [int(state[k][0]), n, round(float(roc_auc_score(kind[k], S[k])), 2) if n >= 10 else None]
    os.makedirs(f"{a.out}/models", exist_ok=True)
    os.makedirs(f"{a.out}/risk", exist_ok=True)
    with open(f"{a.out}/models/risk.json", "w") as h:
        json.dump({"classes": CLASSES, "breaks": BREAKS, "steps": STEPS, "passed": beats(test["unseen map sheets"]) and beats(test["locked map sheets"]),
                   "low_confidence": low, "class_share": share, "survey_km": SURVEY_KM, "importance": drop, "test": test,
                   "states": states, "cells_are": ["state", "known landslides", "AUC on this sheet when unseen, null below 10 landslides"], "cells": cells}, h, indent=1)
    if a.no_map:
        return
    fold = {}
    for i, (m, te) in enumerate(models):
        m.parts[1].n_jobs = 2
        joblib.dump(m, f"{a.data}/risk_model_{i}.joblib")
        fold |= {str(c): i for c in np.unique(cell[te])}
    r = np.load(f"{a.data}/roads.npz")
    road = np.unique(np.concatenate([np.stack(b.to_px(r[k][:, 0], r[k][:, 1]), 1).astype(np.int32) for k in ("main", "rest")]), axis=0)

    def jobs():
        for c in sorted(cells, key=fold.get):            # sheets of one fold together, so each worker seldom reloads a model
            x0, y0, x1, y1 = b.window(int(c))
            yield int(c), fold[c], a.data, a.out, steps, road[((road >= [x0, y0]) & (road < [x1, y1])).all(1)]

    os.environ["OMP_NUM_THREADS"] = "2"                  # for the worker processes
    with ProcessPoolExecutor(5) as ex:
        gaps, unsurveyed = np.array(list(ex.map(draw, jobs()))).T
    size = sum(os.path.getsize(f"{a.out}/risk/{c}.png") for c in cells)
    print(len(gaps), "map sheets,", size // 2 ** 20, "MB, worst share without data", round(gaps.max(), 3), "| over", SURVEY_KM, "km from a road:", round(unsurveyed.mean(), 2))


if __name__ == "__main__":
    main()
