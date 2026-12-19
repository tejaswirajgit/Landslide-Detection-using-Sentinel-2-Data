"""Landslide segmentation on Landslide4Sense: train, evaluate, export for the browser demo.

Protocol: fit on Train (3799), pick checkpoint and threshold on Valid (245), score Test (800) once.
Runs unattended on a Kaggle GPU; downloads the data from Zenodo if it is not already attached.
"""
import argparse, glob, json, os, random, subprocess, sys, time, urllib.request, zipfile

if os.path.exists("/kaggle"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "onnx", "onnxruntime", "onnxscript"], check=True)

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from concurrent.futures import ThreadPoolExecutor

ZENODO = "https://zenodo.org/records/10463239/files/{}Data.zip?download=1"
CACHE = "/tmp/l4s" if os.path.exists("/kaggle") else "data"  # not /kaggle/working: that is saved as kernel output
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


# ---------------------------------------------------------------- data
def find_split(root, split):
    """Directory holding img/ and mask/ for a split, or None."""
    hits = glob.glob(f"{root}/**/{split}Data/img", recursive=True)
    return os.path.dirname(hits[0]) if hits else None


def load_split(root, split, limit=None):
    d = find_split(root, split) or find_split(CACHE, split)
    if d is None:
        os.makedirs(CACHE, exist_ok=True)
        z = f"{CACHE}/{split}.zip"
        print("downloading", split, flush=True)
        urllib.request.urlretrieve(ZENODO.format(split), z)
        with zipfile.ZipFile(z) as f:
            f.extractall(CACHE)
        os.remove(z)
        d = find_split(CACHE, split)
    ids = sorted((int(p.rsplit("_", 1)[1][:-3]) for p in glob.glob(f"{d}/img/*.h5")))[:limit]

    def read(i):
        with h5py.File(f"{d}/img/image_{i}.h5") as a, h5py.File(f"{d}/mask/mask_{i}.h5") as b:
            return np.nan_to_num(a["img"][:]).astype(np.float32).transpose(2, 0, 1), b["mask"][:].astype(np.uint8)

    with ThreadPoolExecutor(8) as ex:
        xs, ys = zip(*ex.map(read, ids))
    print(split, len(ids), "patches", flush=True)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), ids


# ---------------------------------------------------------------- models
class SixFeatures(nn.Module):
    """Input features of the original notebooks: RGB, NDVI, slope, elevation, scaled by each patch's own max."""

    def forward(self, x):
        def scale(b):
            return 1 - 2 * b / b.amax((1, 2, 3), keepdim=True).clamp(min=1e-6)
        red, nir = x[:, 3:4], x[:, 7:8]
        s = nir + red
        ndvi = (nir - red) / torch.where(s.abs() < 1e-6, torch.ones_like(s), s)
        return torch.cat([scale(x[:, [3, 2, 1]]), ndvi, scale(x[:, 12:13]), scale(x[:, 13:14])], 1)


class Standardize(nn.Module):
    """All 14 bands, z-scored with Train statistics. Clipped because Valid/Test bands 8-9 have far heavier tails."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.view(1, -1, 1, 1))
        self.register_buffer("std", std.view(1, -1, 1, 1))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-5, 5)


class NotebookUNet(nn.Module):
    """PyTorch port of the Keras U-Net in notebooks/ (16-256 filters, dropout, no batch norm)."""

    def __init__(self, c_in):
        super().__init__()
        w, drop = [16, 32, 64, 128, 256], [0.1, 0.1, 0.2, 0.2, 0.3]

        def block(i, o, p):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Dropout(p), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())
        self.down = nn.ModuleList(block(i, o, p) for i, o, p in zip([c_in] + w, w, drop))
        self.up = nn.ModuleList(nn.ConvTranspose2d(2 * o, o, 2, 2) for o in w[-2::-1])
        self.dec = nn.ModuleList(block(2 * o, o, p) for o, p in zip(w[-2::-1], drop[-2::-1]))
        self.head = nn.Conv2d(w[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


class Upscale2x(nn.Module):
    """Run the network at 256 px: most landslides here are a few pixels wide and vanish at stride 32."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return F.avg_pool2d(self.net(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)), 2)


class LiveBands(nn.Module):
    """Ignore B1, B9 and B10: atmospheric 60 m bands. B10 is absent from the free Sentinel-2 L2A product used for live maps."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("keep", torch.tensor([1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]))

    def forward(self, x):
        return self.net(x.index_select(1, self.keep))


LIVE = "unet_effb0_2x_live"

# name: (description, six-feature input?, augment + Dice?, network)
EXPERIMENTS = {
    "notebook_unet": ("U-Net, 6 features (original notebook recipe)", True, False, lambda: NotebookUNet(6)),
    "unet_14band": ("+ all 14 bands, global normalisation", False, False, lambda: NotebookUNet(14)),
    "unet_14band_aug": ("+ flips/rotations, BCE + Dice loss", False, True, lambda: NotebookUNet(14)),
    "deeplabv3p_effb0": ("DeepLabV3+, ImageNet EfficientNet-B0", False, True,
                         lambda: smp.DeepLabV3Plus("efficientnet-b0", encoder_weights="imagenet", in_channels=14)),
    "unet_effb0": ("U-Net, ImageNet EfficientNet-B0", False, True,
                   lambda: smp.Unet("efficientnet-b0", encoder_weights="imagenet", in_channels=14)),
    "unet_effb0_2x": ("+ patches upscaled 2x", False, True,
                      lambda: Upscale2x(smp.Unet("efficientnet-b0", encoder_weights="imagenet", in_channels=14))),
    LIVE: ("Same, without bands B1, B9, B10 (for live imagery)", False, True,
           lambda: LiveBands(Upscale2x(smp.Unet("efficientnet-b0", encoder_weights="imagenet", in_channels=11)))),
}


# ---------------------------------------------------------------- metrics
def confusion(prob, y):
    """TP, FP, FN at every threshold, pooled over all pixels -> (T, 3)."""
    y = y.bool()
    out = []
    for t in THRESHOLDS:
        p = prob > float(t)
        tp = (p & y).sum().item()
        out.append((tp, p.sum().item() - tp, y.sum().item() - tp))
    return np.array(out, dtype=np.int64)


def scores(tp, fp, fn):
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1)}


@torch.no_grad()
def predict(model, x, bs=64):
    model.eval()
    return torch.cat([torch.sigmoid(model(b.to(DEV)).float())[:, 0].cpu() for b in x.split(bs)])


# ---------------------------------------------------------------- training
def augment(x, y):
    if random.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    k = random.randrange(4)
    return x.rot90(k, (-2, -1)), y.rot90(k, (-2, -1))


def train(name, seed, data, stats, epochs, bs=32):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    _, six, strong, build = EXPERIMENTS[name]
    (xt, yt), (xv, yv) = data
    model = nn.Sequential(SixFeatures() if six else Standardize(*stats), build()).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    steps = len(range(0, len(xt) - bs + 1, bs)) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    amp = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    best, hist = {"f1": -1.0}, []
    for ep in range(epochs):
        model.train()
        total = 0.0
        order = torch.randperm(len(xt))
        for s in range(0, len(xt) - bs + 1, bs):
            i = order[s:s + bs]
            x, y = xt[i].to(DEV), yt[i].to(DEV).float()
            if strong:
                x, y = augment(x, y)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                z = model(x)[:, 0].float()
            loss = F.binary_cross_entropy_with_logits(z, y)
            if strong:
                p = torch.sigmoid(z)
                loss = loss + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            opt.zero_grad()
            amp.scale(loss).backward()
            amp.step(opt)
            amp.update()
            sched.step()
            total += loss.item()
        f1 = [scores(*c)["f1"] for c in confusion(predict(model, xv), yv)]
        k = int(np.argmax(f1))
        hist.append({"loss": total / (steps // epochs), "val_f1": f1[k]})
        if f1[k] > best["f1"]:
            best = {"f1": f1[k], "epoch": ep, "threshold": float(THRESHOLDS[k]),
                    "state": {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}}
    model.load_state_dict(best.pop("state"))
    return model, best, hist


# ---------------------------------------------------------------- export
def export_onnx(model, path, check_x):
    """Raw 14-band reflectance in, probability out. Weights are stored as fp16 (half the download) and cast back at load."""
    import onnx, onnxruntime
    from onnx import numpy_helper as nh
    full = nn.Sequential(model, nn.Sigmoid()).cpu().eval()
    torch.onnx.export(full, (check_x[:1],), path, input_names=["bands"], output_names=["prob"], opset_version=17, dynamo=False)
    m = onnx.load(path)
    casts = []
    for t in m.graph.initializer:
        a = nh.to_array(t)
        if a.dtype == np.float32 and a.size > 64:
            name = t.name
            t.CopyFrom(nh.from_array(a.astype(np.float16), name + "_fp16"))
            casts.append(onnx.helper.make_node("Cast", [name + "_fp16"], [name], to=onnx.TensorProto.FLOAT))
    nodes = casts + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    sess = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    with torch.no_grad():
        for x in check_x:
            worst = max(worst, float(np.abs(sess.run(None, {"bands": x[None].numpy()})[0] - full(x[None]).numpy()).max()))
    assert worst < 0.02, f"ONNX output drifted from PyTorch by {worst}"
    return worst


def export_samples(x, y, prob, ids, thr, out, n_pos=12, n_neg=4):
    """Random Test patches for the demo (fixed seed, not hand-picked): bands as uint16 per-band scaled, then the mask."""
    from PIL import Image
    os.makedirs(f"{out}/samples", exist_ok=True)
    rng, has = np.random.default_rng(0), y.flatten(1).any(1).numpy()
    pick = [int(i) for pool, n in ((np.flatnonzero(has), n_pos), (np.flatnonzero(~has), n_neg))
            for i in rng.choice(pool, min(n, len(pool)), replace=False)]
    index = []
    for i in pick:
        a = x[i].numpy()
        lo, hi = a.min((1, 2)), a.max((1, 2))
        span = np.where(hi > lo, hi - lo, 1)
        q = np.round((a - lo[:, None, None]) / span[:, None, None] * 65535).astype("<u2")
        with open(f"{out}/samples/{ids[i]}.bin", "wb") as f:
            f.write(q.tobytes() + y[i].numpy().tobytes())
        rgb = a[[3, 2, 1]]
        p2, p98 = np.percentile(rgb, (2, 98))
        Image.fromarray((np.clip((rgb - p2) / max(p98 - p2, 1e-6), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)).save(f"{out}/samples/{ids[i]}.png")
        p = prob[i] > thr
        index.append({"id": ids[i], "lo": lo.tolist(), "span": span.tolist(), "pred_px": int(p.sum()), "true_px": int(y[i].sum())})
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--limit", type=int, help="patches per split, for a smoke test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    xt, yt, _ = load_split(a.data, "Train", a.limit)
    xv, yv, _ = load_split(a.data, "Valid", a.limit)
    xs, ys, ids = load_split(a.data, "Test", a.limit)
    stats = xt.mean((0, 2, 3)), xt.std((0, 2, 3))

    # Fail in the first minute, not after hours of training, if this machine cannot export.
    for name in a.only:
        export_onnx(nn.Sequential(Standardize(*stats), EXPERIMENTS[name][3]()) if not EXPERIMENTS[name][1]
                    else nn.Sequential(SixFeatures(), EXPERIMENTS[name][3]()), f"{a.out}/check.onnx", xs[:2])
    os.remove(f"{a.out}/check.onnx")

    runs, champion, live = [], None, None
    for name in a.only:
        for seed in range(a.seeds):
            t0 = time.time()
            model, best, hist = train(name, seed, ((xt, yt), (xv, yv)), stats, a.epochs)
            c = confusion(predict(model, xs), ys)
            k = int(np.flatnonzero(np.isclose(THRESHOLDS, best["threshold"]))[0])
            runs.append({"name": name, "label": EXPERIMENTS[name][0], "seed": seed, "valid": best, "test": scores(*c[k].tolist()),
                         "params_m": sum(p.numel() for p in model.parameters()) / 1e6, "minutes": (time.time() - t0) / 60, "history": hist})
            print(f"{name} seed {seed}: valid F1 {best['f1']:.4f} @ {best['threshold']} | test", {m: round(v, 4) for m, v in runs[-1]["test"].items()}, flush=True)
            # The demo model is chosen on Valid, never on Test.
            if champion is None or best["f1"] > champion[1]["f1"]:
                champion = (model.cpu(), best, name, seed)
                torch.save(model.state_dict(), f"{a.out}/model.pt")
            if name == LIVE and (live is None or best["f1"] > live[1]["f1"]):
                live = (model.cpu(), best, seed)
                torch.save(model.state_dict(), f"{a.out}/live.pt")
            json.dump({"runs": runs}, open(f"{a.out}/runs.json", "w"))

    model, best, name, seed = champion
    prob = predict(model.to(DEV), xs)
    drift = export_onnx(model.cpu(), f"{a.out}/model.onnx", xs[:8])
    if live:
        export_onnx(live[0].cpu(), f"{a.out}/live.onnx", xs[:8])
    table = []
    for n in a.only:
        r = [q for q in runs if q["name"] == n]
        table.append({"name": n, "label": r[0]["label"], "params_m": r[0]["params_m"], "seeds": len(r),
                      **{m: [float(np.mean([q["test"][m] for q in r])), float(np.std([q["test"][m] for q in r]))] for m in r[0]["test"]}})
    json.dump({"table": table, "demo": {"name": name, "label": EXPERIMENTS[name][0], "seed": seed, "threshold": best["threshold"], "onnx_max_drift": drift},
               "live": live and {"seed": live[2], "threshold": live[1]["threshold"]},
               "samples": export_samples(xs, ys, prob, ids, best["threshold"], a.out)}, open(f"{a.out}/results.json", "w"), indent=1)
    print("done", name, "seed", seed, "onnx drift", drift, flush=True)


if __name__ == "__main__":
    main()
