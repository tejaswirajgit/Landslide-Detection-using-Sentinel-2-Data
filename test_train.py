"""python test_train.py : checks the metric, threshold and preprocessing maths."""
import numpy as np, torch
from train import SixFeatures, THRESHOLDS, confusion, scores

y = torch.tensor([[[1, 1, 0, 0]]], dtype=torch.uint8)
p = torch.tensor([[[0.9, 0.3, 0.7, 0.1]]])
k = int(np.flatnonzero(THRESHOLDS == 0.5)[0])
assert confusion(p, y)[k].tolist() == [1, 1, 1]
assert scores(1, 1, 1) == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "iou": 1 / 3}
assert scores(0, 0, 0)["f1"] == 0

# Slope must come from band 12 and elevation from band 13 (the notebooks mixed them up at inference).
x = torch.rand(2, 14, 8, 8)
x[:, 12] = 0
f = SixFeatures()(x)
assert f.shape == (2, 6, 8, 8) and torch.all(f[:, 4] == 1) and not torch.all(f[:, 5] == 1)
assert torch.isfinite(SixFeatures()(torch.zeros(1, 14, 8, 8))).all()
print("ok")
