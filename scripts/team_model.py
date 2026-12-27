"""Tell white jerseys, other jerseys and refs apart from a cutout of one person.

A color average of the chest gets fooled: on a running player half the patch is
floor, and yellow gym lights make white look tan. This small convolutional
network (CNN) looks at the whole cutout, so it learns where the jersey is and
what white looks like in different gyms.

Trained on the player and ref boxes reviewed in label_players.py. Labels are in
data/labeling/players/teams.csv: frame, box coordinates (YOLO style) and
0 = colored or dark jersey, 1 = white jersey, 2 = ref.

It only knows jersey colors it has seen. Before the gray and red uniforms were
in training it called gray white, so check the first clip against an opponent
in a new color.

Usage:
    python scripts/team_model.py
    python scripts/team_model.py --hold-out 3708160     (test on a game it never saw)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = "runs/team/wwu/team.pt"
SIZE = (48, 96)          # cutout width, height
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TeamNet(nn.Module):
    """Four rounds of: look for local patterns, then halve the picture. Then one layer that decides."""

    def __init__(self, w: int = 24) -> None:
        super().__init__()

        def block(a: int, b: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(block(3, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * w * 6 * 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.f((x - 0.45) / 0.25))


def cutout(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = np.round(box).astype(int)
    crop = img[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
    if min(crop.shape[:2]) < 2:
        return np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    return cv2.resize(crop, SIZE, interpolation=cv2.INTER_AREA)


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(crops).permute(0, 3, 1, 2).float().to(DEVICE) / 255


def augment(x: torch.Tensor) -> torch.Tensor:
    """Change every cutout a little each time it's seen, so the network can't memorize them."""
    n, d = len(x), x.device
    u = lambda *s: torch.rand(*s, device=d) - 0.5
    x = torch.where((torch.rand(n, device=d) < 0.5)[:, None, None, None], x.flip(3), x)
    th = torch.zeros(n, 2, 3, device=d)                       # shift and zoom: boxes are never perfectly tight
    sc = 1 + 0.3 * u(n, 2)
    th[:, 0, 0], th[:, 1, 1], th[:, :, 2] = sc[:, 0], sc[:, 1], 0.24 * u(n, 2)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = x * (1 + 0.5 * u(n, 1, 1, 1)) * (1 + 0.25 * u(n, 3, 1, 1)) + 0.1 * u(n, 1, 1, 1)    # gym lighting
    other, m = x[torch.randperm(n, device=d)], torch.rand(n, device=d)       # someone standing in the way
    row = torch.arange(SIZE[1], device=d)[None, None, :, None] > 55
    col = torch.arange(SIZE[0], device=d)[None, None, None, :] > 33
    block = ((m < 0.3)[:, None, None, None] & row) | ((m > 0.75)[:, None, None, None] & col)
    x = torch.where(block, other, x)
    blur = F.avg_pool2d(x, (1, 7), 1, (0, 3))                 # motion blur
    return torch.where((torch.rand(n, device=d) < 0.3)[:, None, None, None], blur, x).clamp(0, 1)


def fit(X: torch.Tensor, y: torch.Tensor, epochs: int, batch: int = 128) -> TeamNet:
    torch.manual_seed(0)
    net, n = TeamNet().to(DEVICE), len(X)
    count = torch.bincount(y, minlength=3).float()
    weight = count.sum() / (3 * count)                        # refs are rarer, so each one counts more
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    steps = n // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps)
    for _ in range(epochs):
        order = torch.randperm(n, device=X.device)
        for i in range(steps):
            j = order[i * batch:(i + 1) * batch]
            loss = F.cross_entropy(net(augment(X[j])), y[j], weight=weight, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def load(path: str = WEIGHTS) -> TeamNet:
    net = TeamNet().to(DEVICE)
    net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return net.eval()


@torch.no_grad()
def predict(net: TeamNet, crops: np.ndarray) -> np.ndarray:
    """Chance of (colored, white, ref) for each cutout, averaged with its mirror image."""
    if len(crops) == 0:
        return np.zeros((0, 3), np.float32)
    out = [(net(a).softmax(1) + net(a.flip(3)).softmax(1)) / 2 for a in to_tensor(crops).split(512)]
    return torch.cat(out).cpu().numpy()


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--hold-out", nargs="*", default=[], help="Game ids to test on instead of train on")
    p.add_argument("--out", default=None, help=f"Where to save (default {WEIGHTS}, or nowhere with --hold-out)")
    args = p.parse_args(argv)
    d = pd.read_csv(args.root / "players" / "teams.csv")
    crops = np.zeros((len(d), SIZE[1], SIZE[0], 3), np.uint8)
    for stem, g in d.groupby("stem"):
        img = cv2.imread(str(args.root / "images" / f"{stem}.jpg"))
        h, w = img.shape[:2]
        for i, r in g.iterrows():
            crops[i] = cutout(img, ((r.cx - r.w / 2) * w, (r.cy - r.h / 2) * h, (r.cx + r.w / 2) * w, (r.cy + r.h / 2) * h))
    test = d.stem.str[1:].str.split("_").str[0].isin(args.hold_out).to_numpy()
    y = torch.from_numpy(d.label.to_numpy()).long().to(DEVICE)
    X = to_tensor(crops)
    net = fit(X[~test], y[~test], args.epochs)
    print(f"trained on {(~test).sum()} cutouts")
    if test.any():
        pred, true = predict(net, crops[test]).argmax(1), d.label.to_numpy()[test]
        print(f"unseen games {' '.join(args.hold_out)}: {np.mean(pred == true):.1%} right of {test.sum()}")
        print(pd.crosstab(pd.Series(true, name="label"), pd.Series(pred, name="network said")).to_string())
    out = args.out or (None if args.hold_out else WEIGHTS)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), out)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
