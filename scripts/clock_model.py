"""A small network that reads the panel above the basket: game clock on top, shot clock below.

Ordinary text readers can't read digits made of lit bars, so this one learns on drawn panels first
(tilt, blur, glare, dim edges), where the answer is always known. read_clock.py then teaches it with
real ones: readings that fit the countdown have to be right, so they become training examples.

Usage:
    python scripts/clock_model.py            train on drawn panels, saves runs/clock/wwu/clock.pt
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

WEIGHTS = Path("runs/clock/wwu/clock.pt")
W, H = 48, 80
BLANK = 10
HEADS = [11, 11, 11, 11, 3, 11, 11]         # four clock digits, kind, two shot clock digits
COLON, POINT, OTHER = 0, 1, 2               # 5:46, 54.6, or not a clock at all
#        top, top right, bottom right, bottom, bottom left, top left, middle
BARS = {0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg",
        9: "abcdfg"}
LETTERS = ["abcefg", "adef", "bcdef", "defg", "bcefg", "cdefg", "aefg", "adefg", "bcdefg", "ef"]


def draw_bars(img: np.ndarray, bars: str, x: float, y: float, w: float, h: float, thick: int, color, slant: float) -> None:
    p = {"tl": (0, 0), "tr": (1, 0), "ml": (0, .5), "mr": (1, .5), "bl": (0, 1), "br": (1, 1)}
    ends = {"a": ("tl", "tr"), "b": ("tr", "mr"), "c": ("mr", "br"), "d": ("bl", "br"), "e": ("ml", "bl"),
            "f": ("tl", "ml"), "g": ("ml", "mr")}
    at = {k: np.array([x + u * w + slant * (1 - v) * h, y + v * h]) for k, (u, v) in p.items()}
    for s in bars:
        a, b = at[ends[s][0]], at[ends[s][1]]
        cut = (b - a) * 0.1
        cv2.line(img, tuple(np.round(a + cut).astype(int)), tuple(np.round(b - cut).astype(int)), color, thick, cv2.LINE_AA)


def drawn(rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    """One made up panel and its answer."""
    k = 4                                                     # draw big, then shrink
    img = np.zeros((80 * k, 60 * k, 3), np.uint8)
    img[:] = rng.integers(5, 50, 3)
    kind = rng.choice([COLON, POINT, OTHER], p=[0.7, 0.12, 0.18])
    top = tuple(int(v) for v in (rng.integers(20, 110), rng.integers(70, 180), rng.integers(215, 256)))
    low = tuple(int(v) for v in (rng.integers(40, 130), rng.integers(10, 80), rng.integers(215, 256)))
    slant = rng.uniform(-0.02, 0.14)
    right, y0 = 50 * k, 10 * k
    h1, h2 = rng.uniform(14, 18) * k, rng.uniform(24, 31) * k
    w1, w2 = h1 * rng.uniform(0.34, 0.48), h2 * rng.uniform(0.36, 0.5)
    step1, step2 = w1 * rng.uniform(1.4, 1.65), w2 * rng.uniform(1.35, 1.6)
    t1, t2 = int(rng.integers(6, 11)), int(rng.integers(9, 16))
    digits = [BLANK] * 4
    if kind == COLON:
        s = int(rng.integers(0, 1201))
        digits = [s // 600 if s >= 600 else BLANK, s // 60 % 10, s % 60 // 10, s % 10]
    elif kind == POINT:
        s = int(rng.integers(0, 600))
        digits = [BLANK, s // 100 if s >= 100 else BLANK, s // 10 % 10, s % 10]
    dot = step1 * rng.uniform(0.3, 0.6)
    xs = [right - w1 - step1 * 3 - dot, right - w1 - step1 * 2 - dot, right - w1 - step1, right - w1]
    if kind == POINT:
        xs[2] -= dot
    if kind == OTHER:
        if rng.random() < 0.6:
            for i in range(int(rng.integers(3, 5))):
                draw_bars(img, str(rng.choice(LETTERS)), xs[3 - i], y0, w1, h1, t1, top, 0)
        else:
            for i in range(2):
                draw_bars(img, BARS[int(rng.integers(0, 10))], xs[3 - i], y0, w1, h1, t1, top, slant)
    for d, x in zip(digits, xs):
        if d != BLANK:
            bars = BARS[d] + ("f" if d == 7 and rng.random() < 0.4 else "")
            draw_bars(img, bars, x, y0, w1, h1, t1, top, slant)
    if kind == COLON:
        cx = xs[2] - dot * 0.6 + slant * h1 / 2
        for v in (0.3, 0.72):
            cv2.circle(img, (int(cx), int(y0 + v * h1)), max(t1 // 2, 2), top, -1, cv2.LINE_AA)
    elif kind == POINT:
        cv2.circle(img, (int(xs[3] - dot * 0.6), int(y0 + h1)), max(t1 // 2, 2), top, -1, cv2.LINE_AA)
    y1 = y0 + h1 + rng.uniform(3, 8) * k
    n = int(rng.integers(0, 31)) if kind != OTHER else int(rng.integers(0, 100))
    shot = [n // 10 if n >= 10 else BLANK, n % 10]
    for d, x in zip(shot, (right - w2 - step2, right - w2)):
        if d != BLANK:
            draw_bars(img, BARS[d], x, y1, w2, h2, t2, low, slant)
    # seen from the side the far edge goes dim
    if rng.random() < 0.4:
        edge = int(right - rng.uniform(0.75, 1.05) * (step2 + w2))
        img[:, :max(edge, 0)] = (img[:, :max(edge, 0)] * rng.uniform(0.1, 0.6)).astype(np.uint8)
    lit = np.argwhere(img[..., 2] > 150)
    (ya, xa), (yb, xb) = lit.min(0), lit.max(0)
    if rng.random() < 0.5:                                    # signs and the wall next to the box
        c = tuple(int(v) for v in rng.integers(60, 256, 3))
        x = int(xa - rng.uniform(4, 12) * k) if rng.random() < 0.5 else None
        cv2.rectangle(img, (0, 0) if x is not None else (int(xb + rng.uniform(2, 8) * k), 0),
                      (max(x, 0), int(rng.uniform(0.2, 1) * 80 * k)) if x is not None else (60 * k, 40 * k), c, -1)
    j = rng.uniform(-2, 2, 8).reshape(4, 2) * k
    src = np.float32([[xa, ya], [xb, ya], [xb, yb], [xa, yb]]) + np.float32([[-3, -3], [3, -3], [3, 3], [-3, 3]]) * k
    m = cv2.getPerspectiveTransform((src + j).astype(np.float32), np.float32([[0, 0], [28, 0], [28, 56], [0, 56]]))
    small = cv2.warpPerspective(cv2.GaussianBlur(img, (0, 0), 1.6), m, (28, 56), flags=cv2.INTER_AREA)
    if rng.random() < 0.35:                                   # the camera is panning
        n = int(rng.integers(2, 6))
        small = cv2.blur(small, (n, 1))
    small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 1.0)).astype(float)
    small = small * rng.uniform(0.7, 1.15) + rng.normal(0, rng.uniform(2, 12), small.shape)
    if kind == OTHER:
        shot = [BLANK, BLANK]
    return np.clip(small, 0, 255).astype(np.uint8), digits + [int(kind)] + shot


def prepare(crop: np.ndarray) -> np.ndarray:
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)


def trim(crop: np.ndarray) -> np.ndarray:
    """Cut a real crop down to the lit digits, the way the drawn ones are."""
    c = crop.astype(int)
    lit = (c[..., 2] > 150) & (c[..., 2] - c[..., 1] > 60) & (c[..., 2] - c[..., 0] > 30)
    lit = cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(lit)
    if n < 2:
        return crop
    big = st[1:][st[1:, 4] > 0.15 * st[1:, 4].max()]
    x0, y0 = big[:, 0].min(), big[:, 1].min()
    x1, y1 = (big[:, 0] + big[:, 2]).max(), (big[:, 1] + big[:, 3]).max()
    return crop[max(y0 - 3, 0):y1 + 3, max(x0 - 3, 0):x1 + 3]


class ClockNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers, a = [], 3
        for b in (16, 32, 64, 96):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                       nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
            a = b
        self.body = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.3), nn.Linear(96 * (W // 16) * (H // 16), 256), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(256, n) for n in HEADS])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        z = self.body(x.float() / 255 - 0.4)
        return [h(z) for h in self.heads]


def fit(net: ClockNet, x: np.ndarray, y: np.ndarray, epochs: int, lr: float, device: str) -> None:
    """y is (n, 7), -1 where the answer isn't known."""
    # everything goes on the graphics card once, copying batch by batch was most of the run time
    xt = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).contiguous()
    yt = torch.from_numpy(y).long().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    batch = min(256, len(xt))
    steps = epochs * (len(xt) // batch)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    known = [bool((yt[:, i] >= 0).any()) for i in range(len(HEADS))]
    loss_of = nn.CrossEntropyLoss(ignore_index=-1, reduction="sum")
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(xt), device=device)[:len(xt) // batch * batch].split(batch):
            t = yt[idx]
            with torch.autocast(device, enabled=device == "cuda"):
                out = net(xt[idx])
            out = [o.float() for o in out]
            loss = sum(loss_of(o, t[:, i]) for i, o in enumerate(out) if known[i]) / batch
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            plan.step()


@torch.no_grad()
def predict(net: ClockNet, x: np.ndarray, device: str) -> list[np.ndarray]:
    """Probabilities for each head."""
    net.eval()
    out = [[] for _ in HEADS]
    for i in range(0, len(x), 512):
        for k, o in enumerate(net(torch.from_numpy(x[i:i + 512]).permute(0, 3, 1, 2).to(device))):
            out[k].append(o.softmax(1).cpu().numpy())
    return [np.concatenate(o) for o in out]


def many_drawn(n: int, seed: int, jobs: int = 5) -> tuple[np.ndarray, np.ndarray]:
    with ProcessPoolExecutor(jobs) as pool:
        x, y = zip(*pool.map(drawn_set, [n // jobs] * jobs, range(seed, seed + jobs)))
    return np.concatenate(x), np.concatenate(y)


def drawn_set(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    x, y = zip(*(drawn(rng) for _ in range(n)))
    return np.stack([prepare(i) for i in x]), np.array(y)


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = many_drawn(30000, 0)
    net = ClockNet().to(device)
    fit(net, x, y, 8, 2e-3, device)
    vx, vy = many_drawn(2000, 100)
    right = np.stack([p.argmax(1) for p in predict(net, vx, device)], 1) == vy
    print(f"drawn panels it never saw: whole panel right {right.all(1).mean():.1%}")
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), WEIGHTS)
    print(f"wrote {WEIGHTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
