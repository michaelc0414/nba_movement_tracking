"""A small network that reads jersey numbers, trained on jerseys it draws itself.

Drawing them means the answer is always known and nothing has to be labeled by hand. It also gets
plenty of jerseys where the number is missing or half hidden, so it learns to say it can't tell.

Usage:
    python scripts/number_model.py          trains and saves runs/number/wwu/number.pt
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

WEIGHTS = Path("runs/number/wwu/number.pt")
SIDE = 64
BLANK, HIDDEN = 10, 11                       # tens digit: 0-9, none (single digit number), can't see a number
FONTS = ["impact.ttf", "arialbd.ttf", "ariblk.ttf", "bahnschrift.ttf", "verdanab.ttf", "tahomabd.ttf", "framd.ttf"]


def _fonts() -> list[str]:
    return [str(f) for f in (Path("C:/Windows/Fonts") / n for n in FONTS) if f.exists()]


def drawn(rng: np.random.Generator, fonts: list[str]) -> tuple[np.ndarray, int, int]:
    """One made up chest or back, with its tens and ones digit."""
    k = 3
    n = SIDE * k
    img = np.zeros((n, n, 3), np.uint8)
    img[:] = rng.integers(0, 256, 3)
    for _ in range(int(rng.integers(1, 5))):                      # floor, crowd, signs
        a, b = rng.integers(0, n, (2, 2))
        cv2.rectangle(img, tuple(map(int, a)), tuple(map(int, b)), tuple(map(int, rng.integers(0, 256, 3))), -1)
    light = rng.random() < 0.5
    shirt = rng.integers(170, 245) + rng.integers(-15, 16, 3) if light else rng.integers(8, 60) + rng.integers(-6, 7, 3)
    gap = rng.uniform(90, 190) if light else rng.uniform(22, 170)
    ink = np.clip(shirt + (-1 if light else 1) * gap * rng.uniform(0.6, 1.1, 3), 0, 255)
    cx, half = n * rng.uniform(0.38, 0.62), n * rng.uniform(0.24, 0.42)
    lean = rng.uniform(-0.15, 0.15) * n
    body = np.array([[cx - half * .75 + lean, 0], [cx + half * .75 + lean, 0], [cx + half + lean / 2, n * .3],
                     [cx + half, n], [cx - half, n], [cx - half + lean / 2, n * .3]])
    layer = Image.new("RGB", (n, n), tuple(int(v) for v in np.clip(shirt, 0, 255)[::-1]))
    d = ImageDraw.Draw(layer)
    show = rng.random() < 0.72
    tens, ones = HIDDEN, 0
    if show:
        value = int(rng.integers(0, 10)) if rng.random() < 0.45 else int(rng.integers(10, 56))
        font = ImageFont.truetype(str(rng.choice(fonts)), int(n * rng.uniform(0.3, 0.55)))
        edge = int(rng.integers(0, 5))
        box = d.textbbox((0, 0), str(value), font=font, stroke_width=edge)
        x = cx + lean / 3 + rng.normal(0, half * 0.28) - (box[2] + box[0]) / 2
        y = n * rng.uniform(0.3, 0.6) - (box[3] + box[1]) / 2
        trim = tuple(int(v) for v in (rng.integers(150, 256, 3) if not light else rng.integers(0, 200, 3)))
        d.text((x, y), str(value), font=font, fill=tuple(int(v) for v in ink[::-1]), stroke_width=edge, stroke_fill=trim)
        inside = min(x + box[2], cx + half, n) - max(x + box[0], cx - half, 0)
        if inside > 0.85 * (box[2] - box[0]) and y + box[3] < n * 1.02 and y + box[1] > 0:
            tens, ones = (value // 10 if value >= 10 else BLANK), value % 10
    if rng.random() < 0.4:                                        # team name across the chest
        f = ImageFont.truetype(str(rng.choice(fonts)), int(n * rng.uniform(0.08, 0.13)))
        d.text((cx - half * .6 + lean / 2, n * rng.uniform(0.08, 0.2)), "".join(rng.choice(list("WESTRNVIKG"), 7)), font=f,
               fill=tuple(int(v) for v in ink[::-1]))
    shirt_img = np.array(layer)[..., ::-1].astype(float)
    shirt_img *= 1 + 0.18 * cv2.resize(rng.normal(0, 1, (5, 5)), (n, n), interpolation=cv2.INTER_CUBIC)[..., None]
    mask = np.zeros((n, n), np.uint8)
    cv2.fillPoly(mask, [body.astype(np.int32)], 1)
    img = np.where(mask[..., None] > 0, np.clip(shirt_img, 0, 255), img).astype(np.uint8)
    if rng.random() < 0.5:                                        # an arm
        skin = np.array([60, 90, 150]) * rng.uniform(0.35, 1.5)
        a, b = (cx + rng.choice([-1, 1]) * half * rng.uniform(0.75, 1.3), 0), (cx + rng.choice([-1, 1]) * half * rng.uniform(0.7, 1.4), n)
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), tuple(map(int, np.clip(skin, 0, 255))), int(rng.integers(12, 30)))
    # turned to the side: squeeze it
    sq = rng.uniform(0.55, 1.0)
    m = cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(-14, 14), 1) @ np.array([[sq, 0, n * (1 - sq) / 2], [0, 1, 0], [0, 0, 1]])
    img = cv2.warpAffine(img, m, (n, n), borderMode=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.0, 5.0))
    if rng.random() < 0.3:
        img = cv2.blur(img, (int(rng.integers(2, 20)), 1))
    img = cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(float)
    img = img * rng.uniform(0.75, 1.2) + rng.normal(0, rng.uniform(1, 7), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), tens, ones


def drawn_set(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    rng, fonts = np.random.default_rng(seed), _fonts()
    x, t, o = zip(*(drawn(rng, fonts) for _ in range(n)))
    return np.stack(x), np.c_[t, o]


def many_drawn(n: int, seed: int, jobs: int = 5) -> tuple[np.ndarray, np.ndarray]:
    with ProcessPoolExecutor(jobs) as pool:
        x, y = zip(*pool.map(drawn_set, [n // jobs] * jobs, range(seed, seed + jobs)))
    return np.concatenate(x), np.concatenate(y)


def on_real(job: tuple[np.ndarray, np.ndarray, int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Draw numbers onto real jersey cutouts, in roughly the team's colors. Real cloth, light and blur."""
    crops, light, seed, numbers = job
    cv2.setNumThreads(1)
    rng, fonts, stamps, X, Y = np.random.default_rng(seed), _fonts(), {}, [], []
    for c, is_light in zip(crops, light):
        u = rng.random()
        v = int(rng.choice(numbers) if u < 0.5 else rng.integers(0, 10) if u < 0.65 else rng.integers(10, 56))
        f = str(rng.choice(fonts))
        if (v, f) not in stamps:
            im = Image.new("L", (260, 200))
            ImageDraw.Draw(im).text((30, 20), str(v), font=ImageFont.truetype(f, 120), fill=255)
            a = np.array(im)
            ys, xs = np.nonzero(a > 60)
            a = a[ys.min() - 9:ys.max() + 10, xs.min() - 9:xs.max() + 10]
            stamps[v, f] = a, cv2.dilate(a, np.ones((9, 9), np.uint8))
        ink_mask, edge_mask = stamps[v, f]
        sh, sw = ink_mask.shape
        h = rng.uniform(11, 24)
        w = sw / sh * h * rng.uniform(0.6, 1.15)
        cx, cy = SIDE / 2 + rng.normal(0, 5), rng.uniform(13, 38)            # numbers sit high on the back
        m = cv2.getRotationMatrix2D((0, 0), rng.uniform(-12, 12), 1)[:, :2] @ np.diag([w / sw, h / sh])
        m = 3 * np.c_[m, np.array([cx, cy]) - m @ np.array([sw / 2, sh / 2])]
        blur = rng.uniform(0.8, 4.2)
        ink_a, edge_a = (cv2.resize(cv2.GaussianBlur(cv2.warpAffine(k, m, (3 * SIDE, 3 * SIDE), flags=cv2.INTER_AREA), (0, 0), blur),
                                    (SIDE, SIDE), interpolation=cv2.INTER_AREA)[..., None] / 255 for k in (ink_mask, edge_mask))
        x0, x1, y0, y1 = (int(np.clip(t, 0, SIDE - 1)) for t in (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2))
        shirt = np.median(c[y0:y1 + 1, x0:x1 + 1].reshape(-1, 3), 0)
        if is_light:
            ink, trim = np.array([75, 45, 40]) + rng.normal(0, 18, 3), shirt + rng.normal(0, 8, 3)
        else:
            ink, trim = shirt + np.array([22, 38, 20]) * rng.uniform(0.5, 1.8), shirt + rng.uniform(0, 90)
        z = c * (1 - 0.8 * edge_a) + shirt * 0.8 * edge_a
        z = z * (1 - 0.7 * edge_a) + np.clip(trim, 0, 255) * 0.7 * edge_a
        z = z * (1 - ink_a) + np.clip(ink, 0, 255) * ink_a
        X.append(np.clip(z + rng.normal(0, 2, z.shape), 0, 255).astype(np.uint8))
        Y.append((v // 10 if v >= 10 else BLANK, v % 10))
    return np.stack(X), np.array(Y)


class ConvNet(nn.Module):
    """Plain small network. heads is how many answers each question has."""

    def __init__(self, heads: list[int], widths=(24, 48, 96, 128)) -> None:
        super().__init__()
        layers, a = [], 3
        for b in widths:
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                       nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
            a = b
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 3)), nn.Flatten(), nn.Dropout(0.4),
                                  nn.Linear(12 * a, 256), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(256, n) for n in heads])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = x.float()
        # own brightness taken out, so a dark number on a black jersey still stands out
        z = self.body((x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 12))
        return [h(z) for h in self.heads]


def to_gpu(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(x).to(device).permute(0, 3, 1, 2).contiguous()


def fit_net(net: ConvNet, xt: torch.Tensor, loss_of, epochs: int, lr: float, batch: int = 256, shift: int = 4) -> None:
    """loss_of(outputs, idx) gives the loss for those rows. Crops get nudged around so it can't memorize."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    batch = min(batch, len(xt))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(xt) // batch))
    scaler = torch.amp.GradScaler(xt.device.type)
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(xt), device=xt.device)[:len(xt) // batch * batch].split(batch):
            x = xt[idx].float()
            if shift:
                dy, dx = (int(v) for v in torch.randint(-shift, shift + 1, (2,)))
                x = torch.roll(x, (dy, dx), (2, 3)) * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=x.device))
            with torch.autocast(xt.device.type):
                out = net(x)
            loss = loss_of([o.float() for o in out], idx)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            plan.step()


@torch.no_grad()
def run_net(net: ConvNet, xt: torch.Tensor) -> list[torch.Tensor]:
    """Log probabilities for every row, one tensor per head."""
    net.eval()
    parts = []
    for x in xt.split(1024):
        with torch.autocast(xt.device.type):
            out = net(x)
        parts.append([o.float().log_softmax(1) for o in out])
    return [torch.cat(p) for p in zip(*parts)]


def digit_loss(y: torch.Tensor):
    def loss(out: list[torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        t = y[idx]
        seen = t[:, 0] != HIDDEN
        total = nn.functional.cross_entropy(out[0], t[:, 0], label_smoothing=0.05)
        if seen.any():
            total = total + nn.functional.cross_entropy(out[1][seen], t[seen, 1], label_smoothing=0.05)
        return total
    return loss


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = many_drawn(25000, 0)
    net = ConvNet([12, 10]).to(device)
    fit_net(net, to_gpu(x, device), digit_loss(torch.from_numpy(y).long().to(device)), 9, 2e-3)
    vx, vy = many_drawn(3000, 900)
    t, o = (p.argmax(1).cpu().numpy() for p in run_net(net, to_gpu(vx, device)))
    shown = vy[:, 0] != HIDDEN
    print(f"drawn jerseys it never saw: number right {((t == vy[:, 0]) & (o == vy[:, 1]))[shown].mean():.1%}, "
          f"knows when it's hidden {(t == HIDDEN)[~shown].mean():.1%}")
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), WEIGHTS)
    print(f"wrote {WEIGHTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
