"""Look at a game's film before spending an hour on it. Can the clock be read, and do the court lines fit?

Samples a few spots in the game. Without a game clock nothing can be matched to the play by play, and
if the court is off then every location is wrong, so a game has to pass both.

Usage:
    python scripts/film_check.py "<game folder with the Segment mp4s>"
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import court_check  # noqa: E402
from clock_model import WEIGHTS, ClockNet, predict, prepare, trim  # noqa: E402
from ncaa_court import KEYPOINT_NAMES  # noqa: E402
from read_clock import candidates, find_graphic, find_panels, has_espn, text_reader  # noqa: E402

COURTS = (court_check.DEFAULT_WEIGHTS, "runs/pose/wwu/court_v5/weights/best.pt")   # tries each, keeps the one that fits this gym
CLOCK_NEEDED = 0.12      # share of looks with a readable game clock, before the reader has learned this gym
GAP_NEEDED = 1.0         # typical distance in feet between the landmarks seen and the court drawn
BAD_NEEDED = 2.0         # and 3 out of 4 landmarks have to be closer than this
# where the arc meets the straight part and where half court meets the sideline aren't real corners. The
# model slides them along the line, and the fit already ignores that, so they don't count here
SOLID = np.array([not ("arc_join" in n or n.startswith("mid_")) for n in KEYPOINT_NAMES])


def main(argv: list[str]) -> int:
    folder = Path(argv[0])
    files = sorted(folder.glob("Segment *.mp4"), key=lambda f: int(re.search(r"(\d+)\.mp4$", f.name)[1]))
    if not files:
        print(f"no Segment mp4s in {folder}", file=sys.stderr)
        return 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pick = [files[i] for i in np.unique(np.linspace(1, len(files) - 2, 5).astype(int))]
    names = [str(f) for f in files]
    graphic = has_espn(names) or find_graphic(names, text_reader())
    net = ClockNet().to(device)
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location=device))
    looks = read = 0
    courts = [w for w in COURTS if Path(w).exists()]
    gaps: dict[str, list[float]] = {w: [] for w in courts}
    for k, f in enumerate(pick, 1):
        cap = cv2.VideoCapture(str(f))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        for q in np.linspace(0.1, 0.9, 8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * q))
            ok, img = cap.read()
            if not ok:
                continue
            looks += 1
            panels = find_panels(img)
            if panels:
                got = candidates(predict(net, np.stack([prepare(trim(c)) for c in panels]), device))
                read += any(c and c[0][1] > 0.5 for c in got)
        cap.release()
        for w in courts:
            with contextlib.redirect_stdout(io.StringIO()):
                t = court_check.track_video(court_check.load_yolo(w), str(f), n / fps * 0.45, 3, 960, 0.5)
            for i in range(0, len(t.ok) if t else 0, 15):
                u = t.used[i] & SOLID
                if t.ok[i] and u.any():
                    p = cv2.perspectiveTransform(t.xy[i][u].reshape(-1, 1, 2).astype(float), np.linalg.inv(t.H[i])).reshape(-1, 2)
                    gaps[w] += list(np.hypot(*(p - court_check.COURT_XY[u]).T))
        print(f"{k}/{len(pick)} checked {f.name}", flush=True)
    clock = 1.0 if graphic else read / max(looks, 1)      # a TV scoreboard clock never leaves the picture
    fits = {w: tuple(float(np.percentile(g, q)) for q in (50, 75)) if g else (999.0, 999.0) for w, g in gaps.items()}
    best = min(fits, key=lambda w: max(fits[w][0] / GAP_NEEDED, fits[w][1] / BAD_NEEDED))
    mid, worst = fits[best]
    r = {"clock_read": round(clock, 2), "clock_ok": clock >= CLOCK_NEEDED, "court_gap_ft": round(mid, 2),
         "court_gap_ft_75": round(worst, 2), "court_ok": mid <= GAP_NEEDED and worst <= BAD_NEEDED, "court_weights": best}
    game = court_check.game_and_segment(str(files[0]))[0]
    out = Path("data/film_check") / f"{game}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r))
    print(f"{'TV scoreboard clock found' if graphic else f'clock read in {clock:.0%} of looks'} ({'ok' if r['clock_ok'] else 'NOT OK'}), "
          f"court off by {mid:.1f} ft, 3 out of 4 within {worst:.1f} ({'ok' if r['court_ok'] else 'NOT OK'}), "
          + ", ".join(f"{Path(w).parts[-3]} {m:.2f}/{x:.2f}" for w, (m, x) in fits.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
