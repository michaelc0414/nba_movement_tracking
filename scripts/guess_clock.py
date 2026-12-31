"""Work out the game clock for film where no clock can be read.

The play by play says who had the ball at every second of game clock, and the camera swings to the
other end every time the ball changes hands. So this lines those two up: it finds the one countdown
that has the play at the right end for the whole game. The clock runs during live play and can only
stop, mostly where the scorer has a foul, timeout, free throws, sub or turnover. About 140 changes of
possession a game pin it down, so a small mistake can't build up the way a plain countdown's would.

How long the camera takes to swing over and how often the clock stops are counted from games where the
clock could be read (--learn). After the game is tracked, --shots runs it again with every shot the
trackers saw at a rim, which has to land on a shot in the play by play at that end.

Writes data/clock/<game id>.csv like read_clock.py does, plus off_s: how far off it thinks it could be.

Usage:
    python scripts/guess_clock.py "<game folder with the Segment mp4s>" --game 3708160
    python scripts/guess_clock.py ... --shots                (again, after track_game.py)
    python scripts/guess_clock.py ... --check                (only compare with the clock that was read)
    python scripts/guess_clock.py --learn GAME GAME    (games with a read clock and saved looks)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import court_check  # noqa: E402
from possessions import split  # noqa: E402

OUT = Path("data/clock")
EVERY_S = 0.5
STOPS = ("none", "foul", "timeout", "other")       # what the scorer has at a clock time that could stop it
TYPED_S = 0.5           # how late the scorer usually is
SINCE = 16              # seconds into a possession that get their own numbers, later ones share the last
TRUST_LOOK = 0.3        # looks half a second apart mostly repeat each other, so each counts for less
LEARNED = OUT / "guess.json"
LOST_S = 30             # most game time that can be missing between two video files


def frames_of(job: tuple[str, int, int]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Part of a video at two looks a second, as jpgs so they're cheap to pass around."""
    f, a, b = job
    cap = cv2.VideoCapture(f)
    per = EVERY_S * cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    at, out = [], []
    for k in range(a, b):
        if not cap.grab():
            break
        if k == 0 or int(k / per) != int((k - 1) / per):          # stays on the half second at any frame rate
            at.append(k)
            out.append(cv2.imencode(".jpg", cap.retrieve()[1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    cap.release()
    return np.array(at), out


def look(files: dict[int, str], weights: str, saved: Path, jobs: int) -> dict[str, np.ndarray]:
    """The court landmarks and a tiny picture, twice a second for the whole game."""
    if saved.exists():
        return dict(np.load(saved))
    model, todo = court_check.load_yolo(weights), []
    for s, f in sorted(files.items()):
        cap = cv2.VideoCapture(f)
        n, step = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max(int(round(EVERY_S * cap.get(cv2.CAP_PROP_FPS))), 1)
        cap.release()
        todo += [(s, (f, a, min(a + step * 100, n))) for a in range(0, n, step * 100)]
    got: dict[str, list] = {k: [] for k in ("segment", "frame", "xy", "conf", "small")}
    k17 = len(court_check.COURT_XY)
    with ProcessPoolExecutor(jobs) as pool:
        waiting, rest = deque(), iter(todo)
        for i in range(1, len(todo) + 1):
            # only a few parts are held at a time, a whole game of pictures doesn't fit in memory
            while len(waiting) < jobs * 2 and (nxt := next(rest, None)):
                waiting.append((nxt[0], pool.submit(frames_of, nxt[1])))
            s, part = waiting.popleft()
            at, jpgs = part.result()
            for q in range(0, len(at), 16):
                ims = [cv2.imdecode(j, cv2.IMREAD_COLOR) for j in jpgs[q:q + 16]]
                for f, im, p in zip(at[q:q + 16], ims, court_check.predict_many(model, ims, 960)):
                    xy, conf = p if p is not None else (np.zeros((k17, 2)), np.zeros(k17))
                    got["segment"].append(s)
                    got["frame"].append(f)
                    got["xy"].append(xy)
                    got["conf"].append(conf)
                    got["small"].append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA))
            print(f"{i}/{len(todo)} looking at segment {s}", flush=True)
    out = {k: np.array(v) for k, v in got.items()}
    saved.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(saved, **out)
    return out



def period_s(p: int) -> int:
    return 1200 if p <= 2 else 300


def court_side(r: dict[str, np.ndarray]) -> np.ndarray:
    """0 left end, 1 middle, 2 right end, 3 can't tell. Goes by the landmarks in the picture."""
    xy, y = r["xy"], court_check.COURT_XY[:, 1]
    use = court_check.confident(xy, r["conf"], 1280, 720, 0.5)
    n = use.sum(1)
    aim = (use * y).sum(1) / np.maximum(n, 1)
    return np.where(n < 3, 3, np.digitize(aim, [35, 59]))


def motion(r: dict[str, np.ndarray]) -> np.ndarray:
    """How much the picture changes, over a few seconds around each look. Live play moves, a dead ball mostly doesn't."""
    small, seg = r["small"], r["segment"]
    step = np.array([0.0] + [cv2.absdiff(a, b).mean() for a, b in zip(small, small[1:])])
    step[np.r_[True, np.diff(seg) != 0]] = np.nan
    x = pd.Series(np.log1p(step)).groupby(seg)
    out = [x.transform(lambda v, w=w: v.rolling(w, center=True, min_periods=1).mean()) for w in (5, 13)]
    x = pd.concat(out, axis=1).fillna(0).to_numpy()
    return (x - x.mean(0)) / x.std(0)               # some gyms are just busier, so compare with the rest of the game


def timeline(ev: pd.DataFrame) -> pd.DataFrame:
    """Every half second of game clock: who the scorer says has the ball, for how long, and what could stop the clock there."""
    p, out = split(ev), []
    for per, e in ev.groupby("half"):
        c = np.arange(period_s(per), -0.1, -EVERY_S)
        t = pd.DataFrame({"half": per, "clock": c, "home": 0, "since": SINCE - 1, "live": 0, "stop": 0})
        for q in p[p["half"] == per].itertuples():
            on = (c < q.start_clock) & (c >= q.end_clock) if q.start != "start of half" else c >= q.end_clock
            t.loc[on, "home"] = int(q.offense == "home")
            t.loc[on, "since"] = np.clip(q.start_clock - c[on], 0, SINCE - 1).astype(int)
            t.loc[on, "live"] = int(q.start in ("steal", "defensive rebound", "missed free throw"))
        last = p[p["half"] == per].iloc[-1]
        t.loc[c < last.end_clock, "home"] = int(last.offense != "home")
        for kind, what in ((3, e["event"].isin(["TURNOVER"]) | e["event"].str.startswith("SUB")),
                           (2, e["event"].str.startswith("TIMEOUT")), (1, e["event"].str.startswith("FOUL") | (e["event"] == "FT"))):
            for k in e.loc[what, "clock"].dropna().unique():
                t.loc[(c <= k + 1.5) & (c >= k - 1), "stop"] = kind
        out.append(t)
    return pd.concat(out, ignore_index=True)


def truth(game: str, r: dict[str, np.ndarray], t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """For a game with a read clock: which row of the timeline each look is at (-1 unknown), and if the clock was running."""
    c = pd.read_csv(OUT / f"{game}.csv")
    c = c[c["sure"] & c["clock"].notna()]
    looks = pd.DataFrame({"segment": r["segment"].astype(int), "frame": r["frame"].astype(int)}).reset_index()
    at = pd.merge_asof(looks.sort_values("frame"), c.astype({"segment": int, "frame": int}).sort_values("frame"), on="frame",
                       by="segment", direction="nearest", tolerance=10).sort_values("index").reset_index(drop=True)
    start = t.groupby("half").head(1).reset_index().set_index("half")["index"]
    row = at["half"].map(start) + ((at["half"].map(period_s, na_action="ignore") - at["clock"]) / EVERY_S).round()
    k = at["clock"].where(at["half"].notna())
    drop = k.groupby(at["segment"]).shift(3) - k.groupby(at["segment"]).shift(-3)
    return row.fillna(-1).astype(int).to_numpy(), np.where(drop.isna(), -1, drop >= 1.5).astype(int)


def direction(side: np.ndarray, home: np.ndarray, half: np.ndarray, flip: int) -> np.ndarray:
    """0 the end the offense is going to, 1 middle, 2 the other end, 3 can't tell. Teams switch ends at half."""
    right = (home == 1) ^ (half >= 2) ^ bool(flip)
    return np.where((side == 0) & right, 2, np.where((side == 2) & right, 0, side))


def learn(games: list[tuple]) -> dict:
    """How the camera and the clock behave, counted from games where the clock was read."""
    run, dead = np.ones((2, SINCE, 4)), np.ones((len(STOPS), 4))
    begin, passed, resume, stood = (np.ones(len(STOPS)) * v for v in (0.2, 20, 1, 20))
    X, Y = [], []
    for side, move, row, live, t, seg in games:
        ok = (row >= 0) & (row < len(t))
        home, half = (t[c].to_numpy()[np.where(ok, row, 0)] for c in ("home", "half"))
        going = ok & (live == 1) & (t["since"].to_numpy()[np.where(ok, row, 0)] > 8)
        flip = int(np.argmax([(direction(side, home, half, f)[going] == 0).mean() for f in (0, 1)]))
        d = direction(side, home, half, flip)
        since, kind, stop = (t[c].to_numpy()[np.where(ok, row, 0)] for c in ("since", "live", "stop"))
        a, b = ok & (live == 1), ok & (live == 0)
        np.add.at(run, (kind[a], since[a], d[a]), 1)
        np.add.at(dead, (stop[b], d[b]), 1)
        same = np.r_[seg[1:] == seg[:-1], False]
        nxt = np.r_[live[1:], -1]
        np.add.at(passed, stop[a & same], 1)
        np.add.at(begin, stop[a & same & (nxt == 0)], 1)
        np.add.at(stood, stop[b & same], 1)
        np.add.at(resume, stop[b & same & (nxt == 1)], 1)
        X.append(move[a | b]), Y.append(live[a | b])
    X, Y = np.concatenate(X), np.concatenate(Y)
    mean, sd = X.mean(0), X.std(0)
    Z, w = np.c_[(X - mean) / sd, np.ones(len(X))], np.zeros(X.shape[1] + 1)
    for _ in range(25):                         # logistic regression, a few Newton steps
        p = 1 / (1 + np.exp(-Z @ w))
        w += np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.eye(len(w)), Z.T @ (Y - p) - w)
    return dict(run=(run / run.sum(2, keepdims=True)).tolist(), dead=(dead / dead.sum(1, keepdims=True)).tolist(),
                begin=(begin / passed).tolist(), resume=(resume / stood).tolist(), move_mean=mean.tolist(), move_sd=sd.tolist(),
                move_w=w.tolist(), move_rate=float(np.log(Y.mean() / (1 - Y.mean()))))


def seen_shots(game: str, r: dict[str, np.ndarray], ev: pd.DataFrame, t: pd.DataFrame, flip: int) -> dict[int, np.ndarray]:
    """What each shot the trackers saw says about the clock: it should be at a shot by the team going to that rim."""
    from snap_events import POS, SHOTS, seen_in
    start = {s: i for i, s in reversed(list(enumerate(r["segment"])))}
    clock, half, out = t["clock"].to_numpy(), t["half"].to_numpy(), {}
    match = {}
    for right, deep in ((a, b) for a in (False, True) for b in (None, False, True)):       # None is no distance
        v = np.zeros(len(t))
        for e in ev[ev["event"].isin([*SHOTS, "FT"])].itertuples():
            if ((e.team == "home") ^ (e.half >= 2) ^ bool(flip)) != right:
                continue
            late, sd = (0, 1.0) if e.event == "FT" else (TYPED_S, 1.7)
            fits = 1 if deep is None else 0.2 if e.event == "FT" else 1 if deep == (e.event == "3PTR") else 0.2
            v = np.maximum(v, fits * np.where(half == e.half, np.exp(-((clock - e.clock - late) / sd) ** 2 / 2), 0))
        match[right, deep] = v
    for c in pd.read_csv(POS / f"g{game}_clips.csv").itertuples():
        if not (POS / f"{c.clip}_events.csv").exists():
            continue
        for q in seen_in(c.clip)[1].itertuples():
            i = start[c.segment] + int(round(q.end / EVERY_S))
            if i < len(r["segment"]) and r["segment"][i] == c.segment and q.rim in ("left", "right"):
                ft = q.shot_ft if q.how == "shot" else np.nan
                deep = None if np.isnan(ft) or 19 <= ft <= 23.5 else bool(ft > 23.5)
                wrong = 0.15 if q.how == "shot" else 0.5         # how often it's not a shot at all
                out[i] = out.get(i, 0) + np.log(wrong + (1 - wrong) * match[q.rim == "right", deep])
    return out


def readings(c: pd.DataFrame, r: dict[str, np.ndarray], t: pd.DataFrame) -> dict[int, np.ndarray]:
    """What the few clock readings say, for a gym where the clock can only be read some of the time."""
    clock, half, out = t["clock"].to_numpy(), t["half"].to_numpy(), {}
    c = c[c["read"].astype(bool)]
    for s in np.unique(r["segment"]):
        at, g = np.flatnonzero(r["segment"] == s), c[c["segment"] == s]
        for q in g.itertuples():
            i = at[np.abs(r["frame"][at] - q.frame).argmin()]
            near = np.where(half == q.half, np.exp(-((clock - q.clock - 0.5) / 1.5) ** 2 / 2), 0)
            out[i] = np.log(0.02 + 0.98 * near)             # the odd reading is wrong, so it can be outvoted
    return out


def line_up(side: np.ndarray, move: np.ndarray, seg: np.ndarray, t: pd.DataFrame, m: dict, flip: int, unsure: bool = True,
            extra: dict[int, np.ndarray] | None = None) -> tuple:
    """The most likely clock for every look (Viterbi), and how unsure it is (forward backward).

    Every look is at some row of the timeline with the clock running or stopped. Running means the next
    look is one row further. Stopped means the same row. Between video files some time can be missing.
    """
    n, k = len(side), len(t)
    home, half, since, kind, stop = (t[c].to_numpy() for c in ("home", "half", "since", "live", "stop"))
    run, dead = np.log(np.array(m["run"])), np.log(np.array(m["dead"]))
    # what each of the four camera directions says about every row
    R = np.stack([run[kind, since, direction(np.full(k, s), home, half, flip)] for s in range(4)]) * TRUST_LOOK
    S = np.stack([dead[stop, direction(np.full(k, s), home, half, flip)] for s in range(4)]) * TRUST_LOOK
    z = np.c_[(move - m["move_mean"]) / m["move_sd"], np.ones(n)] @ np.array(m["move_w"]) - m["move_rate"]
    z = z * TRUST_LOOK
    end = np.r_[half[1:] != half[:-1], True]            # last row of each period
    begin, resume = np.array(m["begin"])[stop], np.array(m["resume"])[stop]
    begin, resume = np.where(end, 1 - 1e-9, begin), np.where(end, 1e-9, resume)
    b1, b0, r1, r0 = (np.log(v) for v in (begin, 1 - begin, resume, 1 - resume))
    top = np.flatnonzero(np.r_[True, half[1:] != half[:-1]])
    lost = np.arange(1, int(LOST_S / EVERY_S) + 1)
    lostp = np.log(0.4 / 8) - lost * EVERY_S / 4
    edge = np.r_[False, seg[1:] != seg[:-1]]

    def across(v: np.ndarray, forward: bool, both) -> np.ndarray:
        """From the end of one video file to the start of the next. Always starts out stopped."""
        out = v + np.log(0.6)
        for j, lp in zip(lost, lostp):
            ok = half[j:] == half[:-j]
            if forward:
                out[j:] = both(out[j:], np.where(ok, v[:-j] + lp, -np.inf))
            else:
                out[:-j] = both(out[:-j], np.where(ok, v[j:] + lp, -np.inf))
        for q in top[1:]:
            tail = np.arange(q - 120, q)                # the last minute of a period can run into the next one
            if forward:
                out[q] = both(out[q], both.reduce(v[tail] - (q - 1 - tail) * EVERY_S / 6))
            else:
                out[tail] = both(out[tail], v[q] - (q - 1 - tail) * EVERY_S / 6)
        return out

    def seen(i: int) -> tuple[np.ndarray, np.ndarray]:
        more = extra.get(i, 0) if extra else 0
        return R[side[i]] + z[i] / 2 + more, S[side[i]] - z[i] / 2 + more

    # best path
    first = np.full(k, -np.inf)
    first[:41] = -np.arange(41) * 0.25
    a, b = seen(0)
    vr, vs = np.full(k, -np.inf), first + b
    came, jump, was = np.zeros((n, 2, k), bool), {}, {}
    for i in range(1, n):
        a, b = seen(i)
        if edge[i]:
            jump[i], was[i] = np.maximum(vr, vs), vr > vs
            vr, vs = np.full(k, -np.inf), across(jump[i], True, np.maximum) + b
            continue
        go = np.r_[-np.inf, np.where(end[:-1], -np.inf, np.maximum(vr[:-1] + b0[:-1], vs[:-1] + r1[:-1]))]
        came[i, 0, 1:] = vs[:-1] + r1[:-1] > vr[:-1] + b0[:-1]
        came[i, 1] = vs + r0 >= vr + b1
        vr, vs = go + a, np.maximum(vs + r0, vr + b1) + b
    score = max(vr.max(), vs.max())
    s, q = (0, int(vr.argmax())) if vr.max() > vs.max() else (1, int(vs.argmax()))
    row, live = np.zeros(n, int), np.zeros(n, bool)
    for i in range(n - 1, -1, -1):
        row[i], live[i] = q, s == 0
        if i == 0:
            break
        if edge[i]:
            v, opts = jump[i], [(jump[i][q] + np.log(0.6), q)]
            opts += [(v[q - j] + lp, q - j) for j, lp in zip(lost, lostp) if q - j >= 0 and half[q - j] == half[q]]
            if q in top[1:]:
                opts += [(v[u] - (q - 1 - u) * EVERY_S / 6, u) for u in range(q - 120, q)]
            q = int(max(opts)[1])
            s = 0 if was[i][q] else 1
            continue
        prev = int(came[i, s, q])
        q, s = (q - 1, prev) if s == 0 else (q, prev)
    if not unsure:
        return row, live, score, np.zeros(n)

    # how unsure: the chance of every row near the answer, from the looks before it and after it
    near = row[:, None] + np.arange(-120, 121)
    inside = (near >= 0) & (near < k)
    near = np.clip(near, 0, k - 1)
    pb1, pb0, pr1, pr0 = (np.where(np.exp(v) < 1e-8, 0, np.exp(v)) for v in (b1, b0, r1, r0))
    look = [(np.exp(a - max(a.max(), b.max())), np.exp(b - max(a.max(), b.max()))) for a, b in map(seen, range(n))]
    skip = np.where(end[:-1], 0, 1)

    def over(v: np.ndarray, forward: bool) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.exp(across(np.log(v), forward, np.logaddexp))

    fr, fs = np.zeros(k), np.exp(first) * look[0][1]
    ahead = np.zeros((n, 2, 241))
    ahead[0] = fr[near[0]], fs[near[0]]
    for i in range(1, n):
        a, b = look[i]
        if edge[i]:
            fr, fs = np.zeros(k), over(fr + fs, True) * b
        else:
            go = np.r_[0, (fr * pb0 + fs * pr1)[:-1] * skip]
            fr, fs = go * a, (fs * pr0 + fr * pb1) * b
        total = fr.sum() + fs.sum()
        fr, fs = fr / total, fs / total
        ahead[i] = fr[near[i]], fs[near[i]]
    br, bs, off = np.ones(k), np.ones(k), np.zeros(n)
    for i in range(n - 1, -1, -1):
        if i < n - 1:
            a, b = look[i + 1]
            if edge[i + 1]:
                br = bs = over(bs * b, False)
            else:
                nr, ns = np.r_[(br * a)[1:] * skip, 0], bs * b
                br, bs = nr * pb0 + ns * pb1, nr * pr1 + ns * pr0
            total = max(br.max(), bs.max())
            br, bs = br / total, bs / total
        w = (ahead[i, 0] * br[near[i]] + ahead[i, 1] * bs[near[i]]) * inside[i]
        off[i] = (w * np.abs(near[i] - row[i])).sum() / max(w.sum(), 1e-300) * EVERY_S
    return row, live, score, off


def compare(game: str, r: dict, t: pd.DataFrame, row: np.ndarray, off: np.ndarray) -> str:
    real, live = truth(game, r, t)
    on = (real >= 0) & (live == 1)
    gap = np.abs(real - row)[on] * EVERY_S
    return (f"against the read clock, live play: typically {np.median(gap):.1f}s off, within 3s {np.mean(gap <= 3):.0%}, "
            f"within 5s {np.mean(gap <= 5):.0%}, worst 5% are {np.percentile(gap, 95):.1f}s or more")


def main(argv: list[str]) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("folder", nargs="?")
    a.add_argument("--game", help="Synergy game id, like 3708160")
    a.add_argument("--jobs", type=int, default=5, help="Parts of the film to read at the same time")
    a.add_argument("--shots", action="store_true", help="Also use the shots the trackers saw")
    a.add_argument("--check", action="store_true", help="Compare with the clock that was read, and don't write anything")
    a.add_argument("--learn", nargs="+", metavar="GAME", help="Count how the camera and clock behave from these games")
    args = a.parse_args(argv)

    def load(g: str) -> tuple:
        return dict(np.load(OUT / f"{g}_court.npz")), pd.read_csv(f"data/play_by_play/{g}.csv")

    if args.learn:
        games = []
        for g in args.learn:
            r, ev = load(g)
            t = timeline(ev)
            games.append((court_side(r), motion(r), *truth(g, r, t), t, r["segment"]))
        LEARNED.write_text(json.dumps(learn(games)))
        print(f"wrote {LEARNED} from {len(games)} games")
        return 0
    if not args.folder or not args.game:
        a.error("needs the game folder and --game")
    if not LEARNED.exists():
        print(f"not found: {LEARNED}, run --learn first", file=sys.stderr)
        return 2
    g = args.game
    files = {int(re.search(r"(\d+)\.mp4$", f.name)[1]): str(f) for f in Path(args.folder).glob("Segment *.mp4")}
    checked = Path("data/film_check") / f"{g}.json"
    weights = json.loads(checked.read_text())["court_weights"] if checked.exists() else court_check.DEFAULT_WEIGHTS
    old = OUT / f"{g}.csv"
    if old.exists() and not args.check and "off_s" not in pd.read_csv(old, nrows=1):
        print(f"{old} is a clock that was really read, leaving it alone. Use --check to compare", file=sys.stderr)
        return 2
    r = look(files, weights, OUT / f"{g}_court.npz", args.jobs)
    ev = pd.read_csv(f"data/play_by_play/{g}.csv")
    t, m, side, move = timeline(ev), json.loads(LEARNED.read_text()), court_side(r), motion(r)
    part = OUT / f"{g}_read.csv"
    known = readings(pd.read_csv(part), r, t) if part.exists() else {}
    if known:
        print(f"using {len(known)} clock readings too")
    extra = []
    for f in (0, 1):
        shots = seen_shots(g, r, ev, t, f) if args.shots else {}
        extra.append({i: known.get(i, 0) + shots.get(i, 0) for i in known.keys() | shots.keys()})
    scores = [line_up(side, move, r["segment"], t, m, f, False, extra[f])[2] for f in (0, 1)]
    flip = int(np.argmax(scores))
    row, live, _, off = line_up(side, move, r["segment"], t, m, flip, True, extra[flip])
    if args.check:
        print(compare(g, r, t, row, off))
        return 0
    fps = {s: cv2.VideoCapture(f).get(cv2.CAP_PROP_FPS) for s, f in files.items()}
    out = pd.DataFrame({"segment": r["segment"], "frame": r["frame"], "time_s": [round(f / fps[s], 2) for s, f in zip(r["segment"], r["frame"])],
                        "half": t["half"].to_numpy()[row], "clock": t["clock"].to_numpy()[row], "shot_clock": np.nan, "read": False,
                        "sure": off < 2, "off_s": off.round(1)})
    out.to_csv(old, index=False)
    ends = out.groupby("segment").agg(half=("half", "first"), first=("clock", "first"), last=("clock", "last"), off=("off_s", "mean"))
    for q in ends.itertuples():
        print(f"segment {q.Index}: half {q.half}  {int(q.first) // 60}:{int(q.first) % 60:02d} to {int(q.last) // 60}:{int(q.last) % 60:02d}, "
              f"about {q.off:.1f}s off")
    print(f"which end each team shoots at: {'clear' if abs(scores[0] - scores[1]) > 50 else 'NOT CLEAR'} ({abs(scores[0] - scores[1]):.0f})")
    print(f"estimated the clock, sure within 2s for {(off[live] < 2).mean():.0%} of live play")
    print(f"wrote {old}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
