"""Put names on the tracked players.

1. The lineups (lineups.py) say which five are on the floor, so it's only ever a choice of five.
2. number_model.py reads the jerseys it can.
3. All five names on a team get worked out together, over the whole clip. Two players can't share a
   name, and a track can only change names at a cost, which is what catches the tracker swapping two
   players.
4. The tracks it's sure of teach a second network what each player looks like in this game, so it can
   name them when the number is hidden. Then 3 runs again with both. That network never learns from
   the clip it's naming, clips are split in two groups that teach each other.

Writes data/positions/<clip>_names.parquet: player, team, start, end, number, name, sure

Usage:
    python scripts/name_players.py "<game folder with the Segment mp4s>" --game 3708160

It prints how often its names agree with the play by play, which it doesn't get to see.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from number_model import (BLANK, HIDDEN, WEIGHTS, ConvNet, digit_loss, fit_net, many_drawn, on_real, run_net,  # noqa: E402
                          to_gpu)
from player_tracks import chest_visible  # noqa: E402

POS = Path("data/positions")
BODY = (48, 96)
CHEST = 64
EVERY = 8               # frames between looks
CHUNK_S = 0.8           # names are worked out for slices this long
SWITCH_COST = 4.0       # a tracked player turning into someone else, which means the tracker swapped them
TRUST = 0.35            # looks right after each other are nearly the same picture, so each counts for less
PBP = Path("data/play_by_play")


def cut(job: tuple[str, str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    clip, video = job
    cv2.setNumThreads(1)
    pos = pd.read_parquet(POS / f"{clip}.parquet")
    pos = pos[pos["track_id"] >= 0].reset_index(drop=True)
    pos["clear"] = chest_visible(pos)
    who = pd.read_parquet(POS / f"{clip}_players.parquet")
    who = who[who["seen"] & (who["frame"] % EVERY == 0)]
    d = who[["frame", "time_s", "player", "team", "track_id"]].merge(
        pos[["frame", "track_id", "x1", "y1", "x2", "y2", "clear"]], on=["frame", "track_id"]).sort_values("frame")
    if d.empty:
        return d, np.zeros((0, BODY[1], BODY[0], 3), np.uint8), np.zeros((0, CHEST, CHEST, 3), np.uint8)
    cap, body, chest, keep = cv2.VideoCapture(video), [], [], []
    k, groups = int(d["frame"].min()), dict(tuple(d.groupby("frame")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    while k <= d["frame"].max() and cap.grab():
        if k in groups:
            img = cap.retrieve()[1]
            for r in groups[k].itertuples():
                w, h = r.x2 - r.x1, r.y2 - r.y1
                a = img[int(max(r.y1, 0)):int(r.y2), int(max(r.x1, 0)):int(r.x2)]
                b = img[int(max(r.y1 + .12 * h, 0)):int(r.y1 + .56 * h), int(max(r.x1, 0)):int(r.x2)]
                if min(a.shape[:2]) < 12 or min(b.shape[:2]) < 8:
                    continue
                body.append(cv2.resize(a, BODY, interpolation=cv2.INTER_AREA))
                chest.append(cv2.resize(b, (CHEST, CHEST), interpolation=cv2.INTER_LINEAR))
                keep.append(r.Index)
        k += 1
    return d.loc[keep].assign(clip=clip), np.stack(body), np.stack(chest)


def cutouts(game: str, folder: str, jobs: int = 5) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    saved = Path("data/numbers") / f"{game}.npz"
    clips = pd.read_csv(POS / f"g{game}_clips.csv")
    if not saved.exists() or set(np.load(saved).get("clips", [])) != set(clips["clip"]):     # new or changed clips
        with ProcessPoolExecutor(jobs) as pool:
            got = list(pool.map(cut, [(c.clip, f"{folder}/Segment {c.segment}.mp4") for c in clips.itertuples()]))
        saved.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([g[0] for g in got], ignore_index=True).to_parquet(saved.with_suffix(".parquet"))
        np.savez(saved, clips=clips["clip"].to_numpy(str), body=np.concatenate([g[1] for g in got]), chest=np.concatenate([g[2] for g in got]))
    z = np.load(saved)
    return pd.read_parquet(saved.with_suffix(".parquet")), z["body"], z["chest"]


def options(d: pd.DataFrame, game: str) -> dict[tuple[str, int], list[tuple[int, ...]]]:
    """The fives each team could have out there in every slice of every clip. Around a sub it's either."""
    lines = pd.read_csv(PBP / f"{game}_lineups.csv")
    clock = pd.read_csv(Path("data/clock") / f"{game}.csv").dropna(subset=["clock"])
    at = {(r.segment, round(r.time_s * 2)): (r.half, r.clock) for r in clock.itertuples()}
    out = {}
    for (clip, k), t in d.groupby(["clip", "chunk"])["time_s"].median().items():
        seg = int(clip.split("_s")[1][:2])
        half, now = next((at[seg, round(t * 2) + j] for j in (0, -1, 1, -2, 2, -4, 4, -8, 8, -16, 16)
                          if (seg, round(t * 2) + j) in at), (None, None))
        for team in ("home", "away"):
            g = lines[lines["team"] == team]
            if half is not None:
                g = g[(g["half"] == half) & (g["from_clock"] >= now - 1) & (g["to_clock"] <= now + 1)]
            out[team, clip, k] = [tuple(map(int, v.split())) for v in g["numbers"].unique()] if half is not None else []
    return out


def solve(rows: pd.DataFrame, evidence: np.ndarray, column: dict[int, int], five: dict[int, list]) -> np.ndarray:
    """One team in one clip. evidence is log probability per look and roster column. Returns how likely each
    roster column is for every look, after weighing the whole clip."""
    out = np.zeros_like(evidence)
    steps = []
    for k, g in rows.groupby("chunk"):
        if not five.get(k):
            continue
        # the scorer sometimes has four in for a moment, so only name as many as there are
        most = max(len(f) for f in five[k])
        ids = g["player"].value_counts().index[:most].to_numpy()
        e = np.stack([evidence[g.index[g["player"] == i]].sum(0) for i in ids]) * TRUST
        states = np.array(sorted({p for f in five[k] if len(f) >= len(ids) for p in permutations([column[n] for n in f], len(ids))}))
        steps.append((g, ids, states, e[np.arange(len(ids)), states].sum(1)))
    if not steps:
        return out

    def move(a, b):
        cost = np.zeros((len(a[2]), len(b[2])), np.float32)
        for i, who in enumerate(a[1]):
            j = np.flatnonzero(b[1] == who)
            if len(j):
                cost -= SWITCH_COST * (a[2][:, i][:, None] != b[2][:, j[0]][None])
        return cost

    def soft(m, axis):
        top = m.max(axis, keepdims=True)
        return (top + np.log(np.exp(m - top).sum(axis, keepdims=True))).squeeze(axis)

    moves = [move(a, b) for a, b in zip(steps, steps[1:])]
    fwd, bwd = [steps[0][3]], [np.zeros(len(steps[-1][2]))]
    for s, m in zip(steps[1:], moves):
        fwd.append(soft(fwd[-1][:, None] + m, 0) - np.log(len(s[2])) + s[3])
    for s, m in zip(steps[:0:-1], moves[::-1]):
        bwd.append(soft(m + (s[3] + bwd[-1])[None], 1))
    for (g, ids, states, _), f, b in zip(steps, fwd, bwd[::-1]):
        p = np.exp(f + b - (f + b).max())
        p /= p.sum()
        for i, who in enumerate(ids):
            out[g.index[g["player"] == who]] = np.bincount(states[:, i], p, evidence.shape[1])
    return out


def learn_numbers(game: str, d: pd.DataFrame, chest: np.ndarray, who: pd.DataFrame, fives: dict, device: str,
                  epochs: int = 6, jobs: int = 5) -> Path:
    """Teach the number reader this game's jerseys without labels.

    Half the lesson is numbers drawn on real cutouts, where the answer is known. The other half is the
    real cutouts, where all we know is that it's one of the five on the floor or it can't be seen, so
    that's exactly what it gets scored on."""
    saved = Path("data/numbers") / f"{game}.pt"
    if saved.exists():
        return saved
    rng = np.random.default_rng(0)
    xt = to_gpu(chest, device)
    net = ConvNet([12, 10]).to(device)
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location=device))
    empty = run_net(net, xt)[0][:, HIDDEN].exp().cpu().numpy() > 0.9
    clear = d["clear"].to_numpy()
    pick = rng.choice(np.flatnonzero((clear > 0.8) & empty), 20000)
    light = (d["team"] == "light").to_numpy()
    with ProcessPoolExecutor(jobs) as pool:
        got = list(pool.map(on_real, [(chest[j], light[j], k, who["number"].to_numpy())
                                      for k, j in enumerate(np.array_split(pick, jobs))]))
    dx, dy = many_drawn(10000, 50)
    fake_x = np.concatenate([g[0] for g in got] + [dx])
    fake_y = np.concatenate([g[1] for g in got] + [dy])
    real = rng.permutation(np.flatnonzero(clear > 0.6))[:30000]
    nr = len(real)
    could = np.zeros((nr, len(who)), bool)                 # which roster spots each real cutout could be
    spot = {(t, n): i for i, (t, n) in enumerate(zip(who["team"], who["number"]))}
    for i, (s, c, k) in enumerate(zip(d["side"].to_numpy()[real], d["clip"].to_numpy()[real], d["chunk"].to_numpy()[real])):
        for f in fives.get((s, c, k), []):
            could[i, [spot[s, n] for n in f]] = True
    could = torch.from_numpy(could).to(device)
    x = torch.cat([xt[torch.from_numpy(real).to(device)], to_gpu(fake_x, device)])
    y = torch.from_numpy(np.concatenate([np.zeros((nr, 2)), fake_y])).long().to(device)
    del xt
    tens = torch.tensor([n // 10 if n >= 10 else BLANK for n in who["number"]], device=device)
    ones = torch.tensor([n % 10 for n in who["number"]], device=device)
    known, digits = could.any(1), digit_loss(y)
    share = torch.ones(len(who), device=device)            # how often each player gets picked when they're out there

    def loss(out, idx):
        nonlocal share
        r, f = (idx < nr).nonzero()[:, 0], (idx >= nr).nonzero()[:, 0]
        total = digits([o[f] for o in out], idx[f])
        r = r[known[idx[r]]]
        a, b = out[0][r].log_softmax(1), out[1][r].log_softmax(1)
        ok = could[idx[r]]
        lp = torch.cat([(a[:, tens] + b[:, ones]).masked_fill(~ok, -1e4), a[:, HIDDEN:]], 1)
        with torch.no_grad():
            # everyone turns their back about equally often, so nobody gets to be the default guess
            fair = torch.cat([-(share / share.mean()).clamp(min=0.1).log(), torch.zeros(1, device=device)])
            q = (lp + fair).softmax(1)
            now = q[:, :-1].sum(0) / ok.sum(0).clamp(min=1)
            share = 0.98 * share + 0.02 * now / now.mean().clamp(min=1e-6)
        hidden = a[:, HIDDEN].exp().mean()
        return total - (q * lp.clamp(min=-50)).sum(1).mean() + 12 * (hidden - 0.85).clamp(min=0) ** 2

    fit_net(net, x, loss, epochs, 1.5e-3)
    torch.save(net.state_dict(), saved)
    return saved


def number_evidence(chest: torch.Tensor, who: pd.DataFrame, weights: Path, device: str) -> tuple[np.ndarray, np.ndarray]:
    net = ConvNet([12, 10]).to(device)
    net.load_state_dict(torch.load(weights, weights_only=True, map_location=device))
    tens, ones = (p.exp().cpu().numpy() for p in run_net(net, chest))
    p = np.stack([tens[:, n // 10 if n >= 10 else BLANK] * ones[:, n % 10] for n in who["number"]], 1)
    # a hidden number says nothing, and any reading can be wrong
    return np.log(p + 0.15 * tens[:, [HIDDEN]] + 0.03), tens[:, HIDDEN]


def looks_evidence(body: torch.Tensor, prob: np.ndarray, team: np.ndarray, who: pd.DataFrame, fold: np.ndarray,
                   device: str, epochs: int = 6) -> np.ndarray:
    """Learn what each player looks like from the names so far, then judge the clips it didn't learn from."""
    other = torch.from_numpy(np.where(team[:, None] != who["team"].to_numpy()[None], -1e4, 0).astype(np.float32)).to(device)
    y = torch.from_numpy(prob.astype(np.float32)).to(device)
    out = np.zeros_like(prob)
    for f in (0, 1):
        use = np.flatnonzero((fold != f) & (prob.max(1) > 0.8))
        rows = torch.from_numpy(use).to(device)
        count = y[rows].sum(0)
        rare = (count.sum() / (count + 50)).sqrt()
        net = ConvNet([len(who)]).to(device)

        def loss(o, idx):
            i = rows[idx]
            lp = (o[0] + other[i]).log_softmax(1).clamp(min=-50)
            w = (y[i] * rare).sum(1)
            return -((0.9 * y[i] * lp).sum(1) * w).sum() / w.sum()

        fit_net(net, body[rows], loss, epochs, 2e-3)
        test = np.flatnonzero(fold == f)
        lp = (run_net(net, body[torch.from_numpy(test).to(device)])[0] + other[torch.from_numpy(test).to(device)]).log_softmax(1)
        out[test] = np.log(lp.exp().cpu().numpy() + 0.02)
    return out


def agree(d: pd.DataFrame, prob: np.ndarray, who: pd.DataFrame, game: str) -> pd.DataFrame:
    """Compare with the names in the play by play, at the moments snap_events.py found."""
    ev = pd.read_csv(PBP / f"{game}_snapped.csv")
    ev = ev[ev["player_id"].notna() & (ev["player"] != "TEAM")]
    column = {p: i for i, p in enumerate(who["player"])}
    looks = {k: g for k, g in d.groupby(["clip", "player"])}
    rows = []
    for e in ev.itertuples():
        g = looks.get((e.clip, int(e.player_id)))
        if g is None or e.player not in column:
            continue
        i = (g["time_s"] - e.moment_s).abs().idxmin()
        if abs(d.at[i, "time_s"] - e.moment_s) < 2 and prob[i].max() > 0:
            rows.append((e.event, e.how, e.team, prob[i].max(), prob[i].argmax() == column[e.player]))
    return pd.DataFrame(rows, columns=["event", "how", "team", "sure", "right"])


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder")
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    p.add_argument("--home", choices=["light", "dark"], default="light", help="Home jersey color")
    p.add_argument("--rounds", type=int, default=1, help="More didn't help on the first game")
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    d, body, chest = cutouts(args.game, args.folder)
    who = pd.read_csv(PBP / f"{args.game}_roster.csv")
    d["side"] = np.where(d["team"] == args.home, "home", "away")
    d["chunk"] = (d["time_s"] // CHUNK_S).astype(int)
    fives = options(d, args.game)
    fold = d["clip"].map({c: i % 2 for i, c in enumerate(sorted(d["clip"].unique()))}).to_numpy()
    groups = [(side, rows, {k: fives.get((side, clip, k)) for k in rows["chunk"].unique()})
              for (clip, side), rows in d.groupby(["clip", "side"])]
    cols = {s: {n: i for i, (t, n) in enumerate(zip(who["team"], who["number"])) if t == s} for s in ("home", "away")}
    clear = np.clip(d["clear"].to_numpy() * 2 - 1, 0, 1)[:, None]          # someone in front: look less

    def work_out(evidence):
        prob = np.zeros((len(d), len(who)))
        for side, rows, five in groups:
            prob += solve(rows, evidence, cols[side], five)
        return prob

    def tell(name, prob):
        a = agree(d, prob, who, args.game)
        good = a[a["sure"] > 0.8]
        print(f"{name}: sure about {(prob.max(1) > 0.8).mean():.0%} of looks, agrees with the play by play on "
              f"{a['right'].mean():.0%} of {len(a)} events, {good['right'].mean():.0%} of the {len(good)} it's sure of "
              f"({', '.join(f'{t} {g.right.mean():.0%} of {len(g)}' for t, g in good.groupby('team'))})", flush=True)
        return a

    weights = learn_numbers(args.game, d, chest, who, fives, device)
    seen, hidden = number_evidence(to_gpu(chest, device), who, weights, device)
    own = np.where(who["team"].to_numpy()[None] == d["side"].to_numpy()[:, None], np.exp(seen), 0)
    top = own.argmax(1)
    out_there = [any(who["number"][t] in f and who["team"][t] == s for f in fives.get((s, c, k), []))
                 for t, s, c, k in zip(top, d["side"], d["clip"], d["chunk"])]
    clear_read = own.max(1) > 0.7
    print(f"clear number readings: {clear_read.sum()}, {np.mean(np.array(out_there)[clear_read]):.0%} are on the floor; "
          + ", ".join(f"{t[0]}{n}:{c}" for (t, n), c in zip(zip(who["team"], who["number"]), np.bincount(top[clear_read], minlength=len(who)))))
    print(f"a number showing in {(hidden < 0.5).mean():.0%} of looks")
    prob = work_out(seen * clear)
    a = tell("numbers only", prob)
    bodies = to_gpu(body, device)
    for r in range(args.rounds):
        looks = looks_evidence(bodies, prob, d["side"].to_numpy(), who, fold, device)
        prob = work_out((seen + looks) * clear)
        a = tell(f"round {r + 1}", prob)
    print(a.groupby(["how"])["right"].agg(["mean", "size"]).round(2).to_string())

    best = prob.argmax(1)
    d["number"], d["name"] = who["number"].to_numpy()[best], who["player"].to_numpy()[best]
    d["sure"] = prob.max(1).round(3)
    n = d[d["sure"] > 0].groupby(["clip", "player", "team", "chunk"]).agg(
        number=("number", "first"), name=("name", "first"), sure=("sure", "first")).reset_index()
    n["start"], n["end"] = n["chunk"] * CHUNK_S, (n["chunk"] + 1) * CHUNK_S
    for clip, g in n.groupby("clip"):
        g[["player", "team", "start", "end", "number", "name", "sure"]].to_parquet(POS / f"{clip}_names.parquet", index=False)
    swaps = n.sort_values("chunk").groupby(["clip", "player"])["name"].agg(lambda v: (v != v.shift()).sum() - 1).sum()
    print(f"wrote names for {n['clip'].nunique()} clips, {swaps} places where a track changes names")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
