"""Turn raw tracker output into players: teams, steadier IDs, and smooth positions.

game_clip.py calls this after it finds players. You can also rerun it on a
positions file without running the models again:

    python scripts/player_tracks.py data/positions/<name>.parquet

Steps:
0. Duplicates. Two boxes on one player become one.
1. Team. The jersey network (team_model.py) gives every box a chance of white,
   colored or ref. All the clear looks at one tracker ID vote together, so one
   bad look can't flip a team, and IDs that vote ref are dropped. An ID that
   changes jersey partway through has switched players, so it gets split there.
2. Stitching. The tracker drops players for a moment when they're hidden or off
   camera and starts a new ID. A team only has five players, so a piece that
   ends gets matched to one that starts later, by how close it is to where that
   person should be by then. All the joins are picked together. Never across a
   camera cut.
3. Smoothing. Foot spots wobble a few inches between frames. Each player's
   path goes through a Kalman smoother (steady speed that changes gradually),
   which skips spots that jump, fills short gaps, and gives speed.

Writes <name>_players.parquet next to the positions file, one row per player
per frame: frame, time_s, shot, player, team, x, y, speed, filled, track_id.
x is across the floor (0 near sideline, 50 far) and y is along it (0 left
baseline, 94 right), in feet. speed is ft/s. filled marks frames where the
player wasn't seen and the spot was filled in. team is "light" or "dark"
(white jersey or not) and western says which one is Western.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PLAYER = 0
DUP_FT = 2.0               # two boxes this close on the floor, mostly overlapping, are one player
REF_RUN_S = 0.7            # an ID has to look like a ref (or stop looking like one) this long to be cut there
MIN_RUN_S = 0.5            # a jersey change has to last this long to split an ID
MIN_PLAYER_S = 0.5         # anyone seen for less than this in total is dropped as a false box
JOIN_GAP_S = 10.0          # longest someone can be out of sight and still get their number back
JOIN_OVERLAP_S = 1.5       # how long two pieces of one player can both be going
JOIN_SPOT_FT = 2.5         # usual miss between where a piece ends and the next one starts
JOIN_SPREAD = 6.0          # feet of extra doubt for each second out of sight
JOIN_SPREAD_MAX = 15.0
PACK_SHARE = 0.8           # how much of the group's movement someone off camera follows
NO_JOIN = 9.0              # cost of leaving a piece unjoined
BLIP_S = 0.25              # pieces shorter than this aren't joined to anything
BYSTANDER_FT = 2.0         # neither are pieces that are mostly this far out of bounds
FILL_S = 1.0               # longest unseen stretch that gets filled in
SPOT_NOISE_FT = 0.5        # how much a foot spot wobbles on its own
ACCEL_FT_S2 = 12.0         # how sharply players speed up, slow down and cut
GATE = 11.6                # spots further off than this (chi square, 2 dof, 99.7%) are skipped


def chest_visible(df: pd.DataFrame) -> np.ndarray:
    """How much of each box's chest isn't covered by someone standing in front (0 to 1)."""
    vis = np.ones(len(df))
    pos = {i: k for k, i in enumerate(df.index)}
    for _, g in df.groupby("frame"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        chest = np.c_[b[:, 0] + 0.25 * w, b[:, 1] + 0.15 * h, b[:, 2] - 0.25 * w, b[:, 1] + 0.5 * h]
        area = np.maximum((chest[:, 2] - chest[:, 0]) * (chest[:, 3] - chest[:, 1]), 1e-6)
        for i in range(len(g)):
            front = b[:, 3] > b[i, 3]          # feet lower in the frame = closer to the camera
            if not front.any():
                continue
            ix = np.clip(np.minimum(chest[i, 2], b[front, 2]) - np.maximum(chest[i, 0], b[front, 0]), 0, None)
            iy = np.clip(np.minimum(chest[i, 3], b[front, 3]) - np.maximum(chest[i, 1], b[front, 1]), 0, None)
            vis[pos[g.index[i]]] = 1 - min((ix * iy).sum() / area[i], 1)
    return vis


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """The detector sometimes puts two boxes on one player. Keep the surer one when two boxes
    overlap a lot and their feet land within DUP_FT of each other."""
    drop = []
    for _, g in df.groupby("frame"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        xy = g[["court_x", "court_y"]].to_numpy()
        ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        inter = ix * iy
        cover = inter / np.minimum(area[:, None], area[None, :])     # share of the smaller box covered
        near = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) < DUP_FT
        dup = np.triu((cover > 0.6) & near, 1)
        conf = g["conf"].to_numpy()
        for i, j in zip(*np.nonzero(dup)):
            drop.append(g.index[j] if conf[i] >= conf[j] else g.index[i])
    return df.drop(index=set(drop))


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, end, label) for each run of equal labels."""
    edges = np.flatnonzero(np.diff(labels)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(labels)]
    return [(s, e, labels[s]) for s, e in zip(starts, ends)]


def split_refs(df: pd.DataFrame, looks: pd.Series, fps: float) -> pd.Series:
    """Tracklet numbers, cut wherever an ID clearly goes from a ref to a player or back. Without
    this, a ref whose ID later jumps to a player averages out to a player the whole time."""
    vote = (df["p_ref"] + (df["cls"] != PLAYER)) / 2
    out, need, new = df["tracklet"].copy(), max(int(REF_RUN_S * fps), 3), 0
    for t, g in df.groupby("tracklet", sort=False):
        idx = g.sort_values("frame").index
        v = vote.loc[idx].where(looks.loc[idx] > 0).rolling(need, center=True, min_periods=1).median()
        v = v.ffill().bfill().fillna(0).to_numpy()
        runs = _runs((v > 0.5).astype(int))
        # only cut when every stretch is long and sure
        if len(runs) < 2 or any(b - a < need or abs(v[a:b].mean() - 0.5) < 0.25 for a, b, _ in runs):
            continue
        for a, b, _ in runs[1:]:
            new += 1
            out.loc[idx[a:b]] = -new
    return out


def ref_ids(df: pd.DataFrame, looks: pd.Series) -> set:
    """Tracklets that are refs. Every look votes, the jersey network and the detector equally."""
    vote, k = (df["p_ref"] + (df["cls"] != PLAYER)) / 2, looks + 0.05
    share = (vote * k).groupby(df["tracklet"]).sum() / k.groupby(df["tracklet"]).sum()
    return set(share[share > 0.5].index)


def assign_teams(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Adds piece (tracker ID split where the jersey changes), team (0 colored, 1 white) and
    team_score (-1 to 1, near 0 means unsure). Drops the refs."""
    df = df.copy()
    df["tracklet"] = df["shot"].astype(np.int64) * 100_000 + df["track_id"]
    df["vis"] = chest_visible(df)
    df["looks"] = np.clip(df["vis"] * 2 - 1, 0, 1)             # half covered or worse counts for nothing
    df["tracklet"] = split_refs(df, df["looks"], fps)
    df = df[~df["tracklet"].isin(ref_ids(df, df["looks"]))].reset_index(drop=True)
    w = df["looks"].to_numpy()
    score = (df["p_white"] - df["p_color"]).to_numpy()
    df["box_score"] = score

    piece = np.zeros(len(df), np.int64)
    team = np.zeros(len(df), int)
    team_score = np.zeros(len(df))
    next_piece = 0
    min_run = max(int(MIN_RUN_S * fps), 3)
    for _, g in df.groupby("tracklet", sort=False):
        idx = df.index.get_indexer(g.index)
        order = idx[np.argsort(g["frame"].to_numpy())]
        s, ww = score[order], w[order]
        # smoothed lean over time, ignoring covered looks
        sm = pd.Series(np.where(ww > 0, s, np.nan)).rolling(min_run, center=True, min_periods=1).median()
        lab = (sm.ffill().bfill().fillna(0).to_numpy() > 0).astype(int)
        runs = _runs(lab)
        # short flips are noise: fold them into the run before
        merged: list[list[int]] = []
        for a, b, v in runs:
            if merged and (b - a < min_run or merged[-1][2] == v):
                merged[-1][1] = b
            else:
                merged.append([a, b, v])
        if len(merged) > 1 and merged[0][1] - merged[0][0] < min_run:
            merged[1][0] = 0
            merged.pop(0)
        for a, b, _ in merged:
            part = order[a:b]
            wt = w[part].sum()
            mean = float((score[part] * w[part]).sum() / wt) if wt > 0 else float(score[part].mean())
            piece[part] = next_piece
            team[part] = int(mean > 0)
            team_score[part] = mean
            next_piece += 1
    df["piece"], df["team"], df["team_score"] = piece, team, team_score
    return _five_a_side(df)


def _five_a_side(df: pd.DataFrame, rounds: int = 5) -> pd.DataFrame:
    """A team can't have more than 5 on the floor. Where it does, the least sure pieces are
    likely on the wrong team: flip a piece if it's one of the extras in most frames it's in."""
    for _ in range(rounds):
        extra = pd.Series(0, index=df["piece"].unique())
        on = df
        counts = on.groupby(["frame", "team"])["piece"].transform("size")
        over = on[counts > 5]
        if over.empty:
            break
        for (_, _), g in over.groupby(["frame", "team"]):
            n_extra = len(g) - 5
            weakest = g.assign(a=g["team_score"].abs()).nsmallest(n_extra, "a")["piece"]
            extra[weakest.to_numpy()] += 1
        size = df.groupby("piece").size()
        share = extra / size.reindex(extra.index)
        flip = share[share > 0.5].index
        if len(flip) == 0:
            break
        m = df["piece"].isin(flip)
        df.loc[m, "team"] = 1 - df.loc[m, "team"]
        df.loc[m, "team_score"] = -df.loc[m, "team_score"]
    return df


def pack_drift(df: pd.DataFrame) -> pd.Series:
    """How far the whole group has moved along the floor since the first frame, in feet. On a fast
    break the players we can see tell us roughly where the ones off camera went."""
    k = 5
    y = df.drop_duplicates(["piece", "frame"]).set_index(["piece", "frame"])["court_y"]
    before = y.copy()
    before.index = pd.MultiIndex.from_arrays([y.index.get_level_values(0), y.index.get_level_values(1) + k])
    step = ((y - before).dropna() / k).groupby(level="frame").median().clip(-1, 1)
    frames = np.arange(df["frame"].min(), df["frame"].max() + 1)
    step = step.reindex(frames).interpolate(limit_direction="both").fillna(0)
    return pd.Series(np.cumsum(step.to_numpy()), frames)


def _join_cost(a: dict, b: dict, drift: pd.Series, fps: float) -> float:
    """How unlikely it is that piece b is the same person as piece a, or inf if it can't be."""
    if b["start"] <= a["start"] or b["end"] <= a["end"]:
        return np.inf
    if b["start"] <= a["end"] - JOIN_OVERLAP_S * fps or b["start"] > a["end"] + JOIN_GAP_S * fps:
        return np.inf
    tail = 3                    # frames: enough to skip one bad spot, short enough not to lag a runner
    # a dying piece often drifts onto somebody else, so when the two overlap, compare
    # where the old one was when the new one started
    guess = a["xy"].loc[:b["start"]].iloc[-tail:].median().to_numpy()
    gap_s = max(b["start"] - a["end"], 0) / fps
    if gap_s > 0:
        guess = guess + [0, PACK_SHARE * (drift[b["start"]] - drift[a["end"]])]
    off = b["xy"].iloc[:tail].median().to_numpy() - guess
    spread = min(np.hypot(JOIN_SPOT_FT, JOIN_SPREAD * gap_s), JOIN_SPREAD_MAX)   # hidden longer = less sure
    return float(off @ off / (2 * spread ** 2) + 2 * np.log(spread / JOIN_SPOT_FT))


def stitch(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Adds player: pieces of the same person joined across disappearances.

    There are five people on a team, so when one number stops and another starts they're usually the
    same person. Leaving a piece unjoined is expensive, and all the joins for a team are picked
    together, which keeps the number of players per team as low as the pieces allow."""
    df = df.dropna(subset=["court_x"]).copy()
    drift = pack_drift(df)
    teams: dict[tuple, list[dict]] = {}
    for p, g in df.sort_values("frame").groupby("piece"):
        g = g.drop_duplicates("frame")
        xy = g.set_index("frame")[["court_x", "court_y"]]
        x, y = xy.median()
        outside = max(-x, x - 50, -y, y - 94) > BYSTANDER_FT
        if outside or len(g) < BLIP_S * fps:
            continue                                      # bystanders and blips can't take a player's place
        teams.setdefault((g["shot"].iloc[0], g["team"].iloc[0]), []).append(
            dict(piece=p, start=g["frame"].iloc[0], end=g["frame"].iloc[-1], xy=xy))
    nxt = {}
    for group in teams.values():
        n = len(group)
        cost = np.full((n, 2 * n), NO_JOIN)               # right half: this piece isn't joined to anything
        for i, a in enumerate(group):
            for j, b in enumerate(group):
                cost[i, j] = min(_join_cost(a, b, drift, fps), 1e6)
        for i, j in zip(*linear_sum_assignment(cost)):
            if j < n and cost[i, j] < 1e5:
                nxt[group[i]["piece"]] = group[j]["piece"]
    owner = {p: p for p in df["piece"].unique()}
    for start in set(owner) - set(nxt.values()):
        p = start
        while p in nxt:
            p = nxt[p]
            owner[p] = start
    df["player"] = df["piece"].map(owner)
    seen = df.groupby("player")["frame"].nunique()
    df = df[df["player"].isin(seen[seen >= MIN_PLAYER_S * fps].index)]
    # joined pieces can overlap for a moment: keep the newer one
    df = df.sort_values(["player", "frame", "piece"]).drop_duplicates(["player", "frame"], keep="last")
    # number players 1, 2, 3... in order of first appearance
    first = df.groupby("player")["frame"].min().sort_values()
    df["player"] = df["player"].map({p: i + 1 for i, p in enumerate(first.index)})
    return df


def _kalman_smooth(z: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steady speed model, forward then backward (RTS smoother). z is (n, 2) with NaN where unseen.

    Returns smoothed positions, velocities (ft/s), and which spots were used. A spot that's
    far off what the motion predicts is skipped, unless the player keeps showing up there."""
    n = len(z)
    dt = 1.0 / fps
    q, r = ACCEL_FT_S2 ** 2, SPOT_NOISE_FT ** 2
    q00, q01, q11 = q * dt ** 4 / 4, q * dt ** 3 / 2, q * dt ** 2
    reset_after = max(int(0.25 * fps), 2)
    # the 2x2 covariance is the same for x and y, so track it once
    xs = np.zeros((n, 2, 2))          # filtered [pos, vel] per axis
    ps = np.zeros((n, 3))             # filtered P00, P01, P11
    xp = np.zeros((n, 2, 2))          # predicted
    pp = np.zeros((n, 3))
    used = np.zeros(n, bool)
    first = int(np.flatnonzero(~np.isnan(z[:, 0]))[0])
    x = np.stack([z[first], np.zeros(2)], 1)     # (axis, [pos, vel])
    P = np.array([r, 0.0, 100.0])
    rejected = 0
    for k in range(first, n):
        if k > first:
            x = np.stack([x[:, 0] + dt * x[:, 1], x[:, 1]], 1)
            P = np.array([P[0] + 2 * dt * P[1] + dt * dt * P[2] + q00, P[1] + dt * P[2] + q01, P[2] + q11])
        xp[k], pp[k] = x, P
        if not np.isnan(z[k, 0]):
            S = P[0] + r
            innov = z[k] - x[:, 0]
            if innov @ innov / S < GATE or rejected >= reset_after:
                if rejected >= reset_after:            # it really moved: start over from here
                    x = np.stack([z[k], np.zeros(2)], 1)
                    P = np.array([r, 0.0, 100.0])
                else:
                    K0, K1 = P[0] / S, P[1] / S
                    x = x + np.stack([K0 * innov, K1 * innov], 1)
                    P = np.array([(1 - K0) * P[0], (1 - K0) * P[1], P[2] - K1 * P[1]])
                used[k] = True
                rejected = 0
            else:
                rejected += 1
        xs[k], ps[k] = x, P
    # backward pass
    out = xs.copy()
    for k in range(n - 2, first - 1, -1):
        Pf, Pn = ps[k], pp[k + 1]
        # C = Pf F^T Pn^-1
        f00, f01, f11 = Pf[0] + dt * Pf[1], Pf[1], Pf[1] + dt * Pf[2]       # Pf F^T (rows: pos, vel)
        f10 = Pf[1] + dt * Pf[2]
        det = Pn[0] * Pn[2] - Pn[1] ** 2
        i00, i01, i11 = Pn[2] / det, -Pn[1] / det, Pn[0] / det
        c00, c01 = f00 * i00 + f01 * i01, f00 * i01 + f01 * i11
        c10, c11 = f10 * i00 + Pf[2] * i01, f10 * i01 + Pf[2] * i11
        d = out[k + 1] - xp[k + 1]               # (axis, [pos, vel])
        out[k, :, 0] = xs[k, :, 0] + c00 * d[:, 0] + c01 * d[:, 1]
        out[k, :, 1] = xs[k, :, 1] + c10 * d[:, 0] + c11 * d[:, 1]
    out[:first] = np.nan
    return out[:, :, 0], out[:, :, 1], used


def _fill_and_smooth(t: pd.DataFrame, fps: float) -> pd.DataFrame:
    frames = np.arange(t["frame"].min(), t["frame"].max() + 1)
    raw = t.set_index("frame")[["court_x", "court_y"]].reindex(frames).to_numpy()
    seen = ~np.isnan(raw[:, 0])
    pos = np.full_like(raw, np.nan)
    vel = np.full_like(raw, np.nan)
    used = np.zeros(len(frames), bool)
    # long gaps split the path: nothing is guessed across them
    gap = np.zeros(len(frames), int)
    for a, b, v in _runs((~seen).astype(int)):
        if v and (b - a) > FILL_S * fps:
            gap[a:b] = -1
    piece = np.cumsum(np.r_[0, np.diff((gap < 0).astype(int)) != 0])
    for pc in np.unique(piece[gap == 0]):
        idx = np.flatnonzero((piece == pc) & (gap == 0))
        if seen[idx].sum() < 2:
            continue
        p_, v_, u_ = _kalman_smooth(raw[idx], fps)
        pos[idx], vel[idx], used[idx] = p_, v_, u_
    res = pd.DataFrame({"frame": frames, "x": pos[:, 0], "y": pos[:, 1],
                        "speed": np.hypot(vel[:, 0], vel[:, 1]), "filled": ~used, "seen": seen,
                        "raw_x": raw[:, 0], "raw_y": raw[:, 1]})
    return res.dropna(subset=["x"])


def smooth(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """One row per player per frame with smoothed x, y and speed."""
    out = []
    for p, t in df.groupby("player"):
        t = t.dropna(subset=["court_x"])
        if len(t) < 2:
            continue
        r = _fill_and_smooth(t, fps)
        info = t.set_index("frame")
        r["player"] = p
        r["team"] = int(t["team"].mode().iloc[0])
        r["shot"] = int(t["shot"].iloc[0])
        r["track_id"] = info["track_id"].reindex(r["frame"]).to_numpy()
        out.append(r)
    res = pd.concat(out, ignore_index=True)
    res["time_s"] = res["frame"] / fps
    return res


def drop_ghosts(tracks: pd.DataFrame) -> pd.DataFrame:
    """A filled spot is a guess. When it would be a sixth player on a team, the hidden player
    already came back under another number, so the guess goes."""
    t = tracks.sort_values(["frame", "team", "seen"], ascending=[True, True, False], kind="stable")
    rank = t.groupby(["frame", "team"]).cumcount()
    return t[t["seen"] | (rank < 5)]


def build(positions: pd.DataFrame, fps: float, western: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """positions from game_clip -> (players on the floor with team/piece/player, smoothed tracks)."""
    if "p_white" not in positions:
        raise SystemExit("this positions file is from before the jersey network, rerun game_clip.py without --reuse")
    p = positions[positions["on_court"] & (positions["track_id"] >= 0)].copy()
    p = drop_duplicates(p)
    p = assign_teams(p, fps)
    p = stitch(p, fps)
    tracks = drop_ghosts(smooth(p, fps))
    names = {0: "dark", 1: "light"}
    tracks["team"] = tracks["team"].map(names)
    p["team_name"] = p["team"].map(names)
    tracks["western"] = tracks["team"] == western if western else False
    cols = ["frame", "time_s", "shot", "player", "team", "western", "x", "y", "speed",
            "filled", "seen", "raw_x", "raw_y", "track_id"]
    return p, tracks[cols].sort_values(["frame", "player"]).reset_index(drop=True)


def report(boxes: pd.DataFrame, tracks: pd.DataFrame, fps: float) -> None:
    per = tracks[tracks["seen"]].groupby(["frame", "team"]).size().unstack(fill_value=0)
    life = tracks.groupby("player")["time_s"].agg(lambda t: t.max() - t.min())
    n = tracks.groupby("player").size()
    raw_ids = boxes["tracklet"].nunique()
    wobble = np.hypot(tracks["raw_x"] - tracks["x"], tracks["raw_y"] - tracks["y"]).dropna()
    moving = tracks.loc[tracks["seen"], "speed"]
    print(f"tracker IDs {raw_ids} -> players {tracks['player'].nunique()}; "
          f"share of positions in players lasting 10 s+: {n[life >= 10].sum() / n.sum():.0%}")
    print(f"frames with more than 5 on one team: {(per > 5).any(axis=1).mean():.1%}")
    print(f"raw spot vs smoothed: median {wobble.median():.2f} ft; "
          f"speed median {moving.median():.1f} ft/s, 99th pct {moving.quantile(0.99):.1f}, max {moving.max():.1f}")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("positions", type=Path, help="positions parquet from game_clip.py")
    p.add_argument("--fps", type=float, default=None, help="Video frame rate (default: from the file)")
    p.add_argument("--western", choices=["light", "dark"], default=None, help="Which jersey Western wore")
    args = p.parse_args(argv)
    pos = pd.read_parquet(args.positions)
    fps = args.fps or float((pos["frame"] / pos["time_s"].replace(0, np.nan)).median())
    boxes, tracks = build(pos, fps, args.western)
    out = args.positions.with_name(args.positions.stem + "_players.parquet")
    tracks.to_parquet(out, index=False)
    report(boxes, tracks, fps)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
