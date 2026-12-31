"""Move play by play events from "about here" to the exact moment the trackers saw it happen.

The scorer types a shot in a second or few after it goes up. This lines the scorer's list of shots
up with the list of shots ball_track.py saw. It works on the two lists as a whole and keeps them in
order, so a miss and a quick putback don't get mixed up. Each pair is scored on how late the scorer
was, whether the teams agree, and whether the distance makes sense (a 3 shouldn't be a 5 footer).

A layup or tip the shot finder missed can still match the moment the ball got to the rim.
Steals are lined up with the changes of team the same way. Then the rest hang off those:
rebound = who has the ball next, assist = the last pass to the shooter, block = the shot.

Writes data/play_by_play/<game id>_snapped.csv, the event table plus:
    clip, moment_s, rim_s    when it happened (release for shots), and when the ball got to the rim
    how                      shot, at the rim, steal, rebound, pass, or "clock only" if nothing matched
    player_id, court_x, court_y, shot_ft    from the trackers. player_id only means something inside that clip

Usage:
    python scripts/snap_events.py --game 3708160
    python scripts/snap_events.py --game 3708160 --check    (match on time only, see if team and distance agree)
    python scripts/snap_events.py --game 3708160 --names    (after name_players.py)

--names goes back over it with the player names. If the player it picked isn't the one the scorer wrote
down, it looks for a moment right around there when the right player did have the ball. That goes in
data/play_by_play/<game id>_named.csv, with a name_check column: agrees, moved, differs, or unknown.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera3d import RIMS, full_camera  # noqa: E402

PBP, POS, CALIB = Path("data/play_by_play"), Path("data/positions"), Path("data/calibration")
SHOTS = ["3PTR", "JUMPER", "LAYUP", "DUNK", "TIPIN"]
LATE_S, LATE_SD = 1.2, 1.5          # how late the scorer usually is, and how much that moves around
WINDOW = (-3.5, 6.5)                # never match outside this
SKIP_EVENT, SKIP_SEEN = 5.0, 1.5    # leaving an event without a moment, leaving a tracked shot unused
WRONG_TEAM, WRONG_DISTANCE = 3.0, 3.0
RIM_COST = 1.5                      # the ball just being at the rim is weaker than a full shot
AT_RIM_FT = 1.8


def rim_moments(ball: pd.DataFrame, calib: pd.DataFrame) -> pd.DataFrame:
    """Every time the ball looked like it was at a rim."""
    calib = calib[calib["ok"]].set_index("frame")
    H = calib[[f"h{i // 3}{i % 3}" for i in range(9)]]
    rows = []
    for b in ball[ball["seen"] & ball["frame"].isin(calib.index)].itertuples():
        P = full_camera(H.loc[b.frame].to_numpy().reshape(3, 3), 1280, 720)
        for side, rim in zip(("left", "right"), np.asarray(RIMS, float)):
            q = P @ np.c_[np.vstack([rim, rim + [0, 0, 1]]), [1, 1]].T
            a, up = (q[:2] / q[2]).T
            gap = np.hypot(b.px - a[0], b.py - a[1]) / max(np.hypot(*(up - a)), 1)
            if gap < AT_RIM_FT:
                rows.append((b.time_s, gap, side, b.holder))
    m = pd.DataFrame(rows, columns=["t", "gap", "rim", "holder"])
    if m.empty:
        return m
    m["run"] = ((m["t"].diff() > 0.7) | (m["rim"] != m["rim"].shift())).cumsum()
    return m.loc[m.groupby("run")["gap"].idxmin()].reset_index(drop=True)


def seen_in(clip: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tracked events of a clip, and its list of possible shots."""
    e = pd.read_csv(POS / f"{clip}_events.csv").reindex(
        columns=["event", "start", "end", "player", "team", "x", "y", "to_player", "rim", "shot_ft", "kind"])
    ball = pd.read_parquet(POS / f"{clip}_ball.parquet")
    s = e[e["event"] == "shot"].assign(how="shot")
    rows = []
    for m in rim_moments(ball, pd.read_parquet(CALIB / f"{clip}.parquet")).itertuples():
        if ((s["start"] - 0.5 < m.t) & (m.t < s["end"] + 0.5)).any():
            continue
        last = ball[(ball["time_s"] <= m.t) & (ball["time_s"] > m.t - 2) & (ball["holder"] > 0)]
        h = last.iloc[-1] if len(last) else None
        rows.append(dict(event="shot", start=m.t if h is None else h["time_s"], end=m.t, rim=m.rim, how="at the rim",
                         player=np.nan if h is None else h["holder"], team=None if h is None else h["team"],
                         x=np.nan if h is None else h["x"], y=np.nan if h is None else h["y"]))
    s = pd.concat([s, pd.DataFrame(rows)]) if rows else s
    return e.assign(clip=clip), s.sort_values("end").assign(clip=clip)


def line_up(t: np.ndarray, seen: np.ndarray, extra: np.ndarray) -> list[tuple[int, int]]:
    """Best way to pair two lists without crossing. extra[i, j] is any added cost for that pair."""
    n, m = len(t), len(seen)
    late = t[:, None] - seen[None]
    cost = ((late - LATE_S) / LATE_SD) ** 2 / 2 + extra
    cost[(late < WINDOW[0]) | (late > WINDOW[1])] = np.inf
    D, step = np.zeros((n + 1, m + 1)), np.zeros((n + 1, m + 1), int)
    D[1:, 0], D[0, 1:] = SKIP_EVENT * np.arange(1, n + 1), SKIP_SEEN * np.arange(1, m + 1)
    step[1:, 0], step[0, 1:] = 1, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            o = (D[i - 1, j - 1] + cost[i - 1, j - 1], D[i - 1, j] + SKIP_EVENT, D[i, j - 1] + SKIP_SEEN)
            step[i, j] = int(np.argmin(o))
            D[i, j] = o[step[i, j]]
    pairs, i, j = [], n, m
    while i or j:
        k = step[i, j]
        if k == 0:
            pairs.append((i - 1, j - 1))
        i, j = i - (k != 2), j - (k != 1)
    return pairs[::-1]


def wrong_distance(event: str, tags: str, ft: float) -> bool:
    if np.isnan(ft):
        return event == "3PTR"
    if event == "3PTR":
        return ft < 19
    return ft > (12 if event in ("LAYUP", "DUNK", "TIPIN") else 19 if "paint" in str(tags) else 24)


def snap(film: pd.DataFrame, clips: pd.DataFrame, color: dict[str, str], time_only: bool = False) -> pd.DataFrame:
    out = film.copy()
    for c in ("clip", "how", "tracked_team"):
        out[c] = None
    for c in ("moment_s", "rim_s", "player_id", "court_x", "court_y", "shot_ft"):
        out[c] = np.nan

    def put(i, how, clip, t, who=np.nan, x=np.nan, y=np.nan, rim=np.nan, ft=np.nan, team=None):
        out.loc[i, ["how", "clip", "moment_s", "player_id", "court_x", "court_y", "rim_s", "shot_ft", "tracked_team"]] = [
            how, clip, t, who, x, y, rim, ft, team]

    for c in clips.itertuples():
        here = film[(film["segment"] == c.segment) & film["film_s"].between(c.start, c.end)]
        e, seen = seen_in(c.clip)
        s = here[here["event"].isin(SHOTS)]
        extra = np.array([[RIM_COST * (q.how != "shot") + (0 if time_only else
                           WRONG_TEAM * (isinstance(q.team, str) and q.team != color[r.team])
                           + WRONG_DISTANCE * wrong_distance(r.event, r.tags, q.shot_ft))
                           for q in seen.itertuples()] for r in s.itertuples()]).reshape(len(s), len(seen))
        for a, b in line_up(s["film_s"].to_numpy(), seen["end"].to_numpy(), extra):
            r, q = s.iloc[a], seen.iloc[b]
            put(s.index[a], q["how"], c.clip, q["start"], q["player"], q["x"], q["y"], q["end"], q["shot_ft"], q["team"])
            near = here[(here["clock"] - r["clock"]).abs() <= 4]
            for i, k in near.iterrows():
                if k["event"] == "ASSIST" and k["clock"] == r["clock"] and r["result"] == "make":
                    p = e[(e["event"] == "pass") & (e["to_player"] == q["player"])
                          & (e["end"] <= q["start"] + 0.3) & (e["start"] > q["start"] - 8)]
                    if len(p):
                        p = p.iloc[-1]
                        put(i, "pass", c.clip, p["start"], p["player"], p["x"], p["y"], team=p["team"])
                elif k["event"] == "BLOCK" and k["clock"] == r["clock"]:
                    put(i, "shot", c.clip, q["end"])
            reb = near[near["event"].isin(["REBOUND DEF", "REBOUND OFF"]) & (near.index > s.index[a]) & (near["player"] != "TEAM")]
            if r["result"] == "miss" and len(reb) and not (s.index[(s.index > s.index[a])] < reb.index[0]).any():
                g = e[(e["event"] == "hold") & (e["start"] >= q["end"] - 0.1) & (e["start"] < q["end"] + 5)
                      & (e["team"] == color[reb.iloc[0]["team"]])]
                if len(g):
                    g = g.iloc[0]
                    put(reb.index[0], "rebound", c.clip, g["start"], g["player"], g["x"], g["y"], team=g["team"])

        # a steal and its turnover are the same moment
        steals = here[here["event"] == "STEAL"]
        lost = e[e["event"] == "turnover"]
        extra = np.array([[0 if time_only else 2 * WRONG_TEAM * (q.team == color[r.team]) for q in lost.itertuples()]
                          for r in steals.itertuples()]).reshape(len(steals), len(lost))
        for a, b in line_up(steals["film_s"].to_numpy(), lost["end"].to_numpy(), extra):
            q, i = lost.iloc[b], steals.index[a]
            put(i, "steal", c.clip, q["end"], q["to_player"], team={"dark": "light", "light": "dark"}.get(q["team"]))
            for j in here.index[(here["event"] == "TURNOVER") & (here["clock"] == steals.iloc[a]["clock"])]:
                put(j, "steal", c.clip, q["start"], q["player"], q["x"], q["y"], team=q["team"])
    out["how"] = out["how"].fillna("clock only")
    return out


# how far around the first guess the right player's touch can be, in seconds
NEARBY = {"REBOUND DEF": (-0.5, 4), "REBOUND OFF": (-0.5, 4), "ASSIST": (-6, 2), "STEAL": (-2.5, 3), "TURNOVER": (-3, 2)}


def use_names(snapped: pd.DataFrame) -> pd.DataFrame:
    out = snapped.copy()
    out["name_check"] = None
    for clip, g in out[out["player_id"].notna() & (out["player"] != "TEAM")].groupby("clip"):
        f = POS / f"{clip}_names.parquet"
        if not f.exists():
            continue
        names = pd.read_parquet(f)
        mid = (names["start"] + names["end"]) / 2
        e = pd.read_csv(POS / f"{clip}_events.csv")
        holds = e[e["event"] == "hold"]

        def name_of(player: float, t: float) -> str | None:
            off = (mid - t).abs()[names["player"] == player]
            return names.at[off.idxmin(), "name"] if len(off) and off.min() < 2 else None

        for r in g.itertuples():
            now = name_of(r.player_id, r.moment_s)
            if now is None or now == r.player:
                out.at[r.Index, "name_check"] = "unknown" if now is None else "agrees"
                continue
            out.at[r.Index, "name_check"] = "differs"
            if r.how == "shot":                       # the ball's flight was seen leaving someone, leave it
                continue
            lo, hi = NEARBY.get(r.event, (-2.5, 1.5))
            near = [h for h in holds.itertuples() if h.end > r.moment_s + lo and h.start < r.moment_s + hi
                    and name_of(h.player, (h.start + h.end) / 2) == r.player]
            if near:
                h = min(near, key=lambda h: min(abs(h.start - r.moment_s), abs(h.end - r.moment_s)))
                # rebounds and steals are when they get it, everything else is when they let it go
                t = h.start if r.event in ("REBOUND DEF", "REBOUND OFF", "STEAL") else h.end
                out.loc[r.Index, ["moment_s", "player_id", "court_x", "court_y", "name_check"]] = [
                    t, h.player, h.x, h.y, "moved"]
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    p.add_argument("--home", choices=["light", "dark"], default="light", help="Home jersey color")
    p.add_argument("--check", action="store_true", help="Match on time only, then see if team and distance agree")
    p.add_argument("--names", action="store_true", help="Use the names from name_players.py to fix wrong picks")
    args = p.parse_args(argv)
    if args.names:
        done = PBP / f"{args.game}_snapped.csv"
        if not done.exists():
            print(f"not found: {done}, run this without --names first", file=sys.stderr)
            return 2
        out = use_names(pd.read_csv(done))
        out.round(2).to_csv(PBP / f"{args.game}_named.csv", index=False)
        print(out.dropna(subset=["name_check"]).groupby(["event", "name_check"]).size().unstack(fill_value=0).to_string())
        print(out["name_check"].value_counts().to_string())
        print(f"wrote {PBP / args.game}_named.csv")
        return 0
    film, clips = PBP / f"{args.game}_film.csv", POS / f"g{args.game}_clips.csv"
    for f in (film, clips):
        if not f.exists():
            print(f"not found: {f}", file=sys.stderr)
            return 2
    f, c = pd.read_csv(film), pd.read_csv(clips)
    done = c["clip"].map(lambda n: (POS / f"{n}_events.csv").exists())
    print(f"{done.sum()} of {len(c)} clips tracked")
    c = c[done]
    clock = Path("data/clock") / f"{args.game}.csv"
    if clock.exists() and "off_s" in pd.read_csv(clock, nrows=1):         # worked out, not read, so it needs more room
        global LATE_S, LATE_SD, WINDOW
        LATE_S, LATE_SD, WINDOW = 0.6, 2.5, (-6, 8)
    color = {"home": args.home, "away": "dark" if args.home == "light" else "light"}
    on = pd.concat([f[(f["segment"] == k.segment) & f["film_s"].between(k.start, k.end)] for k in c.itertuples()]).index
    out = snap(f, c, color, args.check)
    x = out.loc[on]
    print(x[x["event"].isin(SHOTS + ["STEAL", "ASSIST", "REBOUND DEF", "REBOUND OFF", "BLOCK"])]
          .groupby(["event", "how"]).size().unstack(fill_value=0).to_string())
    s = x[x["event"].isin(SHOTS) & (x["how"] != "clock only")]
    late = s["film_s"] - s["rim_s"]
    print(f"shots placed {len(s)}/{x['event'].isin(SHOTS).sum()}, scorer late by {late.median():.1f}s "
          f"(middle 80% {late.quantile(.1):.1f} to {late.quantile(.9):.1f})")
    if args.check:
        for how, g in s.groupby("how"):
            t = g[g["tracked_team"].notna()]
            d = g[g["shot_ft"].notna()]
            print(f"{how}: team agrees {(t['tracked_team'] == t['team'].map(color)).mean():.0%} of {len(t)}"
                  + (f", distance makes sense {1 - np.mean([wrong_distance(r.event, r.tags, r.shot_ft) for r in d.itertuples()]):.0%} of {len(d)}"
                     if len(d) else ""))
        t = x[(x["event"] == "STEAL") & (x["how"] == "steal")]
        print(f"steals: team agrees {(t['tracked_team'] == t['team'].map(color)).sum()} of {len(t)}")
        return 0
    out.drop(columns="tracked_team").round(2).to_csv(PBP / f"{args.game}_snapped.csv", index=False)
    print(f"wrote {PBP / args.game}_snapped.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
