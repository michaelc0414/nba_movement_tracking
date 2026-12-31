"""Split a game into possessions, tie each one to the film, and say where all ten players were.

A possession is everything one team does until the other team gets the ball. An offensive rebound
keeps it going, and so do free throws after a made basket.

Writes:
    data/possessions/<game id>.csv
        one row per possession: offense, how it started, how it ended, points, how long it took,
        shots, both fives, the score before it, and where it is on film. tracked is how much of it
        the trackers covered
    data/possessions/<game id>_floor.parquet
        where the named players were, five times a second. ft_from_hoop and side_ft are flipped so
        the offense always goes the same way: ft_from_hoop is feet out from the basket along the
        floor's length, side_ft is feet to the left (minus) or right (plus) of it, facing the hoop

Usage:
    python scripts/possessions.py --game 3708160
    python scripts/possessions.py --game 3708160 --no-film     (only needs play_by_play.py and lineups.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PBP, POS, OUT = Path("data/play_by_play"), Path("data/positions"), Path("data/possessions")
SHOTS = {"3PTR": 3, "JUMPER": 2, "LAYUP": 2, "DUNK": 2, "TIPIN": 2}
OFFENSE = set(SHOTS) | {"FT", "TURNOVER", "REBOUND OFF"}
OTHER = {"home": "away", "away": "home"}
HOOP_FT = 5.25          # hoop to the baseline
EARLY_S = 8             # a first shot this soon after a stop counts as transition


def split(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for half, h in ev.groupby("half"):
        o = h[h["event"].isin(OFFENSE)]
        made = o["event"].isin(SHOTS) & (o["result"] == "make")
        # after a basket or turnover it's the other team's ball, unless it's the free throw that goes with it
        over = (made | (o["event"] == "TURNOVER")).shift(fill_value=False)
        fouls = h[h["event"].str.startswith("FOUL")]
        fouled = np.array([((fouls["team"] != t) & (fouls["clock"] == c)).any() for t, c in zip(o["team"], o["clock"].shift())], bool)
        and_one = (o["event"] == "FT") & ((o["clock"].shift() - o["clock"] <= 3) | fouled)
        new = (o["team"] != o["team"].shift()) | (over & ~and_one)
        since, start = 1200 if half <= 2 else 300, "start of half"
        for _, g in o.groupby(new.cumsum()):
            team, last = g["team"].iloc[0], g.iloc[-1]
            shots, fts = g[g["event"].isin(SHOTS)], g[g["event"] == "FT"]
            pts = int(sum(SHOTS[e] for e in shots.loc[shots["result"] == "make", "event"]) + (fts["result"] == "make").sum())
            buckets = (shots["result"] == "make").any()
            if last["event"] == "TURNOVER":
                stolen = h[(h["event"] == "STEAL") & (h["clock"] == last["clock"]) & (h["team"] != team)]
                end, nxt = "turnover", "steal" if len(stolen) else "dead ball turnover"
            elif last["event"] == "FT":
                end = "basket and free throw" if buckets else "free throws"
                nxt = "made free throw" if last["result"] == "make" else "missed free throw"
            elif buckets:
                end, nxt = "made " + ("3" if last["event"] == "3PTR" else "2"), "made basket"
            else:
                end, nxt = "miss", "defensive rebound"
            first = shots.iloc[0] if len(shots) else None
            rows.append(dict(half=half, offense=team, start=start, end=end, points=pts, start_clock=since,
                             end_clock=int(last["clock"]), seconds=since - int(last["clock"]),
                             first_shot_s=np.nan if first is None else since - first["clock"],
                             shots=len(shots), threes=int((shots["event"] == "3PTR").sum()), free_throws=len(fts),
                             offensive_rebounds=int((g["event"] == "REBOUND OFF").sum()),
                             shooter=None if shots.empty else shots.iloc[-1]["player"],
                             first_row=g.index[0], last_row=g.index[-1]))
            since, start = int(last["clock"]), nxt
    p = pd.DataFrame(rows)
    p.insert(0, "possession", np.arange(1, len(p) + 1))
    p["transition"] = p["start"].isin(["steal", "defensive rebound"]) & (p["first_shot_s"] <= EARLY_S)
    before = p.groupby("offense")["points"].cumsum() - p["points"]
    p["home_score"], p["away_score"] = (np.where(p["offense"] == t, before,
                                                 p["points"].where(p["offense"] == t, 0).cumsum()) for t in ("home", "away"))
    return p


def add_lineups(p: pd.DataFrame, lines: pd.DataFrame) -> None:
    def five(team: str, r) -> str:
        # the middle of the possession, so a sub at either end doesn't matter
        mid = (r.start_clock + r.end_clock) / 2
        g = lines[(lines["team"] == team) & (lines["half"] == r.half) & (lines["from_clock"] >= mid) & (lines["to_clock"] <= mid)]
        return g["numbers"].iloc[-1] if len(g) else ""
    p["offense_five"] = [five(r.offense, r) for r in p.itertuples()]
    p["defense_five"] = [five(OTHER[r.offense], r) for r in p.itertuples()]


def add_film(p: pd.DataFrame, ev: pd.DataFrame, clock: pd.DataFrame) -> None:
    """Film start and end. The exact moment if the trackers saw it, the clock if not."""
    clock = clock.dropna(subset=["clock"])
    seg, start, end = [], [], []
    for r in p.itertuples():
        c = clock[(clock["half"] == r.half) & (clock["clock"] <= r.start_clock + 0.5) & (clock["clock"] >= r.end_clock)]
        e = ev.loc[r.last_row]
        if c.empty:
            seg.append(np.nan), start.append(np.nan), end.append(np.nan)
            continue
        s = e["segment"] if not np.isnan(e["segment"]) else c["segment"].iloc[-1]
        c = c[c["segment"] == s]
        # the last look at the starting clock: if the clock was stopped, this is when it got going again
        a = c.loc[c["clock"] >= r.start_clock - 1, "time_s"].max() if len(c) else np.nan
        if np.isnan(a) and len(c):
            a = c["time_s"].iloc[0]
        b = next((v for v in (e["rim_s"], e["moment_s"], e["film_s"]) if not np.isnan(v)), c["time_s"].max())
        seg.append(s), start.append(a), end.append(max(a, b) if not np.isnan(a) else np.nan)
    p["segment"], p["film_start"], p["film_end"] = seg, np.round(start, 2), np.round(end, 2)


def hoops(ev: pd.DataFrame) -> dict[tuple[int, str], float]:
    """Which end each team shoots at each half, going by where their tracked shots came from."""
    s = ev[ev["event"].isin(SHOTS) & (ev["how"] == "shot") & (ev["event"] != "3PTR")]
    # teams go opposite ways and switch at half (overtime stays the same), so every shot says the same one thing
    way = np.where(s["court_y"] > 47, 1, -1) * np.where(s["team"] == "home", 1, -1) * np.where(s["half"] == 1, 1, -1)
    first = 1 if way.sum() >= 0 else -1
    return {(h, t): 94 - HOOP_FT if first * (1 if t == "home" else -1) * (1 if h == 1 else -1) > 0 else HOOP_FT
            for h in ev["half"].unique() for t in OTHER}


def floor(p: pd.DataFrame, ev: pd.DataFrame, clips: pd.DataFrame, home: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Named players on the floor during each possession, and who the ball tracker says had it."""
    hoop, out, held = hoops(ev), [], []
    side = {home: "home", "dark" if home == "light" else "light": "away"}
    for c in clips.itertuples():
        mine = p[(p["segment"] == c.segment) & (p["film_end"] > c.start) & (p["film_start"] < c.end)]
        if mine.empty or not (POS / f"{c.clip}_names.parquet").exists():
            continue
        t = pd.read_parquet(POS / f"{c.clip}_players.parquet")
        names = pd.read_parquet(POS / f"{c.clip}_names.parquet")
        ball = pd.read_parquet(POS / f"{c.clip}_ball.parquet")
        t = t[t["frame"] % 6 == 0].copy()
        length = (names["end"] - names["start"]).median()
        names["slice"], t["slice"] = (names["start"] / length).round().astype(int), (t["time_s"] // length).astype(int)
        t = t.merge(names[["player", "slice", "number", "name", "sure"]], on=["player", "slice"])
        for r in mine.itertuples():
            g = t[t["time_s"].between(r.film_start, r.film_end)]
            y0 = hoop[r.half, r.offense]
            way = 1 if y0 < 47 else -1
            team = g["team"].map(side)
            out.append(pd.DataFrame(dict(
                possession=r.possession, time_s=g["time_s"].round(3), team=team, role=np.where(team == r.offense, "offense", "defense"),
                number=g["number"], name=g["name"], sure=g["sure"], x=g["x"], y=g["y"],
                ft_from_hoop=(g["y"] - y0) * way, side_ft=(g["x"] - 25) * way, speed=g["speed"])))
            b = ball[ball["time_s"].between(r.film_start + 1.5, r.film_end - 0.3) & (ball["holder"] > 0)]
            held.append((r.possession, (b["team"].map(side) == r.offense).sum(), len(b)))
    f = pd.concat(out, ignore_index=True)
    h = pd.DataFrame(held, columns=["possession", "right", "n"]).groupby("possession").sum()
    return f, h


def main(argv: list[str]) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    a.add_argument("--home", choices=["light", "dark"], default="light", help="Home jersey color")
    a.add_argument("--no-film", action="store_true", help="Possessions from the play by play alone")
    args = a.parse_args(argv)
    need = {"ev": PBP / f"{args.game}_named.csv", "lines": PBP / f"{args.game}_lineups.csv",
            "clock": Path("data/clock") / f"{args.game}.csv", "clips": POS / f"g{args.game}_clips.csv"}
    if args.no_film:
        need = {"ev": PBP / f"{args.game}.csv", "lines": need["lines"]}
    for f in need.values():
        if not f.exists():
            print(f"not found: {f}", file=sys.stderr)
            return 2
    ev, lines, *film = (pd.read_csv(f) for f in need.values())
    p = split(ev)
    add_lineups(p, lines)
    if film:
        add_film(p, ev, film[0])
        f, held = floor(p, ev, film[1], args.home)
        looks = f.groupby("possession")["time_s"].nunique() / 5
        p["tracked"] = (p["possession"].map(looks) / (p["film_end"] - p["film_start"]).clip(lower=0.2)).clip(upper=1).fillna(0).round(2)

    print("team  possessions  formula  points  final  per possession")
    for t, g in p.groupby("offense"):
        e = ev[ev["team"] == t]
        n = {k: e["event"].isin(v).sum() for k, v in
             dict(fga=list(SHOTS), oreb=["REBOUND OFF"], to=["TURNOVER"], fta=["FT"]).items()}
        guess = n["fga"] - n["oreb"] + n["to"] + 0.44 * n["fta"]
        print(f"{t}  {len(g):8d}  {guess:10.1f}  {g['points'].sum():5d}  {ev[t].iloc[-1]:5d}  {g['points'].mean():10.2f}")
    same = (p["offense"] == p["offense"].shift()) & (p["half"] == p["half"].shift())
    print(f"back to back possessions by one team: {same.sum()}" + (f" (numbers {p.loc[same, 'possession'].tolist()})" if same.any() else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    if not film:
        p.drop(columns=["first_row", "last_row"]).to_csv(OUT / f"{args.game}_nofilm.csv", index=False)
        print(f"wrote {OUT / args.game}_nofilm.csv")
        return 0
    print(f"on film {p['segment'].notna().sum()} of {len(p)}, tracked for {(p['tracked'] * p['seconds']).sum() / p['seconds'].sum():.0%} of their time")
    enough = held[held["n"] >= 30]
    print(f"ball tracker has the offense holding it {held['right'].sum() / held['n'].sum():.0%} of the time, "
          f"most of the time in {(enough['right'] / enough['n'] > 0.5).mean():.0%} of {len(enough)} possessions")
    p.drop(columns=["first_row", "last_row"]).to_csv(OUT / f"{args.game}.csv", index=False)
    f.round(2).to_parquet(OUT / f"{args.game}_floor.parquet", index=False)
    print(f"wrote {OUT / args.game}.csv and _floor.parquet")
    bad = enough[enough["right"] / enough["n"] <= 0.5]
    if len(bad):
        print("worth a look:", bad.index.tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
