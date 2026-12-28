"""Put every play by play event at its moment in the film, using the clock from read_clock.py.

Writes data/play_by_play/<game id>_film.csv: the event table plus segment, film_s (seconds into that
segment), film_end_s and note. The clock can be stopped for a while, so an event at a stopped clock
(free throws, subs) happened somewhere from film_s to film_end_s. note says "ok", "clock hidden"
(the time is estimated between two readings) or "not on film".

The scorer types events in live, so they can land a few seconds after the real play.

Usage:
    python scripts/match_events.py --game 3708160
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PBP, CLOCK = Path("data/play_by_play"), Path("data/clock")


def match(events: pd.DataFrame, clock: pd.DataFrame) -> pd.DataFrame:
    out = []
    looks = {h: g.sort_values(["segment", "frame"]).reset_index(drop=True)
             for h, g in clock.dropna(subset=["clock"]).groupby("half")}
    for e in events.itertuples():
        g = looks.get(e.half)
        miss = dict(segment=np.nan, film_s=np.nan, film_end_s=np.nan, note="not on film")
        if g is None or np.isnan(e.clock):
            out.append(miss)
            continue
        # the display shows whole seconds: 9:08 covers 9:08.0 to 9:08.99
        on = np.flatnonzero(np.floor(g["clock"].to_numpy() + 0.05) == e.clock)
        if len(on) == 0:
            off = np.abs(g["clock"].to_numpy() - e.clock)
            if off.min() > 1.5:
                out.append(miss)
                continue
            on = np.array([int(off.argmin())])
        a, b = g.iloc[on[0]], g.iloc[on[-1]]
        same = g.iloc[on][g.iloc[on]["segment"] == a["segment"]]
        out.append(dict(segment=int(a["segment"]), film_s=a["time_s"], film_end_s=same["time_s"].iloc[-1],
                        note="ok" if g.iloc[on]["sure"].any() else "clock hidden"))
    return pd.concat([events.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    args = p.parse_args(argv)
    for f in (PBP / f"{args.game}.csv", CLOCK / f"{args.game}.csv"):
        if not f.exists():
            print(f"not found: {f}", file=sys.stderr)
            return 2
    m = match(pd.read_csv(PBP / f"{args.game}.csv"), pd.read_csv(CLOCK / f"{args.game}.csv"))
    m.to_csv(PBP / f"{args.game}_film.csv", index=False)
    print(m["note"].value_counts().to_string())
    print(f"wrote {PBP / args.game}_film.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
