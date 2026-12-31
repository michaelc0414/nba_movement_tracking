"""Work out which five players each team had on the floor at every moment.

The box score marks the starters and the play by play logs every sub, so nothing has to be guessed.
Adding up everyone's time and comparing it with the minutes in the box score shows if it's right.

Writes data/play_by_play/<game id>_roster.csv (team, number, player, starter, min) and
       data/play_by_play/<game id>_lineups.csv (team, half, from_clock, to_clock, numbers)

Usage:
    python scripts/lineups.py "<box score pdf>" --game 3708160
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_by_play import pdf_text  # noqa: E402

PBP = Path("data/play_by_play")
ROW = re.compile(r"^\s*(\d{1,2})\s+(\S.*?,\S.*?)\s+(\*)?\s+(\d+)\s+\d+-\d+\s")


def roster(text: str) -> pd.DataFrame:
    """Visitors are listed first."""
    rows, team = [], -1
    for line in text.splitlines():
        if re.match(r"^\s*#\s+Player\s+GS", line):
            team += 1
        m = ROW.match(line)
        if m and 0 <= team <= 1:
            rows.append((("away", "home")[team], int(m[1]), m[2].strip().upper(), bool(m[3]), int(m[4]), m[2].strip()))
    return pd.DataFrame(rows, columns=["team", "number", "player", "starter", "min", "spelled"]).drop_duplicates(["team", "number"])


def lineups(events: pd.DataFrame, who: pd.DataFrame, half_s: float = 1200) -> pd.DataFrame:
    rows = []
    for team, r in who.groupby("team"):
        # long names get cut off in the play by play, so match on the start of the name
        number = {n: next((k for p, k in zip(r["player"], r["number"]) if p.startswith(n)), None)
                  for n in events.loc[events["team"] == team, "player"].dropna().unique()}
        on = set(r.loc[r["starter"], "number"])
        for half in sorted(events["half"].unique()):
            since = half_s if half <= 2 else 300
            subs = events[(events["team"] == team) & (events["half"] == half) & events["event"].isin(["SUB IN", "SUB OUT"])]
            for clock, g in subs.groupby("clock", sort=False):
                if clock < since:
                    rows.append((team, half, since, clock, " ".join(map(str, sorted(on)))))
                since = clock
                on = on - {number[p] for p in g.loc[g["event"] == "SUB OUT", "player"]}
                on = on | {number[p] for p in g.loc[g["event"] == "SUB IN", "player"]}
            rows.append((team, half, since, 0, " ".join(map(str, sorted(on)))))
    return pd.DataFrame(rows, columns=["team", "half", "from_clock", "to_clock", "numbers"])


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pdf")
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    args = p.parse_args(argv)
    who = roster(pdf_text(Path(args.pdf)))
    events = pd.read_csv(PBP / f"{args.game}.csv")
    events["player"] = events["player"].str.upper().str.strip()
    lines = lineups(events, who)
    sizes = lines["numbers"].str.split().str.len()
    print(f"{len(lines)} lineups, {(sizes == 5).sum()} with exactly five players")
    lines["s"] = lines["from_clock"] - lines["to_clock"]
    for t, r in who.groupby("team"):
        k = lines[lines["team"] == t]
        mins = [k.loc[[str(n) in v.split() for v in k["numbers"]], "s"].sum() / 60 for n in r["number"]]
        off = [f"#{n} {m:.1f} vs {b}" for n, m, b in zip(r["number"], mins, r["min"]) if abs(m - b) > 1]
        print(f"{t}: minutes match the box score for {len(r) - len(off)} of {len(r)}" + (f", off: {', '.join(off)}" if off else ""))
    who.to_csv(PBP / f"{args.game}_roster.csv", index=False)
    lines.drop(columns="s").to_csv(PBP / f"{args.game}_lineups.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
