"""Read a box score PDF's play by play into a table with one row per event.

Made for the PDFs athletics sites post after a game. It adds up the points, shots,
free throws, rebounds and turnovers and checks them against the box score in the
same PDF, so you know right away if something got read wrong.

Writes data/play_by_play/<game id>.csv: half, clock (seconds left in the half), team
(home or away), event, result, player, tags like fastbreak, and the score after it.
Events the scorer didn't time (rebounds and assists) get the time of the row above,
with timed = False.

Usage:
    python scripts/play_by_play.py "<path to the pdf>" --game 3708160
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

OUT = Path("data/play_by_play")
GIT_COPY = r"C:\Program Files\Git\mingw64\bin\pdftotext.exe"      # Git for Windows comes with it
CLOCK = re.compile(r"(?:^|\s)(\d{1,2}:\d{2}|--)(?=\s|$)")
SCORE = re.compile(r"^\s*(\d+)-(\d+)\s+(?:[HV]\s*\d+|T\w*(?:\s*\d+)?)?\s*")
EVENT = re.compile(r"^(GOOD|MISS)?\s*(.+?)\s+by\s+([^()]+?)\s*((?:\([^)]*\)\s*)*)$")
PERIOD = re.compile(r"^\s*(\d)(?:st|nd|rd|th)\s+(Half|OT|Overtime)\s+Play\s+By\s+Play", re.I)


OVERTIME = re.compile(r"^\s*OT\s*(\d)\s+Play\s+By\s+Play", re.I)
TITLE = re.compile(r"^\s*(.+?)\s+\([^()]*\)\s+-vs-\s+(.+?)\s+\([^()]*\)\s*$")


def game_info(text: str) -> dict[str, str]:
    """Who played and when, from the top of the page."""
    lines = text.splitlines()[:8]
    m = next((m for m in map(TITLE.match, lines) if m), None)
    date = next((m for m in (re.search(r"\b(\d{2})/(\d{2})/(\d{2})\b", line) for line in lines) if m), None)
    return {"away": m[1] if m else "", "home": m[2] if m else "", "date": f"20{date[3]}-{date[1]}-{date[2]}" if date else ""}


def pdf_text(pdf: str, mode: str = "-simple") -> str:
    tool = shutil.which("pdftotext") or (GIT_COPY if Path(GIT_COPY).exists() else None)
    if tool is None:
        raise SystemExit("pdftotext not found, it comes with Git for Windows")
    return subprocess.run([tool, mode, "-enc", "UTF-8", pdf, "-"], capture_output=True, check=True).stdout.decode("utf-8")


def parse(text: str) -> pd.DataFrame:
    rows, skipped, half, clock, score, left, wide = [], [], 0, None, (0, 0), "", ""
    for line in text.replace("\f", "\n").splitlines():
        extra = OVERTIME.match(line)
        if extra:
            half, clock, left = 2 + int(extra[1]), None, ""
            continue
        head = PERIOD.match(line)
        if head:
            half = int(head[1]) + (2 if head[2].lower() != "half" else 0)
            clock, left = None, ""
            continue
        if not half or not line.strip() or line.strip().startswith("VISITORS"):
            continue
        tie = re.fullmatch(r"\s*(\d+)-(\d+)\s*", line)
        if tie:                                                     # a tie score gets a line of its own
            score = int(tie[1]), int(tie[2])
            continue
        if re.fullmatch(r"\s*\d+-\s*", line):                       # a score like 55-100 wraps after the dash
            wide = line.strip()
            continue
        m = CLOCK.search(line)
        if wide and m:
            line, wide = line[:m.end(1)] + "  " + wide + line[m.end(1):].lstrip(), ""
            m = CLOCK.search(line)
        if not m:
            # a long event wraps: its first part sits on the line above its time
            if re.match(r"\s*(GOOD|MISS|FOUL|TURNOVER|STEAL|BLOCK|REBOUND|ASSIST|SUB|TIMEOUT)\b", line):
                left = line
            elif rows and line.strip().endswith(")") and rows[-1]["raw"].count("(") > rows[-1]["raw"].count(")"):
                rows[-1]["raw"] += " " + line.strip()
            else:
                skipped.append(line.strip())
            continue
        away, rest = line[:m.start(1)].strip(), line[m.end(1):]
        timed = m[1] != "--"
        if timed:
            mm, ss = m[1].split(":")
            clock = int(mm) * 60 + int(ss)
        s = SCORE.match(rest)
        if s:
            score, rest = (int(s[1]), int(s[2])), rest[s.end():]
        home = rest.strip()
        if left:
            if len(left) - len(left.lstrip()) > 30:
                home = f"{left.strip()} {home}"
            else:
                away = f"{left.strip()} {away}"
            left = ""
        for team, raw in (("away", away), ("home", home)):
            if raw:
                rows.append(dict(half=half, clock=clock, timed=timed, team=team, raw=raw, away=score[0], home=score[1]))
    for r in rows:
        m = EVENT.match(re.sub(r"\s+", " ", r["raw"]))
        if not m:
            skipped.append(r["raw"])
            r.update(event="?", result="", player="", tags="")
            continue
        r.update(event=m[2].strip(), result={"GOOD": "make", "MISS": "miss"}.get(m[1], ""), player=m[3].strip(),
                 tags="; ".join(re.findall(r"\(([^)]*)\)", m[4])))
    if skipped:
        print(f"{len(skipped)} lines not understood:", *skipped[:10], sep="\n  ")
    cols = ["half", "clock", "timed", "team", "event", "result", "player", "tags", "away", "home"]
    return pd.DataFrame(rows)[cols]


def totals(t: pd.DataFrame) -> dict[str, dict[str, int]]:
    out = {}
    for team, g in t.groupby("team"):
        make, ft, three = g["result"] == "make", g["event"] == "FT", g["event"] == "3PTR"
        shot = (g["result"] != "") & ~ft
        reb = g["event"].isin(["REBOUND OFF", "REBOUND DEF"])
        out[team] = {"fg": f"{(shot & make).sum()}-{shot.sum()}", "3pt": f"{(three & make).sum()}-{three.sum()}",
                     "ft": f"{(ft & make).sum()}-{ft.sum()}", "reb": int(reb.sum()),
                     "to": int((g["event"] == "TURNOVER").sum()), "stl": int((g["event"] == "STEAL").sum()),
                     "ast": int((g["event"] == "ASSIST").sum()), "blk": int((g["event"] == "BLOCK").sum()),
                     "pf": int(g["event"].str.startswith("FOUL").sum()),
                     "pts": int((2 * (shot & make) + (three & make) + (ft & make)).sum())}
    return out


def box_totals(text: str) -> dict[str, dict[str, int]]:
    """The two totals rows: 200 minutes, FG, 3PT, FT, ORB-DRB, then REB PF A TO BLK STL PTS."""
    pair = r"(\d+-\d+)"
    got = re.findall(rf"\b2\d\d\s+{pair}\s+{pair}\s+{pair}\s+{pair}\s+" + r"\s+".join([r"(\d+)"] * 7), text)
    names = ["fg", "3pt", "ft", None, "reb", "pf", "ast", "to", "blk", "stl", "pts"]
    return {team: {n: (v if "-" in v else int(v)) for n, v in zip(names, r) if n} for team, r in zip(("away", "home"), got)}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pdf")
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    args = p.parse_args(argv)
    if not Path(args.pdf).exists():
        print(f"not found: {args.pdf}", file=sys.stderr)
        return 2
    text = pdf_text(args.pdf)
    t = parse(text)
    mine, box = totals(t), box_totals(text)
    final = (t["away"].iloc[-1], t["home"].iloc[-1])
    if box and final != (box["away"]["pts"], box["home"]["pts"]) and final[::-1] == (box["away"]["pts"], box["home"]["pts"]):
        t[["away", "home"]] = t[["home", "away"]].to_numpy()        # some neutral site games list the score the other way
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"{args.game}.csv", index=False)
    (OUT / f"{args.game}_info.json").write_text(json.dumps(game_info(text)), encoding="utf8")
    print(f"{len(t)} events, final score away {t['away'].iloc[-1]} home {t['home'].iloc[-1]}")
    for team in ("away", "home"):
        bad = {k: (mine[team][k], v) for k, v in box.get(team, {}).items() if mine[team][k] != v}
        print(f"{team}: {mine[team]}\n  " + ("no box score totals found to check" if team not in box else
              "matches the box score" if not bad else f"doesn't match (mine, box): {bad}"))
    print(f"wrote {OUT / args.game}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
