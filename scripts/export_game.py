"""Put everything we trust about one game in a single file that can be handed to someone else.

Writes data/export/<date> <away> at <home>.md: what was checked, what each column means, then the
tables. Film columns are only there if the game passed its film checks, otherwise the file says why.

Usage:
    python scripts/export_game.py --game 3708160
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_by_play import totals  # noqa: E402

PBP, POSS, OUT = Path("data/play_by_play"), Path("data/possessions"), Path("data/export")
MEANING = {
    "possessions": "One row per possession. seconds is game clock. first_shot_s is seconds into the possession. transition means the "
                   "first shot came within 8 seconds of a steal or defensive rebound. home_score and away_score are the score before it. "
                   "offense_five and defense_five are jersey numbers.",
    "events": "Every play by play event in order. clock is seconds left in the half (or overtime, which is half 3 and up). "
              "Scorers type live, so a clock can be a few seconds late.",
    "players": "Added up from the events. min comes from the box score.",
    "clock": "The game clock couldn't be read in this film, so it was worked out from the play by play and which end the play was at. The clock "
             "column in the events table is still the scorer's. film_s is where each event is in the film, and for events with matched = clock only "
             "it can be a few seconds off. film_off_s is how far off it could be.",
    "film": "In the events table: release_ft_x is 0 to 50 across the floor and release_ft_y is 0 to 94 along it, for where the ball was "
            "let go. shot_ft is distance from the rim. matched says how it was tied to the film. name_check says whether the tracker's "
            "player is the one the scorer wrote down. Blank means the film didn't show it clearly enough, not zero.",
}


def main(argv: list[str]) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--game", required=True)
    a.add_argument("--film", action="store_true", help="Include film columns. run_games.py only sets this if the checks passed")
    a.add_argument("--why", default="film wasn't processed", help="Why there's no film data")
    args = a.parse_args(argv)
    g = args.game
    info = json.loads((PBP / f"{g}_info.json").read_text(encoding="utf8"))
    ev, who = pd.read_csv(PBP / f"{g}.csv"), pd.read_csv(PBP / f"{g}_roster.csv")
    po = pd.read_csv(POSS / (f"{g}.csv" if args.film else f"{g}_nofilm.csv"))
    full = {t: r["player"].tolist() for t, r in who.groupby("team")}
    ev["player"] = [next((f for f in full[t] if isinstance(p, str) and f.startswith(p.upper())), p) for t, p in zip(ev["team"], ev["player"])]

    # checks made here, from the files, so the export can't claim something that isn't so
    final = {"away": int(ev["away"].iloc[-1]), "home": int(ev["home"].iloc[-1])}
    pts = po.groupby("offense")["points"].sum().to_dict()
    mine = totals(ev.fillna({"result": ""}))
    n = po["offense"].value_counts().to_dict()
    lines = pd.read_csv(PBP / f"{g}_lineups.csv")
    five = (lines["numbers"].str.split().str.len() == 5).mean()
    twice = ((po["offense"] == po["offense"].shift()) & (po["half"] == po["half"].shift())).sum()
    guessed = False
    checks = [("possession points add up to the final score", pts == final, f"{pts} and {final}"),
              ("event points add up to the final score", {t: mine[t]["pts"] for t in final} == final, ""),
              ("both teams have about the same number of possessions", abs(n["home"] - n["away"]) <= 3, f"{n}"),
              ("lineups have exactly five players", five == 1, f"{five:.0%} of lineups"),
              ("possessions switch teams every time", twice == 0, f"{twice} didn't, usually a missing entry by the scorer")]

    rows = []
    for t, r in who.groupby("team"):
        for q in r.itertuples():
            e = ev[(ev["team"] == t) & (ev["player"] == q.player)]
            c, made = e["event"].value_counts(), e["result"] == "make"
            shot, three, ft = e["event"].isin(["3PTR", "JUMPER", "LAYUP", "DUNK", "TIPIN"]), e["event"] == "3PTR", e["event"] == "FT"
            rows.append(dict(team=t, number=q.number, player=q.spelled, starter=q.starter, min=q.min,
                             pts=int(2 * (shot & made).sum() + (three & made).sum() + (ft & made).sum()),
                             fgm=(shot & made).sum(), fga=shot.sum(), tpm=(three & made).sum(), tpa=three.sum(), ftm=(ft & made).sum(),
                             fta=ft.sum(), oreb=c.get("REBOUND OFF", 0), dreb=c.get("REBOUND DEF", 0), ast=c.get("ASSIST", 0),
                             tov=c.get("TURNOVER", 0), stl=c.get("STEAL", 0), blk=c.get("BLOCK", 0),
                             fouls=int(e["event"].str.startswith("FOUL").sum())))
    ev = ev.drop(columns="timed")
    if args.film:
        f = pd.read_csv(PBP / f"{g}_named.csv")
        clock = pd.read_csv(Path("data/clock") / f"{g}.csv")
        guessed = "off_s" in clock
        if guessed:
            # a worked out clock can slip by a possession or two and still look right. The shooters' names
            # don't come from the clock, so a video file only stays in if they back it up
            named = f[(f["how"] == "shot") & f["name_check"].isin(["agrees", "moved", "differs"])]
            right = (named["name_check"] == "agrees").groupby(named["segment"]).agg(["sum", "size"])
            good_files = right.index[(right["size"] >= 3) & (right["sum"] / right["size"] >= 0.7)]
            files, kept = clock["segment"].nunique(), right.loc[good_files, "size"].sum() / max(right["size"].sum(), 1)
            out = ~f["segment"].isin(good_files)
            f.loc[out, ["how", "name_check"]] = None
            f.loc[out, ["segment", "film_s", "moment_s", "court_x", "court_y", "shot_ft"]] = float("nan")
            po.loc[~po["segment"].isin(good_files), [c for c in ("segment", "film_start", "film_end") if c in po]] = float("nan")
            checks.append(("film: video files where the shooters back up the clock", kept >= 0.6,
                           f"{len(good_files)} of {files} files with {kept:.0%} of the tracked shots, the others are left blank. "
                           f"Before that the shooter was right on {right['sum'].sum() / max(right['size'].sum(), 1):.0%} of {right['size'].sum()}"))
        ev["matched"] = f["how"]
        shots = f["event"].isin(["3PTR", "JUMPER", "LAYUP", "DUNK", "TIPIN"])
        # only a tracked shot by the right player has a release spot. At the rim is where the ball ended up
        trust = shots & (f["how"] == "shot") & f["name_check"].isin(["agrees", "moved"]) & f["court_x"].between(-1, 51)
        # and not if the distance contradicts the scorer, that's likely the wrong shot. The check below still counts those
        fits = f["shot_ft"].where(f["event"] == "3PTR", 99) >= 20
        fits &= f["shot_ft"] <= f["event"].map({"LAYUP": 12, "DUNK": 12, "TIPIN": 12, "JUMPER": 24}).fillna(99)
        for new, old in (("release_ft_x", "court_x"), ("release_ft_y", "court_y"), ("shot_ft", "shot_ft")):
            ev[new] = f[old].where(trust & fits).round(1)
        ev["name_check"] = f["name_check"]
        ev["film_segment"], ev["film_s"] = f["segment"].astype("Int64"), f["moment_s"].fillna(f["film_s"]).round(1)
        if guessed:
            near = pd.merge_asof(f.reset_index()[["index", "segment", "film_s"]].dropna().astype({"segment": "int64"}).sort_values("film_s"),
                                 clock[["segment", "time_s", "off_s"]].sort_values("time_s"), left_on="film_s", right_on="time_s",
                                 by="segment", direction="nearest").set_index("index")["off_s"]
            ev["film_off_s"] = near.reindex(ev.index).where(f["how"] == "clock only")
            checks.append(("film: worked out clock is sure of itself", (clock["off_s"] < 3).mean() > 0.8,
                           f"within 3 seconds for {(clock['off_s'] < 3).mean():.0%} of the film"))
        three = f["event"] == "3PTR"
        far = f["shot_ft"].where(three, 99)[trust] >= 20              # the line is 21.65 in the corners, 22.15 up top
        near = f["shot_ft"].where(~three, 0)[trust] <= 24
        good = far & near
        on = shots & f["segment"].notna() if guessed else shots             # files that were left blank don't count
        found = (f.loc[on, "how"].notna() & (f.loc[on, "how"] != "clock only")).mean()
        ok = f.loc[shots & (f["how"] == "shot"), "name_check"]
        checks += [("film: shots found", found > 0.6, f"{found:.0%}"),
                   ("film: tracker's shooter is the scorer's shooter", (ok == "agrees").mean() > 0.9, f"{(ok == 'agrees').mean():.0%} of {len(ok)}"),
                   ("film: threes are tracked behind the line and twos inside it", good.mean() > 0.9, f"{good.mean():.0%} of {len(good)}")]

        bad = [c[0][6:] + f" ({c[2]})" for c in checks if c[0].startswith("film") and not c[1]]
        if len(good) < 30:
            bad.append(f"only {len(good)} shots have a release spot")
        if bad:                         # don't hand over film numbers that didn't hold up
            print("film left out: " + "; ".join(bad))
            return main(["--game", g, "--why", "the film was tracked but it failed: " + "; ".join(bad)])

    text = [f"# {info['away']} at {info['home']}, {info['date']}", "", f"Final: {info['away']} {final['away']}, {info['home']} {final['home']}. "
            "In every table, away and home mean these two teams, as the box score lists them.", "",
            f"**Film data:** {'included, it passed the checks below' if args.film else 'not included, ' + args.why}", "", "## Checks", ""]
    text += [f"- {'PASS' if ok else 'CHECK THIS'}: {name}{' (' + note + ')' if note else ''}" for name, ok, note in checks]
    text += ["", "## What the tables mean", ""] + [f"- **{k}**: {v}" for k, v in MEANING.items() if {"film": args.film, "clock": guessed}.get(k, True)]
    tables = {"players": pd.DataFrame(rows), "possessions": po.drop(columns=[c for c in ("tracked",) if c in po]), "events": ev}
    for name, t in tables.items():
        text += ["", f"## {name}", "", "```csv", t.to_csv(index=False, lineterminator="\n").strip(), "```"]
    OUT.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w .-]", "", f"{info['date']} {info['away']} at {info['home']}").strip(" .")
    (OUT / f"{name}.md").write_text("\n".join(text) + "\n", encoding="utf8")
    bad = [c[0] for c in checks if not c[1]]
    print(f"wrote {OUT / name}.md, " + ("every check passed" if not bad else "look at: " + "; ".join(bad)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
