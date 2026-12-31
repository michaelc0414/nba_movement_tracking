"""Run the whole pipeline on a set of games and watch it go. Makes one file per game in data/export.

Finds the box score PDF that goes with each game by date and team names. Checks the film first, and
only tracks it if the court lines fit. If they don't, the file still gets made from the play by play
and says why there's no film in it. If the game clock can't be read, it gets worked out from the play
by play and which end the play is at (guess_clock.py), and the file says so.

Safe to stop with Ctrl+C and run again, finished clips are kept. Everything printed is also saved in
data/logs.

Usage:
    python scripts/run_games.py --match Evergreen
    python scripts/run_games.py --match Evergreen --no-film       (just the play by play, takes seconds)
    python scripts/run_games.py --match 3708160                 (one game)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_by_play import game_info, pdf_text  # noqa: E402

FILMS = Path.home() / "Documents/VideoExpress/Download"
PDFS = Path.home() / "Downloads"
CLOCK_NEEDED = 0.8      # share of the film the read clock has to be sure about, or it gets worked out instead
FOLDER = re.compile(r"^(\d{4})\.(\d\d)\.(\d\d) - (.+?) at (.+?) \((\d+)\)$")


def clock(s: float) -> str:
    return f"{int(s) // 3600}:{int(s) // 60 % 60:02d}:{int(s) % 60:02d}"


def alike(a: str, b: str) -> float:
    a, b = (re.sub(r"[^a-z]", "", x.lower()) for x in (a, b))
    return SequenceMatcher(None, a, b).ratio()


def step(name: str, script: str, *args: str) -> tuple[bool, str]:
    """Run one script, with a live line showing how far along it is."""
    t0, text, bar = time.time(), [], ""
    log = Path("data/logs") / f"{time.strftime('%Y-%m-%d')}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    p = subprocess.Popen([sys.executable, "-u", f"scripts/{script}.py", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    width = max(shutil.get_terminal_size((100, 20)).columns - 2, 60)

    def show(note: str, end: str = "") -> None:
        print("\r" + f"    {name:<22} {note}"[:width].ljust(width), end=end, flush=True)

    show("starting")
    try:
        with log.open("a", encoding="utf8") as f:
            f.write(f"\n=== {time.strftime('%H:%M:%S')} {script} {' '.join(args)}\n")
            for line in p.stdout:
                f.write(line)
                text.append(line.rstrip())
                m = re.match(r"^\s*(\d+)/(\d+)\b", line)
                if m and int(m[2]):
                    k, n = int(m[1]), int(m[2])
                    spent = time.time() - t0
                    done = int(24 * k / n)
                    bar = f"[{'#' * done}{'.' * (24 - done)}] {k}/{n}  {clock(spent)} so far, about {clock(spent / k * (n - k))} left"
                show(bar or line.strip())
        p.wait()
    except KeyboardInterrupt:
        p.terminate()
        p.wait()
        print("\nstopped. Run the same command to pick up where it left off.")
        raise SystemExit(130) from None
    show(f"{'done' if p.returncode == 0 else 'FAILED'} in {clock(time.time() - t0)}", "\n")
    if p.returncode:
        print("      " + "\n      ".join(text[-3:]) + f"\n      full output in {log}")
    return p.returncode == 0, "\n".join(text)


def main(argv: list[str]) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--match", required=True, help="Only games with this in the folder name, like Evergreen or a game id")
    a.add_argument("--films", type=Path, default=FILMS, help="Folder with the Video Express game folders")
    a.add_argument("--pdfs", type=Path, default=PDFS, help="Folder with the box score PDFs")
    a.add_argument("--no-film", action="store_true", help="Skip the film and only use the play by play")
    args = a.parse_args(argv)
    games = sorted((d, m) for d in args.films.iterdir() if (m := FOLDER.match(d.name)) and args.match.lower() in d.name.lower())
    if not games:
        print(f"no games matching {args.match} in {args.films}", file=sys.stderr)
        return 2
    papers = []
    for f in args.pdfs.glob("*.pdf"):
        try:
            i = game_info(pdf_text(str(f)))
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            continue
        if i["date"] and i["home"]:
            papers.append((f, i))
    print(f"{len(games)} games, {len(papers)} box scores\n")
    summary, t0 = [], time.time()
    for k, (folder, m) in enumerate(games, 1):
        game, away, home = m[6], m[4], m[5]
        print(f"[{k}/{len(games)}] {m[1]}-{m[2]}-{m[3]}  {away} at {home}")
        same = [(max(alike(away, i["away"]) + alike(home, i["home"]), alike(away, i["home"]) + alike(home, i["away"])), str(f))
                for f, i in papers if i["date"] == f"{m[1]}-{m[2]}-{m[3]}"]
        if not same or max(same)[0] < 0.9:
            print("    no box score PDF for this game, skipping it")
            summary.append((away, home, "no PDF"))
            continue
        pdf = max(same)[1]
        ok = all(step(n, s, *x)[0] for n, s, x in (("play by play", "play_by_play", [pdf, "--game", game]),
                                                   ("lineups", "lineups", [pdf, "--game", game]),
                                                   ("possessions", "possessions", ["--game", game, "--no-film"])))
        if not ok:
            summary.append((away, home, "FAILED on the play by play"))
            continue
        why, film = "", False
        if args.no_film:
            why = "it was run without film"
        elif list(folder.rglob("*tmp")):
            why = "the film was still downloading"
        elif not step("film check", "film_check", str(folder))[0]:
            why = "the film check failed"
        else:
            r = json.loads((Path("data/film_check") / f"{game}.json").read_text())
            why = "" if r["court_ok"] else "the court lines don't fit well enough"
            if not why:
                film = track(game, folder, r["clock_ok"])
                why = "" if film else "a film step failed"
        if why:
            print(f"    no film data: {why}")
        done, text = step("export", "export_game", "--game", game, *(["--film"] if film else ["--why", why]))
        note = text.splitlines()[-1].split(".md, ")[-1] if done else "export FAILED"
        used = film and "film left out" not in text
        summary.append((away, home, f"{'film + play by play' if used else 'play by play only'}, {note}"))
    print(f"\nfinished in {clock(time.time() - t0)}")
    for away, home, note in summary:
        print(f"  {away} at {home}: {note}")
    return 0


def clock_was_read(game: str) -> bool:
    """True if there's a clock from read_clock.py that covers most of the game."""
    f = Path(f"data/clock/{game}.csv")
    if not f.exists():
        return False
    c = pd.read_csv(f)
    return "off_s" not in c and c["sure"].mean() >= CLOCK_NEEDED


def track(game: str, folder: Path, readable: bool) -> bool:
    """Everything that needs film. Tries both jersey colors for home, since neutral site games can go either way."""
    f, g, clock_file = str(folder), ["--game", game], Path(f"data/clock/{game}.csv")
    if readable and not clock_file.exists():
        step("reading the clock", "read_clock", f, *g, "--learn", "3")
    read = clock_was_read(game)
    if not read:
        print("    the clock can't be read all the way through, so it's being worked out from the play by play")
        if clock_file.exists() and "off_s" not in pd.read_csv(clock_file, nrows=1):
            clock_file.replace(clock_file.with_name(f"{game}_read.csv"))        # keep what was read
        if not step("working out the clock", "guess_clock", f, *g)[0]:
            return False
    if not step("matching events", "match_events", *g)[0]:
        return False
    todo = ("tracking", "track_game", f, *g, "--all")
    if not step(*todo)[0] and not step(*todo)[0]:          # finished clips are kept, so a second go only redoes what broke
        return False
    # the shots the trackers saw make a worked out clock better
    if not read and not (step("clock from the shots", "guess_clock", f, *g, "--shots")[0] and step("matching again", "match_events", *g)[0]):
        return False
    best = (-1.0, "light")
    for color in ("light", "dark"):
        ok, text = step(f"home in {color}?", "snap_events", *g, "--home", color, "--check")
        m = re.search(r"shot: team agrees (\d+)%", text)
        if ok and m:
            best = max(best, (float(m[1]), color))
    home = ["--home", best[1]]
    return all(step(n, s, *x)[0] for n, s, x in (
        ("snapping events", "snap_events", [*g, *home]), ("naming players", "name_players", [f, *g, *home]),
        ("using the names", "snap_events", [*g, "--names"]), ("possessions on film", "possessions", [*g, *home])))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
