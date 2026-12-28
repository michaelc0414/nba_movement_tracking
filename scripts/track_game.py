"""Run the trackers on every stretch of a game where something happened.

Uses the events match_events.py put on the film. Every shot, steal and turnover gets the seconds
around it tracked (players, teams, ball, shots), and stretches that overlap are done as one clip.
Finished clips are skipped, so it can be stopped and started again.

Writes the same files as game_clip.py and ball_track.py for each clip, plus:
    data/positions/<clip>_spots.parquet     every place the ball detector thought it saw the ball
    data/positions/g<game id>_clips.csv     the list of clips: clip, segment, start, end

Usage:
    python scripts/track_game.py "<game folder with the Segment mp4s>" --game 3708160
    python scripts/track_game.py ... --segments 3          (only some segments)
    python scripts/track_game.py ... --redo-ball           (new ball rules, no models)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ball_track  # noqa: E402
import game_clip  # noqa: E402
import team_model  # noqa: E402
from player_tracks import build  # noqa: E402

POS, CALIB = Path("data/positions"), Path("data/calibration")
KINDS = ["3PTR", "JUMPER", "LAYUP", "DUNK", "TIPIN", "STEAL", "TURNOVER", "BLOCK"]
COLUMNS = ["event", "start", "end", "player", "team", "x", "y", "to_player", "rim", "shot_ft", "kind", "peak_ft"]
BEFORE_S, AFTER_S = 10, 3        # the scorer types late, so most of the room goes before


def stretches(film: pd.DataFrame, lengths: dict[int, float]) -> pd.DataFrame:
    e = film[film["event"].isin(KINDS) & film["segment"].notna()].sort_values(["segment", "film_s"])
    out: list[list] = []
    for s, t in zip(e["segment"].astype(int), e["film_s"]):
        a, b = max(int(t - BEFORE_S), 0), min(int(np.ceil(t + AFTER_S)), int(lengths[s]))
        if out and out[-1][0] == s and a <= out[-1][2]:
            out[-1][2] = max(out[-1][2], b)
        else:
            out.append([s, a, b])
    return pd.DataFrame(out, columns=["segment", "start", "end"])


def run(clip: str, video: str, start: int, end: int, western: str | None, redo: bool) -> str:
    """One clip, start to finish. Returns a one line summary."""
    files = {k: POS / f"{clip}{k}" for k in (".parquet", "_players.parquet", "_spots.parquet", "_ball.parquet", "_events.csv")}
    if files["_events.csv"].exists() and not redo:
        return "already done"
    with contextlib.redirect_stdout(io.StringIO()):
        if not (files[".parquet"].exists() and files["_spots.parquet"].exists()):
            args = argparse.Namespace(video=video, start=float(start), seconds=float(end - start), conf=0.4,
                                      court=game_clip.COURT_WEIGHTS, players=game_clip.PLAYER_WEIGHTS,
                                      team=team_model.WEIGHTS)
            pos, _, first, n = game_clip.detect(args, CALIB / f"{clip}.parquet")
            spots = ball_track.detect(video, first, n, ball_track.WEIGHTS)
            pos.to_parquet(files[".parquet"], index=False)
            spots.to_parquet(files["_spots.parquet"], index=False)
        pos, spots = pd.read_parquet(files[".parquet"]), pd.read_parquet(files["_spots.parquet"])
        calib = pd.read_parquet(CALIB / f"{clip}.parquet")
        fps = float((pos["frame"] / pos["time_s"].replace(0, np.nan)).median())
        boxes, tracks = build(pos, fps, western)
        tracks.to_parquet(files["_players.parquet"], index=False)
        ball, events = ball_track.follow_ball(spots, calib, tracks, boxes, ball_track.ref_spots(pos, boxes), fps)
    events = events.reindex(columns=COLUMNS)           # a clip where nothing happened still gets a header
    ball.drop(columns=["dx", "dy", "dz"]).to_parquet(files["_ball.parquet"], index=False)
    events.round(2).to_csv(files["_events.csv"], index=False)
    return f"{(events['event'] == 'shot').sum()} shots, {(events['event'] == 'turnover').sum()} turnovers"


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder")
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    p.add_argument("--segments", type=int, nargs="*", default=None)
    p.add_argument("--jobs", type=int, default=2, help="Clips at the same time. 2 fits a 6 GB graphics card")
    p.add_argument("--redo-ball", action="store_true", help="Work out the players and ball again from the saved detections")
    args = p.parse_args(argv)
    film = Path("data/play_by_play") / f"{args.game}_film.csv"
    if not film.exists():
        print(f"not found: {film}, run match_events.py first", file=sys.stderr)
        return 2
    videos, lengths = {}, {}
    for f in Path(args.folder).glob("Segment *.mp4"):
        cap, s = cv2.VideoCapture(str(f)), int(f.stem.split()[-1])
        videos[s], lengths[s] = str(f), cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    if not videos:
        print(f"no Segment mp4s in {args.folder}", file=sys.stderr)
        return 2
    clips = stretches(pd.read_csv(film), lengths)
    clips.insert(0, "clip", [f"g{args.game}_s{s:02d}_t{a}-{b}" for s, a, b in clips.itertuples(index=False)])
    POS.mkdir(parents=True, exist_ok=True)
    CALIB.mkdir(parents=True, exist_ok=True)
    clips.to_csv(POS / f"g{args.game}_clips.csv", index=False)
    if args.segments is not None:
        clips = clips[clips["segment"].isin(args.segments)]
    print(f"{len(clips)} clips, {(clips['end'] - clips['start']).sum() / 60:.1f} minutes of film", flush=True)
    western, t0, bad = game_clip.western_jersey(next(iter(videos.values()))), time.time(), 0
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(run, c.clip, videos[c.segment], c.start, c.end, western, args.redo_ball): c.clip
                for c in clips.itertuples()}
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                note = j.result()
            except Exception as e:           # one bad clip shouldn't sink the whole game
                note, bad = f"FAILED: {type(e).__name__}: {e}", bad + 1
            print(f"{i}/{len(clips)} {time.time() - t0:5.0f}s  {jobs[j]}  {note}", flush=True)
    if bad:
        print(f"{bad} clips failed", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
